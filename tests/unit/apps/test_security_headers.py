from __future__ import annotations

import re
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from chief_of_staff.apps.api.main import STATIC_DIR, create_app
from chief_of_staff.apps.api.security_headers import build_csp
from chief_of_staff.settings import Settings

KEY = "k" * 40
HOST = "cos.tail1234.ts.net"
AUTH = {"Authorization": f"Bearer {KEY}"}


@pytest.fixture
def client() -> TestClient:
    settings = Settings(_env_file=None, COS_API_KEY=KEY)
    # No ``with``: the lifespan (DB, LLM clients) is deliberately not started.
    return TestClient(create_app(settings), base_url=f"http://{HOST}")


def _directive(csp: str, name: str) -> list[str]:
    for part in csp.split(";"):
        tokens = part.split()
        if tokens and tokens[0] == name:
            return tokens[1:]
    raise AssertionError(f"{name} missing from CSP: {csp}")


def _assert_baseline(response) -> None:
    csp = response.headers["content-security-policy"]
    assert _directive(csp, "default-src") == ["'self'"]
    assert "'unsafe-inline'" in _directive(csp, "script-src")
    assert _directive(csp, "object-src") == ["'none'"]
    assert _directive(csp, "base-uri") == ["'none'"]
    assert _directive(csp, "form-action") == ["'self'"]
    assert _directive(csp, "frame-ancestors") == ["'none'"]
    assert _directive(csp, "img-src") == ["'self'", "data:", "blob:"]
    assert _directive(csp, "media-src") == ["'self'", "blob:"]
    assert _directive(csp, "worker-src") == ["'self'"]
    assert _directive(csp, "manifest-src") == ["'self'"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"


def test_html_page_has_headers(client):
    r = client.get("/", headers=AUTH)
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    _assert_baseline(r)


def test_json_api_response_has_headers(client):
    r = client.get("/health")
    assert r.json()["status"] == "ok"
    _assert_baseline(r)


def test_401_has_headers(client):
    r = client.get("/api/anything")
    assert r.status_code == 401
    _assert_baseline(r)


def test_connect_src_names_the_websocket_host(client):
    csp = client.get("/health").headers["content-security-policy"]
    connect = _directive(csp, "connect-src")
    assert connect[0] == "'self'"
    assert f"wss://{HOST}" in connect
    assert f"ws://{HOST}" in connect


def test_connect_src_prefers_forwarded_host(client):
    r = client.get("/health", headers={"X-Forwarded-Host": "public.example.com, internal"})
    connect = _directive(r.headers["content-security-policy"], "connect-src")
    assert "wss://public.example.com" in connect
    assert f"wss://{HOST}" not in connect


@pytest.mark.parametrize("bad", ["evil.com; script-src *", "a b", "x\"y", "ho$t", "-bad"])
def test_unsafe_host_is_never_echoed(bad):
    csp = build_csp(None)
    assert _directive(csp, "connect-src") == ["'self'"]
    # build_csp itself trusts its caller; the middleware validates. Check via the real ASGI path.
    settings = Settings(_env_file=None, COS_API_KEY=KEY)
    c = TestClient(create_app(settings), base_url=f"http://{HOST}")
    r = c.get("/health", headers={"X-Forwarded-Host": bad})
    assert _directive(r.headers["content-security-policy"], "connect-src") == ["'self'"]
    assert "evil.com" not in r.headers["content-security-policy"]


def test_only_known_external_hosts_in_csp():
    csp = build_csp(HOST)
    hosts = set(re.findall(r"https?://[^\s;]+", csp))
    assert hosts == {"https://fonts.googleapis.com", "https://fonts.gstatic.com"}


def test_static_assets_only_load_allowed_external_hosts():
    """Every absolute URL the PWA loads from must be covered by the CSP (or be a plain link)."""
    allowed = {"https://fonts.googleapis.com", "https://fonts.gstatic.com"}
    links_only = {"https://dashboard.fintoc.com"}  # <a href>, navigation is not CSP-governed
    found: set[str] = set()
    for path in Path(STATIC_DIR).glob("*"):
        if path.suffix not in {".html", ".css", ".js"}:
            continue
        for url in re.findall(r"https://[A-Za-z0-9.-]+", path.read_text()):
            found.add(url)
    assert found - links_only <= allowed, found - links_only - allowed


# --- XSS regression (static; JS is not executed here) --------------------------------------

def _function_body(source: str, name: str) -> str:
    match = re.search(rf"function\s+{name}\s*\(", source)
    assert match, f"{name}() not found"
    start = source.index("{", match.end())
    depth = 0
    for i in range(start, len(source)):
        depth += {"{": 1, "}": -1}.get(source[i], 0)
        if depth == 0:
            return source[start : i + 1]
    raise AssertionError(f"unbalanced braces in {name}()")


def test_add_message_never_assigns_raw_text_to_inner_html():
    body = _function_body((Path(STATIC_DIR) / "index.html").read_text(), "addMessage")
    assert "innerHTML" not in body, "addMessage must render via textContent / DOM nodes"
    assert "insertAdjacentHTML" not in body
    assert "textContent" in body


@pytest.mark.parametrize("page", sorted(p.name for p in Path(STATIC_DIR).glob("*.html")))
def test_pages_load_shared_escape_helpers_and_have_no_local_copies(page):
    source = (Path(STATIC_DIR) / page).read_text()
    assert 'src="/safe-dom.js"' in source
    assert not re.search(r"function\s+escHtml\s*\(", source), "use static/safe-dom.js"


# --- extra headers -------------------------------------------------------------------------

def test_extra_hardening_headers(client):
    r = client.get("/health")
    assert r.headers["x-dns-prefetch-control"] == "off"
    assert r.headers["cross-origin-opener-policy"] == "same-origin"
    policy = r.headers["permissions-policy"]
    assert "microphone=(self)" in policy  # index.html uses getUserMedia
    for feature in ("camera", "geolocation", "payment", "usb"):
        assert f"{feature}=()" in policy


# --- API docs ------------------------------------------------------------------------------

def _docs_client(enabled: bool) -> TestClient:
    settings = Settings(_env_file=None, COS_API_KEY=KEY, api_docs_enabled=enabled)
    return TestClient(create_app(settings), base_url=f"http://{HOST}")


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_docs_disabled_by_default(client, path):
    assert client.get(path, headers=AUTH).status_code == 404


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_docs_enabled_relaxes_csp_only_on_docs_paths(path):
    c = _docs_client(True)
    r = c.get(path, headers=AUTH)
    assert r.status_code == 200
    csp = r.headers["content-security-policy"]
    for name in ("script-src", "style-src", "img-src"):
        assert "https://cdn.jsdelivr.net" in _directive(csp, name)
    assert "https://fastapi.tiangolo.com" in _directive(csp, "img-src")
    assert _directive(csp, "connect-src")[0] == "'self'"
    assert _directive(csp, "object-src") == ["'none'"]
    # Everything else keeps the strict policy.
    other = c.get("/health").headers["content-security-policy"]
    assert "cdn.jsdelivr.net" not in other
    assert "fastapi.tiangolo.com" not in other
