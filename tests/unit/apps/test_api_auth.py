from __future__ import annotations

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.testclient import TestClient
from starlette.websockets import WebSocket, WebSocketDisconnect

from chief_of_staff.apps.api.auth import AuthMiddleware, decode_tailscale_header
from chief_of_staff.settings import Settings

KEY = "s3cret-token"
HOST = "cos.tail1234.ts.net"
LOGIN = "Me@Example.com"
TS = {"Tailscale-User-Login": "me@example.com"}
ORIGIN = {"Origin": f"https://{HOST}"}


async def _ok(request) -> JSONResponse:
    return JSONResponse({"ok": True})


async def _ws(websocket: WebSocket) -> None:
    await websocket.accept()
    await websocket.send_text("hi")
    await websocket.close()


def _client(tmp_path, **kwargs) -> TestClient:
    (tmp_path / "secret.html").write_text("<h1>private</h1>")
    app = Starlette(
        routes=[
            Route("/health", lambda r: PlainTextResponse("ok")),
            Route("/api/thing", _ok, methods=["GET", "POST", "DELETE"]),
            WebSocketRoute("/ws/chat", _ws),
            Mount("/", StaticFiles(directory=str(tmp_path), html=True)),
        ]
    )
    app.add_middleware(AuthMiddleware, **kwargs)
    return TestClient(app, base_url=f"http://{HOST}")


@pytest.fixture
def client(tmp_path) -> TestClient:
    return _client(
        tmp_path,
        api_key=KEY,
        tailscale_logins=[LOGIN],
        allowed_origins=["https://extra.example.com"],
    )


def test_health_is_open(client):
    assert client.get("/health").status_code == 200


def test_no_credentials_is_401(client):
    r = client.get("/api/thing")
    assert r.status_code == 401
    assert r.json() == {"detail": "Not authenticated"}


def test_valid_bearer(client):
    assert client.get("/api/thing", headers={"Authorization": f"Bearer {KEY}"}).status_code == 200


def test_bearer_post_needs_no_origin(client):
    r = client.post("/api/thing", headers={"Authorization": f"Bearer {KEY}"})
    assert r.status_code == 200


def test_wrong_bearer(client):
    assert client.get("/api/thing", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_tailscale_get_without_origin(client):
    assert client.get("/api/thing", headers=TS).status_code == 200


def test_tailscale_login_is_case_insensitive_post_via_forwarded_host(client):
    headers = {
        "Tailscale-User-Login": "ME@EXAMPLE.COM",
        "X-Forwarded-Host": HOST,
        "Origin": f"https://{HOST}",
        "Host": "127.0.0.1:8000",
    }
    assert client.post("/api/thing", headers=headers).status_code == 200


def test_tailscale_post_via_host_header(client):
    assert client.post("/api/thing", headers={**TS, **ORIGIN}).status_code == 200


def test_tailscale_post_foreign_origin(client):
    r = client.post("/api/thing", headers={**TS, "Origin": "https://evil.example"})
    assert r.status_code == 403


def test_tailscale_post_without_origin(client):
    assert client.post("/api/thing", headers=TS).status_code == 403


def test_tailscale_delete_without_origin(client):
    assert client.delete("/api/thing", headers=TS).status_code == 403


def test_extra_allowed_origin(client):
    headers = {**TS, "Origin": "https://extra.example.com"}
    assert client.post("/api/thing", headers=headers).status_code == 200


def test_login_not_allowlisted(client):
    r = client.get("/api/thing", headers={"Tailscale-User-Login": "other@example.com"})
    assert r.status_code == 403


def test_forwarded_host_takes_precedence_over_host(client):
    headers = {**TS, "X-Forwarded-Host": "other.ts.net", **ORIGIN}
    assert client.post("/api/thing", headers=headers).status_code == 403


def test_q_encoded_login_decodes(tmp_path):
    c = _client(tmp_path, tailscale_logins=["josé@example.com"])
    encoded = "=?utf-8?q?jos=C3=A9@example.com?="
    assert decode_tailscale_header(encoded) == "josé@example.com"
    assert c.get("/api/thing", headers={"Tailscale-User-Login": encoded}).status_code == 200


def test_nothing_configured_fails_closed(tmp_path):
    c = _client(tmp_path)
    assert c.get("/api/thing", headers=TS).status_code in (401, 403)
    assert c.get("/api/thing").status_code == 401
    assert c.get("/api/thing", headers={"Authorization": "Bearer "}).status_code == 401
    assert c.get("/health").status_code == 200


def test_unconfigured_key_never_matches_empty_bearer(tmp_path):
    c = _client(tmp_path, tailscale_logins=[LOGIN])
    assert c.get("/api/thing", headers={"Authorization": "Bearer "}).status_code == 401


def test_static_files_are_protected(client):
    assert client.get("/secret.html").status_code == 401
    assert client.get("/secret.html", headers=TS).status_code == 200
    assert client.get("/", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_open_path_is_exact(client):
    assert client.get("/health/db").status_code == 401


def test_ws_tailscale_with_matching_origin(client):
    headers = {**TS, **ORIGIN, "X-Forwarded-Host": HOST}
    with client.websocket_connect("/ws/chat", headers=headers) as ws:
        assert ws.receive_text() == "hi"


def test_ws_tailscale_foreign_origin_rejected(client):
    headers = {**TS, "Origin": "https://evil.example"}
    with pytest.raises(WebSocketDisconnect) as exc, client.websocket_connect(
        "/ws/chat", headers=headers
    ):
        pass
    assert exc.value.code == 1008


def test_ws_tailscale_without_origin_rejected(client):
    with pytest.raises(WebSocketDisconnect) as exc, client.websocket_connect(
        "/ws/chat", headers=TS
    ):
        pass
    assert exc.value.code == 1008


def test_ws_no_credentials_rejected(client):
    with pytest.raises(WebSocketDisconnect) as exc, client.websocket_connect("/ws/chat"):
        pass
    assert exc.value.code == 1008


def test_ws_valid_bearer(client):
    with client.websocket_connect("/ws/chat", headers={"Authorization": f"Bearer {KEY}"}) as ws:
        assert ws.receive_text() == "hi"


def test_settings_parse_comma_separated_lists(monkeypatch):
    monkeypatch.setenv("AUTH_TAILSCALE_LOGINS", " A@x.com, b@y.com ,")
    monkeypatch.setenv("AUTH_ALLOWED_ORIGINS", "https://a.example,https://b.example")
    monkeypatch.setenv("COS_API_KEY", "a" * 32)
    s = Settings(_env_file=None)
    assert s.auth_tailscale_logins == ["A@x.com", "b@y.com"]
    assert s.auth_allowed_origins == ["https://a.example", "https://b.example"]
    assert s.api_key is not None and s.api_key.get_secret_value() == "a" * 32


def test_settings_defaults_and_blank_key(monkeypatch):
    monkeypatch.setenv("COS_API_KEY", "")
    monkeypatch.setenv("AUTH_TAILSCALE_LOGINS", "")
    s = Settings(_env_file=None)
    assert s.api_key is None
    assert s.auth_tailscale_logins == []
    assert s.api_host == "127.0.0.1"


def test_403_body_is_generic(client):
    r = client.get("/api/thing", headers={"Tailscale-User-Login": "other@example.com"})
    assert r.status_code == 403
    assert r.json() == {"detail": "Forbidden"}
    r = client.post("/api/thing", headers=TS)
    assert r.json() == {"detail": "Forbidden"}


def test_wrong_bearer_body_matches_missing_credentials(client):
    wrong = client.get("/api/thing", headers={"Authorization": "Bearer nope"})
    missing = client.get("/api/thing")
    assert wrong.json() == missing.json()


def test_non_ascii_bearer_does_not_crash(client):
    r = client.get("/api/thing", headers={"Authorization": "Bearer caf\xe9".encode("latin-1")})
    assert r.status_code == 401


def test_settings_api_key_is_stripped(monkeypatch):
    monkeypatch.setenv("COS_API_KEY", "  " + "k" * 40 + " \n")
    s = Settings(_env_file=None)
    assert s.api_key is not None and s.api_key.get_secret_value() == "k" * 40
    assert s.api_key_problem is None


def test_settings_whitespace_only_key_is_unset(monkeypatch):
    monkeypatch.setenv("COS_API_KEY", "   ")
    s = Settings(_env_file=None)
    assert s.api_key is None
    assert s.api_key_problem is None


def test_settings_short_key_is_discarded(monkeypatch):
    monkeypatch.setenv("COS_API_KEY", "k" * 31)
    s = Settings(_env_file=None)
    assert s.api_key is None
    assert s.api_key_problem == "too_short"


def test_settings_non_ascii_key_is_discarded(monkeypatch):
    monkeypatch.setenv("COS_API_KEY", "é" * 40)
    s = Settings(_env_file=None)
    assert s.api_key is None
    assert s.api_key_problem == "non_ascii"


def test_short_key_logs_error_without_key_content(monkeypatch):
    from structlog.testing import capture_logs

    from chief_of_staff.apps.api.main import _log_auth_mode

    monkeypatch.setenv("COS_API_KEY", "shortsecret")
    with capture_logs() as logs:
        _log_auth_mode(Settings(_env_file=None))
    assert any(e["event"] == "auth_api_key_rejected" and e["log_level"] == "error" for e in logs)
    assert "shortsecret" not in repr(logs)
