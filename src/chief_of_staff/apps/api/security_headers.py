"""Security response headers (pure ASGI, covers every ``http`` response).

Registered outside :class:`AuthMiddleware` so 401/403 answers and static files carry them too.

Known limitation: the PWA pages still use inline ``<script>`` blocks and inline event handlers,
so ``script-src`` has to allow ``'unsafe-inline'``. The CSP therefore does NOT stop an injected
inline script from running; the XSS defence is output escaping in the pages
(``static/safe-dom.js``).
What the CSP does buy: no external script/frame/object/base, ``connect-src`` limited to this origin
(an injected script cannot ``fetch`` data out to another host), images/media/forms confined to this
origin, and no clickjacking. Moving to nonces/hashes needs the inline code extracted first.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Only external resources the PWA loads: Google Fonts CSS (@import in marathon-tokens.css) and
# the font files it references.
FONT_STYLE_HOST = "https://fonts.googleapis.com"
FONT_FILE_HOST = "https://fonts.gstatic.com"

# Swagger UI / ReDoc assets (and the favicon FastAPI's HTML points at). Only allowed on DOCS_PATHS.
DOCS_ASSET_HOST = "https://cdn.jsdelivr.net"
DOCS_FAVICON_HOST = "https://fastapi.tiangolo.com"
DOCS_PATHS = frozenset({"/docs", "/redoc", "/openapi.json"})

PERMISSIONS_POLICY = (
    "accelerometer=(), camera=(), geolocation=(), gyroscope=(), magnetometer=(), "
    "microphone=(self), payment=(), usb=()"
)

# host[:port], reg-name / IPv4 / bracketed IPv6. Anything else is dropped, never echoed.
_HOST_RE = re.compile(
    r"^(?:[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?|\[[0-9A-Fa-f:.]+\])(?::\d{1,5})?$"
)


def _request_host(scope: Scope) -> str | None:
    forwarded = ""
    host = ""
    for raw_name, raw_value in scope.get("headers", []):
        name = raw_name.decode("latin-1").lower()
        if name == "x-forwarded-host" and not forwarded:
            forwarded = raw_value.decode("latin-1").split(",")[0].strip()
        elif name == "host" and not host:
            host = raw_value.decode("latin-1").strip()
    candidate = forwarded or host
    return candidate if candidate and _HOST_RE.match(candidate) else None


def build_csp(host: str | None, *, docs: bool = False) -> str:
    """CSP for a request served on ``host`` (``None`` when the Host header is missing/unsafe)."""
    connect = ["'self'"]
    if host:
        # Some browsers do not map 'self' to ws(s):, so name the WebSocket origin explicitly.
        connect += [f"wss://{host}", f"ws://{host}"]
    script_src = "'self' 'unsafe-inline'"
    style_src = f"'self' 'unsafe-inline' {FONT_STYLE_HOST}"
    img_src = "'self' data: blob:"
    if docs:
        script_src += f" {DOCS_ASSET_HOST}"
        style_src += f" {DOCS_ASSET_HOST}"
        img_src += f" {DOCS_ASSET_HOST} {DOCS_FAVICON_HOST}"
    directives = [
        "default-src 'self'",
        f"script-src {script_src}",
        f"style-src {style_src}",
        f"font-src 'self' {FONT_FILE_HOST}",
        f"img-src {img_src}",
        f"connect-src {' '.join(connect)}",
        "media-src 'self' blob:",
        "worker-src 'self'",
        "manifest-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
    return "; ".join(directives)


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp, docs_paths: frozenset[str] = frozenset()) -> None:
        self.app = app
        self.docs_paths = docs_paths

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        csp = build_csp(_request_host(scope), docs=scope.get("path") in self.docs_paths)

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                managed = {
                    b"content-security-policy",
                    b"x-content-type-options",
                    b"referrer-policy",
                    b"x-dns-prefetch-control",
                    b"cross-origin-opener-policy",
                    b"permissions-policy",
                }
                headers = [
                    (k, v) for k, v in message.get("headers", []) if k.lower() not in managed
                ]
                headers += [
                    (b"content-security-policy", csp.encode("latin-1")),
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"x-dns-prefetch-control", b"off"),
                    (b"cross-origin-opener-policy", b"same-origin"),
                    (b"permissions-policy", PERMISSIONS_POLICY.encode("latin-1")),
                ]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
