"""Authentication for the HTTP API (pure ASGI, covers ``http`` and ``websocket`` scopes).

Two ways to authenticate, either is enough:

* ``Authorization: Bearer <api_key>`` -- for scripts. Not ambient, so no Origin check.
* ``Tailscale-User-Login`` injected by ``tailscale serve`` -- for browsers on the tailnet.
  Tailscale strips client-supplied copies of this header, but anything that can reach the
  loopback port directly can forge it, so the API must stay bound to loopback. The identity is
  ambient (attached by the browser automatically, like a cookie), so unsafe methods and every
  WebSocket handshake additionally require a same-origin ``Origin`` header (CSRF / cross-site
  WebSocket hijacking protection).

Fail closed: with nothing configured every route except ``/health`` is rejected.
"""

from __future__ import annotations

import hmac
from email.header import decode_header, make_header
from typing import TYPE_CHECKING

import structlog
from starlette.responses import JSONResponse

if TYPE_CHECKING:
    from collections.abc import Iterable

    from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = structlog.get_logger()

OPEN_PATHS = frozenset({"/health"})
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
WS_POLICY_VIOLATION = 1008


def decode_tailscale_header(value: str) -> str:
    """Decode a ``Tailscale-User-*`` value (RFC 2047 Q-encoded when non-ASCII)."""
    try:
        return str(make_header(decode_header(value))).strip()
    except Exception:
        return value.strip()


def _first_header_values(scope: Scope) -> dict[str, str]:
    headers: dict[str, str] = {}
    for raw_name, raw_value in scope.get("headers", []):
        name = raw_name.decode("latin-1").lower()
        headers.setdefault(name, raw_value.decode("latin-1"))
    return headers


def _normalize_origin(origin: str) -> str:
    return origin.strip().rstrip("/").lower()


class AuthMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        api_key: str | None = None,
        tailscale_logins: Iterable[str] = (),
        allowed_origins: Iterable[str] = (),
    ) -> None:
        self.app = app
        self._api_key = api_key.encode() if api_key else None
        self._logins = frozenset(
            login.strip().lower() for login in tailscale_logins if login.strip()
        )
        self._origins = frozenset(_normalize_origin(o) for o in allowed_origins if o.strip())

    def describe(self) -> dict[str, object]:
        """Counts only -- safe to log."""
        return {
            "api_key": self._api_key is not None,
            "tailscale_logins": len(self._logins),
            "extra_origins": len(self._origins),
        }

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        if scope["type"] == "http" and scope["path"] in OPEN_PATHS:
            await self.app(scope, receive, send)
            return

        status, reason = self._check(scope)
        if status is None:
            await self.app(scope, receive, send)
            return

        logger.warning(
            "auth_rejected",
            kind=scope["type"],
            method=scope.get("method", "WS"),
            path=scope["path"],
            reason=reason,
        )
        if scope["type"] == "websocket":
            await self._reject_websocket(receive, send)
        else:
            headers = {"WWW-Authenticate": "Bearer"} if status == 401 else None
            detail = "Not authenticated" if status == 401 else "Forbidden"
            response = JSONResponse({"detail": detail}, status_code=status, headers=headers)
            await response(scope, receive, send)

    def _check(self, scope: Scope) -> tuple[int | None, str]:
        """Return (None, "") when allowed, else (http_status, reason)."""
        headers = _first_header_values(scope)

        authorization = headers.get("authorization", "")
        scheme, _, token = authorization.partition(" ")
        if (
            self._api_key
            and scheme.lower() == "bearer"
            and hmac.compare_digest(token.strip().encode(), self._api_key)
        ):
            return None, ""

        login_header = headers.get("tailscale-user-login")
        if login_header is not None and self._logins:
            login = decode_tailscale_header(login_header).lower()
            if login in self._logins:
                if self._origin_ok(scope, headers):
                    return None, ""
                return 403, "Origin not allowed"
            return 403, "Tailscale user not allowed"

        if login_header is not None:
            return 403, "Tailscale user not allowed"
        if authorization:
            return 401, "Invalid credentials"
        return 401, "Authentication required"

    def _origin_ok(self, scope: Scope, headers: dict[str, str]) -> bool:
        if scope["type"] == "http" and scope["method"] in SAFE_METHODS:
            return True
        origin = headers.get("origin")
        if not origin:
            return False
        origin = _normalize_origin(origin)
        if origin in self._origins:
            return True
        forwarded = headers.get("x-forwarded-host", "").split(",")[0].strip()
        host = forwarded or headers.get("host", "").strip()
        return bool(host) and origin == f"https://{host.lower()}"

    @staticmethod
    async def _reject_websocket(receive: Receive, send: Send) -> None:
        # Consume the handshake, then close before accept: servers answer with HTTP 403.
        message: Message = await receive()
        if message["type"] == "websocket.connect":
            await send({"type": "websocket.close", "code": WS_POLICY_VIOLATION})
