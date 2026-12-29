"""The per-launch session token of the local API (#89).

The backend listens on ``127.0.0.1``, so anything running on the machine can
send it a request, and so can a web page open in a browser: a page cannot read
a cross-origin answer the CORS allowlist does not grant, but it can still send
the request, and a sandboxed iframe sends ``Origin: null``, the very origin the
packaged renderer's ``file://`` page has. The token closes that gap. The
Electron main process mints one per launch (32 random bytes, base64url) and
hands it to the backend it spawns in the ``ERUDI_SESSION_TOKEN`` environment
variable, never on the command line, which every user of the machine can list;
the window gets it from main through the preload bridge. Every request then
carries it in the ``X-Erudi-Session`` header, and the backend refuses any
request that does not, before routing, whatever the path.

What stays open without it: a CORS preflight (``OPTIONS`` with
``Access-Control-Request-Method``), which the browser sends without custom
headers and the CORS middleware answers before this one runs. Nothing else, the
health route included: every client of the API (the window, the main process,
the end-to-end suite, the quality session, the eval harness) holds the token.

A backend started without a token (by hand, in development) or with a token
that is too short to be secret or carries characters no header keeps intact
refuses every request: failing closed means a forgotten variable never leaves
an open API behind it. Development sets the variable on both sides
(``scripts/dev/dev-start.sh`` does it for the two windows it opens).

The variable is removed from the environment as it is read, so the inference,
embedding and PostgreSQL children the backend starts never inherit it, and the
token is never logged, nor echoed in a response.
"""

from __future__ import annotations

import hmac
import os
import re
from dataclasses import dataclass

from src.core.exceptions import SessionTokenRefusedException, app_error_response
from src.core.logging import loggable_path, logger

SESSION_TOKEN_ENV = "ERUDI_SESSION_TOKEN"
SESSION_HEADER = "X-Erudi-Session"
_HEADER_KEY = SESSION_HEADER.lower().encode("ascii")

# 32 characters of base64url carry 192 bits; Electron mints 43 (256 bits). The
# upper bound keeps a header-sized value; the alphabet is what base64url and
# hex use, so no proxy, log redaction or header parser can alter it.
_TOKEN_SHAPE = re.compile(r"[A-Za-z0-9_-]{32,512}")


@dataclass(frozen=True)
class SessionTokenSetting:
    """The token the backend checks, or why it has none.

    ``problem`` is ``"missing"`` (the variable is unset or empty) or
    ``"malformed"`` (set, but not a token: too short, too long, or outside the
    base64url alphabet); ``token`` is None whenever ``problem`` is set.
    """

    token: str | None
    problem: str | None


def take_session_token() -> SessionTokenSetting:
    """Read ``ERUDI_SESSION_TOKEN`` and remove it from the environment."""
    value = os.environ.pop("ERUDI_SESSION_TOKEN", None)
    if not value:
        return SessionTokenSetting(None, "missing")
    if not _TOKEN_SHAPE.fullmatch(value):
        return SessionTokenSetting(None, "malformed")
    return SessionTokenSetting(value, None)


def startup_warning(setting: SessionTokenSetting) -> str | None:
    """The boot WARNING of a backend that refuses every request, else None."""
    if setting.problem is None:
        return None
    why = (
        "is not set"
        if setting.problem == "missing"
        else "is malformed (it needs 32 to 512 characters of A-Z, a-z, 0-9, - and _)"
    )
    return (
        f"{SESSION_TOKEN_ENV} {why}: the backend refuses every request. The Electron app "
        "sets it for the backend it starts; for a backend started by hand, export the "
        "same value to the backend and to `npm start` (see backend/.env.example)."
    )


def _presented_token(scope) -> bytes | None:
    """The first ``X-Erudi-Session`` header's raw value, or None."""
    for name, value in scope.get("headers") or ():
        if name.lower() == _HEADER_KEY:
            return value
    return None


class SessionTokenMiddleware:
    """Pure ASGI middleware: refuse every request without the session token.

    Sits inside the CORS middleware, so a preflight is answered before it and a
    refusal still carries the renderer's CORS grant (the window reads the 401
    instead of seeing a network failure). One INFO record per refusal, shaped
    like the global handler's (``docs/logging.md``); the presented value is
    never written anywhere.
    """

    def __init__(self, app, token: str | None):
        self.app = app
        self._expected = token.encode("ascii") if token else None

    def _refusal(self, presented: bytes | None) -> str | None:
        if self._expected is None:
            return "SESSION_TOKEN_NOT_CONFIGURED"
        if not presented:
            return "SESSION_TOKEN_REQUIRED"
        if not hmac.compare_digest(presented, self._expected):
            return "SESSION_TOKEN_INVALID"
        return None

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        code = self._refusal(_presented_token(scope))
        if code is None:
            await self.app(scope, receive, send)
            return
        refused = SessionTokenRefusedException(code)
        method = scope.get("method", "WEBSOCKET")
        path = loggable_path(scope.get("path", "-"))
        logger.info(f"{method} {path} -> 401 {refused.erudi_code}: {refused.message}")
        if scope["type"] == "websocket":
            # No route of the API is a WebSocket; refuse one all the same
            # (1008: policy violation) rather than let it reach the router.
            await send({"type": "websocket.close", "code": 1008})
            return
        await app_error_response(refused)(scope, receive, send)
