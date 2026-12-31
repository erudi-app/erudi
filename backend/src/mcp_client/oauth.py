"""The sign-in of an online MCP server (OAuth 2.1, authorization code with PKCE).

The library runs the protocol: it finds the authorization server, registers Erudi there,
exchanges and refreshes the tokens. This module gives it what an app on a computer needs:

* **Where the browser comes back** (:class:`SignIn`): a listener on ``127.0.0.1``, on a free
  port, that takes one answer carrying the ``state`` of this very sign-in, for
  ``SIGN_IN_TIMEOUT_S``. Any other request is turned away and the wait goes on. The port
  changes at each sign-in, so Erudi registers again each time.
* **No browser from the background**: only a sign-in the user asked for opens one, until the
  session it opened is ready (:meth:`SignIn.finish`). Otherwise a refused token is refreshed
  once, then :class:`SignInNeeded` says the user has to act.
* **Requests that do not wait for each other**: the library holds its lock until a request is
  answered, so one slow call would hold every other. Here it runs only to get a token.
* **What survives a restart** (:class:`SavedSignIn`, in the credential store): the tokens, and
  what the library forgets with its process, when they expire and where they are refreshed.
* **Where its requests may go**: the server names the addresses of the authorization server.
  Outside the server's own origin only ``https`` is followed, so a server on the internet cannot
  make Erudi post to a router or to a program of this computer.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import urllib.parse
from typing import Any, Optional

from mcp.client.auth import OAuthClientProvider, TokenStorage
from mcp.shared.auth import (
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthMetadata,
    OAuthToken,
    ProtectedResourceMetadata,
)

from src.core import secret_store

SIGN_IN_TIMEOUT_S = 300.0
_MAX_REQUEST_BYTES = 16 * 1024

# What the browser shows once it is back, in the interface's language.
_PAGES = {
    "en": ("Signed in", "You can close this page and go back to Erudi."),
    "fr": ("Connexion réussie", "Vous pouvez fermer cette page et revenir à Erudi."),
    "es": ("Sesión iniciada", "Puedes cerrar esta página y volver a Erudi."),
    "zh": ("登录成功", "您可以关闭此页面并返回 Erudi。"),
}
_REFUSED_PAGES = {
    "en": ("Not signed in", "The access was refused. You can close this page."),
    "fr": ("Connexion refusée", "L’accès a été refusé. Vous pouvez fermer cette page."),
    "es": ("Sesión no iniciada", "Se rechazó el acceso. Puedes cerrar esta página."),
    "zh": ("未登录", "访问被拒绝。您可以关闭此页面。"),
}


class SignInNeeded(Exception):
    """The server wants a sign-in, and nobody asked for one."""


class SignInRefused(Exception):
    """The user, or the authorization server, said no."""


class UnsafeAddress(Exception):
    """The server named an address its sign-in may not use."""


def _origin(url: Any) -> tuple:
    parts = urllib.parse.urlsplit(str(url))
    port = parts.port or {"http": 80, "https": 443}.get(parts.scheme)
    return parts.scheme, parts.hostname, port


class SavedSignIn(TokenStorage):
    """The tokens of the server at ``address`` in the credential store: those of another
    address are not its own."""

    def __init__(self, secret: str, address: str):
        self._secret = secret
        self._address = address
        self._saved: dict = {}
        self.provider: Optional[OAuthClientProvider] = None

    async def load(self) -> None:
        raw = await secret_store.get(self._secret)
        saved = json.loads(raw) if raw else {}
        self._saved = saved if saved.get("address") == self._address else {}

    def restore(self, provider: OAuthClientProvider) -> None:
        """Give ``provider`` back what it knew when the tokens were saved."""
        self.provider = provider
        saved, context = self._saved, provider.context
        context.token_expiry_time = saved.get("expires_at")
        if saved.get("server"):
            context.oauth_metadata = OAuthMetadata.model_validate(saved["server"])
        if saved.get("resource"):
            resource = ProtectedResourceMetadata.model_validate(saved["resource"])
            context.protected_resource_metadata = resource

    def forget(self) -> None:
        """Start anew: a sign-in registers again."""
        self._saved = {}

    async def get_tokens(self) -> Optional[OAuthToken]:
        tokens = self._saved.get("tokens")
        return OAuthToken.model_validate(tokens) if tokens else None

    async def get_client_info(self) -> Optional[OAuthClientInformationFull]:
        client = self._saved.get("client")
        return OAuthClientInformationFull.model_validate(client) if client else None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        context = self.provider.context

        def dump(model) -> Optional[dict]:
            return model.model_dump(mode="json", exclude_none=True) if model is not None else None

        if tokens.refresh_token is None and self._saved.get("tokens"):
            # A refresh may keep the refresh token it was made with, and not repeat it.
            kept = self._saved["tokens"].get("refresh_token")
            tokens = tokens.model_copy(update={"refresh_token": kept})
            context.current_tokens = tokens
        self._saved = {
            "address": self._address,
            "tokens": dump(tokens),
            "expires_at": context.token_expiry_time,
            "client": dump(context.client_info),
            "server": dump(context.oauth_metadata),
            "resource": dump(context.protected_resource_metadata),
        }
        await secret_store.set(self._secret, json.dumps(self._saved))

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        """Saved with the tokens: a registration without them is of no use."""


class SignIn:
    """One sign-in the user asked for: the page to open, and the answer."""

    def __init__(self, language: str):
        self._language = language if language in _PAGES else "en"
        loop = asyncio.get_running_loop()
        #: The address the browser opens, once the library knows it.
        self.address: asyncio.Future = loop.create_future()
        self._answer: asyncio.Future = loop.create_future()
        self._state: Optional[str] = None
        self._listener: Optional[asyncio.Server] = None
        self.redirect_uri = ""
        self.over = False

    async def __aenter__(self) -> "SignIn":
        self._listener = await asyncio.start_server(
            self._serve, "127.0.0.1", 0, limit=_MAX_REQUEST_BYTES
        )
        port = self._listener.sockets[0].getsockname()[1]
        self.redirect_uri = f"http://127.0.0.1:{port}/callback"
        return self

    async def __aexit__(self, *_exc) -> None:
        self.finish()

    def finish(self) -> None:
        """Nothing is listened to any more, and no browser is opened."""
        self.over = True
        self._listener.close()
        self._answer.cancel()
        if self._answer.done() and not self._answer.cancelled():
            self._answer.exception()  # Read, or asyncio reports it.

    async def open_browser(self, address: str) -> None:
        """The library's redirect: the interface opens ``address``."""
        parts = urllib.parse.urlsplit(address)
        if parts.scheme not in ("http", "https"):
            raise UnsafeAddress(parts.scheme)
        self._state = dict(urllib.parse.parse_qsl(parts.query)).get("state")
        self.address.set_result(address)

    async def answer(self) -> tuple[str, Optional[str]]:
        """The code and the state the browser came back with."""
        return await asyncio.wait_for(self._answer, SIGN_IN_TIMEOUT_S)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        # Whatever a program of this computer sends here ends with this exchange.
        with contextlib.suppress(OSError, ValueError, TimeoutError, asyncio.IncompleteReadError):
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 10)
            status, page = self._take(head.split(b"\r\n", 1)[0].decode("ascii", "replace"))
            body = page.encode("utf-8")
            writer.write(
                f"HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\n"
                f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                + body
            )
            await writer.drain()
        writer.close()

    def _take(self, request_line: str) -> tuple[str, str]:
        method, _, rest = request_line.partition(" ")
        url = urllib.parse.urlsplit(rest.partition(" ")[0])
        given = dict(urllib.parse.parse_qsl(url.query))
        if method != "GET" or url.path != "/callback":
            return "404 Not Found", ""
        if self._state is None or given.get("state") != self._state or self._answer.done():
            return "400 Bad Request", ""
        if given.get("code"):
            self._answer.set_result((given["code"], given["state"]))
            return "200 OK", _page(*_PAGES[self._language])
        self._answer.set_exception(SignInRefused())
        return "200 OK", _page(*_REFUSED_PAGES[self._language])


def _page(title: str, text: str) -> str:
    return (
        f"<!doctype html><meta charset=utf-8><title>{title}</title>"
        "<body style='font:16px system-ui;margin:20vh auto;max-width:30em;text-align:center'>"
        f"<h1>{title}</h1><p>{text}</p>"
    )


class ServerSignIn(OAuthClientProvider):
    """The library's OAuth client, for one server: see the module docstring."""

    def __init__(self, url: str, saved: SavedSignIn, sign_in: Optional[SignIn]):
        self._url = url
        self._sign_in = sign_in
        # In the background nothing is registered: the address is never used.
        back = sign_in.redirect_uri if sign_in else "http://127.0.0.1/callback"
        super().__init__(
            server_url=url,
            client_metadata=OAuthClientMetadata(
                client_name="Erudi",
                redirect_uris=[back],
                token_endpoint_auth_method="none",
            ),
            storage=saved,
            redirect_handler=sign_in.open_browser if sign_in else None,
            callback_handler=sign_in.answer if sign_in else None,
            timeout=SIGN_IN_TIMEOUT_S,
        )
        if sign_in is not None:
            saved.forget()
        saved.restore(self)

    async def async_auth_flow(self, request):
        """Each request with the token there is; the library's flow only where a
        token is missing, each of its requests checked."""
        context = self.context
        if not self._initialized:
            async with context.lock:
                await self._initialize()
        refused = None
        for last_try in (False, True):
            if context.is_token_valid() or not context.can_refresh_token():
                used = context.current_tokens
                self._add_auth_header(request)
                refused = yield request
                if not _wants_sign_in(refused):
                    return
                if last_try:
                    break
                if context.current_tokens is not used:
                    continue  # Another request got a new one meanwhile.
                if not self._interactive:  # Else the library signs in, from this answer.
                    if not context.can_refresh_token():
                        break
                    context.token_expiry_time = time.time() - 1
            flow = super().async_auth_flow(request)
            try:
                outgoing = await flow.__anext__()
                if outgoing is request and refused is not None and self._interactive:
                    outgoing = await flow.asend(refused)
                while outgoing is not request:
                    self._refuse_unsafe(outgoing.url)
                    response = yield outgoing
                    if not self._interactive and response.status_code >= 500:
                        # The refresh token may be good: the user has nothing to do.
                        response.raise_for_status()
                    outgoing = await flow.asend(response)
            finally:
                await flow.aclose()
        raise SignInNeeded()

    @property
    def _interactive(self) -> bool:
        return self._sign_in is not None and not self._sign_in.over

    def _refuse_unsafe(self, url) -> None:
        if url.scheme != "https" and _origin(url) != _origin(self._url):
            raise UnsafeAddress(f"{url.scheme}://{url.host}")


def _wants_sign_in(response) -> bool:
    if response.status_code == 403:
        return "insufficient_scope" in response.headers.get("WWW-Authenticate", "")
    return response.status_code == 401
