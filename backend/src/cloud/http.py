"""The HTTP clients every request to a provider goes through.

Two libraries, one per SDK (``httpx`` for OpenAI's, ``httpx2`` for
Anthropic's), one policy:

* **no redirect is followed**: the request, its key and the conversation would
  go where the provider's address does not say;
* **only the headers listed here leave, and the key is the one given here**.
  The SDKs add their own headers (the computer's system and architecture, an
  organisation id, whatever ``OPENAI_CUSTOM_HEADERS`` or
  ``ANTHROPIC_CUSTOM_HEADERS`` holds in the user's environment, a key
  included, meant for another service): the credentials and the host are set
  last, over whatever they put;
* **a proxy of the environment is used for the internet only**, where the
  address is https and the proxy sees a tunnel. What is on this computer or its
  network is reached directly;
* no connection is kept open between two requests.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any, Optional

from src.cloud.address import INTERNET, reach
from src.entities.Provider import PROTOCOL_ANTHROPIC

CONNECT_TIMEOUT_S = 10.0
# How long a provider may stay silent, before its first word or between two: a
# reasoning model sends nothing while it thinks.
SILENCE_S = 600.0

USER_AGENT = "Erudi"
_SENT = frozenset(
    {
        "accept",
        "accept-encoding",
        "anthropic-version",
        "connection",
        "content-length",
        "content-type",
        "transfer-encoding",
    }
)


_HELD_BACK = "erudi_held_back"
_CREDENTIALS = ("authorization", "x-api-key")


def _credentials(protocol: str, key: Optional[str]) -> dict:
    if not key:
        return {}
    headers = {"Authorization": f"Bearer {key}"}
    if protocol == PROTOCOL_ANTHROPIC:
        # Many compatible services read only this one, and Anthropic either.
        headers["X-Api-Key"] = key
    return headers


async def _give_back(response: Any) -> None:
    # The SDKs read their own headers again on the request that was answered
    # (how the caller wants the answer), and never send that object again.
    response.request.headers.update(response.request.extensions.get(_HELD_BACK, {}))


def async_client(
    library: ModuleType,
    base_url: str,
    protocol: str,
    key: Optional[str] = None,
    *,
    silence_s: float = SILENCE_S,
) -> Any:
    """An async client of ``library`` (``httpx`` or ``httpx2``) for the
    provider at ``base_url``."""
    credentials = _credentials(protocol, key)

    async def hold_back(request: Any) -> None:
        sent = {name: value for name, value in request.headers.items() if name.lower() in _SENT}
        held = {
            name: value
            for name, value in request.headers.items()
            if name.lower() not in _SENT and name.lower() not in (*_CREDENTIALS, "host")
        }
        for name in list(request.headers):
            del request.headers[name]
        host = request.url.netloc
        request.headers["Host"] = host.decode() if isinstance(host, bytes) else host
        request.headers.update({**sent, "User-Agent": USER_AGENT, **credentials})
        request.extensions[_HELD_BACK] = held

    return library.AsyncClient(
        follow_redirects=False,
        trust_env=reach(base_url) == INTERNET,
        timeout=library.Timeout(silence_s, connect=min(CONNECT_TIMEOUT_S, silence_s)),
        limits=library.Limits(max_keepalive_connections=0),
        event_hooks={"request": [hold_back], "response": [_give_back]},
    )
