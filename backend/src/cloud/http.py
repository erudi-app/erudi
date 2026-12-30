"""The HTTP clients every request to a provider goes through.

Two libraries, one per SDK (``httpx`` for OpenAI's, ``httpx2`` for
Anthropic's), one policy:

* **no redirect is followed**: the request, its key and the conversation would
  go where the provider's address does not say;
* **only the headers listed here leave**. The SDKs add their own (the
  computer's system and architecture, an organisation id, whatever
  ``OPENAI_CUSTOM_HEADERS`` or ``ANTHROPIC_CUSTOM_HEADERS`` holds in the user's
  environment, meant for another service);
* no connection is kept open between two requests.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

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
        "authorization",
        "connection",
        "content-length",
        "content-type",
        "host",
        "transfer-encoding",
        "x-api-key",
    }
)


async def _only_our_headers(request: Any) -> None:
    for name in list(request.headers):
        if name.lower() not in _SENT:
            del request.headers[name]
    request.headers["User-Agent"] = USER_AGENT


def async_client(library: ModuleType, *, silence_s: float = SILENCE_S) -> Any:
    """An async client of ``library`` (``httpx`` or ``httpx2``)."""
    return library.AsyncClient(
        follow_redirects=False,
        timeout=library.Timeout(silence_s, connect=min(CONNECT_TIMEOUT_S, silence_s)),
        limits=library.Limits(max_keepalive_connections=0),
        event_hooks={"request": [_only_our_headers]},
    )
