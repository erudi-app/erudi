"""Whether a provider answers, for the model picker and the Providers card.

Asked when one of them opens, never on a timer, and WITHOUT the key: any HTTP
answer, a 401 included, says the provider is there. A call that a provider
answered or could not be reached for says it too. Kept in memory only.
"""

from __future__ import annotations

import asyncio
from typing import Iterable, Optional

from src.cloud.http import async_client
from src.cloud.listing import models_url
from src.core.logging import logger

TIMEOUT_S = 4.0

_known: dict[int, bool] = {}


def known(provider_id: int) -> Optional[bool]:
    """The last answer: True, False, or None when nothing was asked yet."""
    return _known.get(provider_id)


def note(provider_id: int, reachable: bool) -> None:
    if _known.get(provider_id) is not reachable:
        logger.info(f"Provider {provider_id} {'answers' if reachable else 'cannot be reached'}")
    _known[provider_id] = reachable


def forget(provider_id: int) -> None:
    _known.pop(provider_id, None)


async def check(providers: Iterable[tuple[int, str, str]]) -> None:
    """Ask every ``(id, base_url, protocol)``, together."""
    await asyncio.gather(*(_check(*provider) for provider in providers))


async def _check(provider_id: int, base_url: str, protocol: str) -> None:
    import httpx

    try:
        client = async_client(httpx, base_url, protocol, silence_s=TIMEOUT_S)
        async with asyncio.timeout(TIMEOUT_S), client:
            async with client.stream("GET", models_url(base_url, protocol)):
                pass
    except (TimeoutError, httpx.HTTPError, ValueError):
        # The answer the caller wants: noted, not a failure of the app.
        note(provider_id, False)
    else:
        note(provider_id, True)
