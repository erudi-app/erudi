"""The size of what an online server answers.

The library reads an answer whole. A message is held to the bound of a local server's
(``stdio.MAX_MESSAGE_BYTES``), and none may come compressed: a few kilobytes could hold
gigabytes.
"""

from __future__ import annotations

from typing import AsyncIterator, Callable

import httpx

from src.mcp_client.stdio import MAX_MESSAGE_BYTES


class _BoundedStream(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream, exceeded: Callable[[], None]):
        self._stream = stream
        self._exceeded = exceeded

    async def __aiter__(self) -> AsyncIterator[bytes]:
        size = 0
        async for chunk in self._stream:
            # An event stream lasts: a blank line ends each of its messages.
            end = max(chunk.rfind(b"\n\n"), chunk.rfind(b"\r\n\r\n"))
            size = len(chunk) - end if end >= 0 else size + len(chunk)
            if size > MAX_MESSAGE_BYTES:
                self._exceeded()
                raise httpx.ReadError("an answer larger than the limit")
            yield chunk

    async def aclose(self) -> None:
        await self._stream.aclose()


def bound_answers(client: httpx.AsyncClient, exceeded: Callable[[], None]) -> None:
    """Bound every answer ``client`` reads; ``exceeded`` is called for one past it."""

    async def bound(response: httpx.Response) -> None:
        if response.headers.get("Content-Encoding", "identity") != "identity":
            raise httpx.DecodingError("a compressed answer, which was not asked for")
        response.stream = _BoundedStream(response.stream, exceeded)

    client.headers["Accept-Encoding"] = "identity"
    client.event_hooks["response"].append(bound)
