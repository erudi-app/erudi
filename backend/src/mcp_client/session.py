"""The library's session, with what Erudi needs of it (imported at the first server)."""

from __future__ import annotations

import asyncio
import contextlib

from mcp import ClientSession, McpError
from mcp.types import (
    CallToolRequest,
    CancelledNotification,
    CancelledNotificationParams,
    ClientNotification,
)

_TELL_TIMEOUT_S = 2.0


class Session(ClientSession):
    """A call nobody waits for any more is cancelled at the server too: the library only stops
    waiting, and the tool would go on working after Stop."""

    _telling: set = set()  # Kept here: asyncio holds a task by a weak reference.

    async def send_request(self, request, *args, **kwargs):
        number = self._request_id  # The one the library gives this request, before any wait.
        try:
            return await super().send_request(request, *args, **kwargs)
        except (asyncio.CancelledError, McpError) as exc:
            timed_out = isinstance(exc, McpError) and exc.error.code == 408
            if isinstance(request.root, CallToolRequest) and (
                timed_out or isinstance(exc, asyncio.CancelledError)
            ):
                task = asyncio.create_task(self._tell(number))
                self._telling.add(task)
                task.add_done_callback(self._telling.discard)
            raise

    async def _tell(self, number: int) -> None:
        params = CancelledNotificationParams(requestId=number, reason="Not waited for any more")
        cancelled = CancelledNotification(method="notifications/cancelled", params=params)
        # Closed meanwhile, or a server that takes nothing: it is told, or it is not.
        with contextlib.suppress(Exception):
            async with asyncio.timeout(_TELL_TIMEOUT_S):
                await self.send_notification(ClientNotification(cancelled))

    async def _validate_tool_result(self, name, result) -> None:
        """The model reads the text of a result: one whose structured half does not match what
        the server declared loses nothing."""
