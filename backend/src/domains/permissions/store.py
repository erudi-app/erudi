"""The permission store a conversation turn reads and records through
(``src.agents.permission_middleware.PermissionStore``), on the database.

Each call opens a session of its own in the threadpool and commits: the
middleware runs inside the agent graph, outside any request session, and a
step's rows must be committed before the turn pauses on them.
"""

from __future__ import annotations

from fastapi.concurrency import run_in_threadpool

from src.agents.permissions import (
    PermissionSettings,
    RecordedCall,
    StepRow,
    effective_mode,
)
from src.domains.permissions.repository import PermissionRepository


def _default_session_factory():
    """The sessions a turn's permission step opens: the app's
    ``SessionLocal`` (the test suite points it at its own connection)."""
    from src.database.core import SessionLocal

    return SessionLocal


class DbPermissionStore:
    def __init__(self, session_factory=None):
        self._session_factory = session_factory

    def _run(self, work):
        db = (self._session_factory or _default_session_factory())()
        try:
            result = work(PermissionRepository(db))
            db.commit()
            return result
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    async def settings(self, conversation_id: int) -> PermissionSettings:
        def work(repo: PermissionRepository) -> PermissionSettings:
            return PermissionSettings(
                mode=effective_mode(repo.conversation_mode(conversation_id), repo.global_mode()),
                conversation_rules=repo.conversation_rules(conversation_id),
                global_rules=repo.global_rules(),
            )

        return await run_in_threadpool(self._run, work)

    async def step_rows(self, conversation_id: int, message_id: str) -> list:
        def work(repo: PermissionRepository) -> list:
            return [
                StepRow(row.approval_id, row.tool_call_id, row.status, row.reason, row.decided_by)
                for row in repo.approvals_of_message(conversation_id, message_id)
            ]

        return await run_in_threadpool(self._run, work)

    async def record_step(self, conversation_id: int, message_id: str, calls: list) -> str:
        return await run_in_threadpool(
            self._run, lambda repo: repo.record_step(conversation_id, message_id, calls)
        )

    # ---------------------------------------------------------- the shell

    async def call_row(self, conversation_id: int, message_id: str, tool_call_id: str):
        """A call's row as a ``StepRow`` with its recorded effects
        (``(row, effects)``), or None."""

        def work(repo: PermissionRepository):
            row = repo.call_row(conversation_id, message_id, tool_call_id)
            if row is None:
                return None
            return (
                StepRow(row.approval_id, row.tool_call_id, row.status, row.reason),
                row.effects,
            )

        return await run_in_threadpool(self._run, work)

    async def record_call(self, conversation_id: int, message_id: str, call: RecordedCall) -> str:
        """Record one asked call of a step under a new approval id."""
        return await run_in_threadpool(
            self._run, lambda repo: repo.record_step(conversation_id, message_id, [call])
        )

    async def user_texts(self, conversation_id: int) -> list:
        return await run_in_threadpool(self._run, lambda repo: repo.user_texts(conversation_id))

    async def created_paths(self, conversation_id: int) -> dict:
        return await run_in_threadpool(self._run, lambda repo: repo.created_paths(conversation_id))

    async def update_created_paths(self, conversation_id: int, add, remove, moves) -> None:
        await run_in_threadpool(
            self._run,
            lambda repo: repo.update_created_paths(conversation_id, add, remove, moves),
        )
