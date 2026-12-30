"""Finishing a model update while the app runs (``src.domains.llms.model_update``):
the steps of ``update_steps``, placed among the turns that use the models."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable, List, Optional, Tuple

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from src.core import config
from src.core.logging import logger
from src.database.core import SessionLocal
from src.domains.conversations.turns import conversation_turns
from src.domains.llms.deletion import is_resident
from src.domains.llms.repository import Llm_Repository
from src.domains.llms.update_steps import (
    CapabilityUnknown,
    check_new_model,
    delete_updated_model,
    give_up,
    move_to_new_model,
)
from src.engines.base_engine import (
    HOLDER_MAINTENANCE,
    HOLDER_UNLOAD,
    GenerationHolder,
    ModelRef,
    wait_shielded,
)
from src.entities.DownloadJob import UPDATE_MOVED, DownloadJobModel
from src.entities.ToolApproval import APPROVAL_PENDING, ToolApproval

# The waits between the tries of a step that failed: a busy or restarting
# database answers within them.
RETRY_DELAYS_S = (1.0, 5.0, 30.0)
# How often a wait looks whether the backend is stopping.
_STOP_POLL_S = 0.5


class _Stopping(Exception):
    """The backend is stopping: the next start takes the update up."""


def _on_job(step: Callable[[Session, DownloadJobModel], Any], job_id: int) -> Any:
    """Run one step on the job, in a session of its own (blocking); None when
    the job is gone."""
    db = SessionLocal()
    try:
        job = db.get(DownloadJobModel, job_id)
        return step(db, job) if job is not None else None
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


async def _in_thread(fn: Callable, *args) -> Any:
    """``fn`` in a worker thread, waited for to its end even when cancelled:
    the generation lock its caller holds must outlive it."""
    task = asyncio.get_running_loop().create_task(asyncio.to_thread(fn, *args))
    if await wait_shielded(task):
        raise asyncio.CancelledError()
    return task.result()


async def _pause(seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while (left := deadline - time.monotonic()) > 0:
        if conversation_turns.is_stopping():
            raise _Stopping()
        await asyncio.sleep(min(_STOP_POLL_S, left))


async def _tried(step: Callable[[], Awaitable[Any]], job_id: int) -> Any:
    """``step``, tried again after each of ``RETRY_DELAYS_S``; its last
    failure is raised. An unread capability was already read twice."""
    for delay in RETRY_DELAYS_S:
        try:
            return await step()
        except (_Stopping, CapabilityUnknown):
            raise
        except Exception as e:
            logger.warning(
                f"Model update of download job {job_id}: a step failed "
                f"({type(e).__name__}: {e}); trying again in {delay:g} s"
            )
            await _pause(delay)
    return await step()


# ============ The steps, among the turns ============


def _old_model(db: Session, job: DownloadJobModel) -> Optional[Tuple[Optional[int], Optional[str]]]:
    """The id and the weights of the model the job replaces (None twice once
    it is deleted); None when the download did not complete."""
    if job.status != "completed":
        return None
    old = Llm_Repository(db).get_by_id(job.update_of_llm_id)
    return (old.id, old.link) if old is not None else (None, None)


async def _move(job_id: int, old_id: Optional[int], old_link: Optional[str]) -> List[int]:
    """The move, between two holders of the generation lock. A child keyed to
    an assistant that just moved still runs the old model: named so."""
    engine = config.LLM_Engine
    async with engine.generation_guard(GenerationHolder(HOLDER_MAINTENANCE)):
        moved = await _in_thread(_on_job, move_to_new_model, job_id)
        engine.adopt_loaded_model(old_id, old_link)
    return moved or []


async def _delete(job_id: int, old_id: Optional[int], old_link: Optional[str]) -> List[int]:
    """One try at deleting the old model, under the generation lock: whoever
    holds it or queues for it goes first (the Arena included), a load of the
    old model a stopped request left running is stopped, and nothing loads the
    old weights while they are unloaded and deleted."""
    engine = config.LLM_Engine
    async with engine.generation_guard(
        GenerationHolder(HOLDER_UNLOAD), model=ModelRef(old_id, old_link), stop_load=True
    ):
        if conversation_turns.is_stopping():
            raise _Stopping()
        if is_resident(old_id, old_link):
            await _in_thread(engine.cleanup)
            logger.info(f"Unloaded model {old_id} before deleting it")
        return await _in_thread(_on_job, delete_updated_model, job_id) or []


def _cards_waiting(conversation_ids: List[int]) -> List[int]:
    if not conversation_ids:
        return []
    db = SessionLocal()
    try:
        rows = db.query(ToolApproval.conversation_id).filter(
            ToolApproval.conversation_id.in_(conversation_ids),
            ToolApproval.status == APPROVAL_PENDING,
        )
        return [conversation_id for (conversation_id,) in rows.distinct()]
    finally:
        db.close()


async def _refuse_cards(conversation_ids: List[int], checkpointer) -> None:
    """Refuse the approval cards that wait in these conversations."""
    from src.domains.conversations import approvals
    from src.domains.conversations.services import ConversationService

    for conversation_id in await run_in_threadpool(_cards_waiting, conversation_ids):
        db = SessionLocal()
        try:
            await ConversationService(db, checkpointer).settle_approval_for(
                conversation_id, approvals.CAUSE_MODEL_CHANGE
            )
        except Exception:
            logger.exception(
                f"Could not refuse the approval card of conversation {conversation_id} "
                f"after its model was updated"
            )
        finally:
            await run_in_threadpool(db.close)


async def _finish(job_id: int, checkpointer) -> None:
    old = await _tried(lambda: run_in_threadpool(_on_job, _old_model, job_id), job_id)
    if old is None:
        return
    moved: List[int] = []
    if await _tried(lambda: run_in_threadpool(_on_job, check_new_model, job_id), job_id):
        moved = await _tried(lambda: _move(job_id, *old), job_id)
        await _refuse_cards(moved, checkpointer)
    deleting = await _tried(lambda: run_in_threadpool(_on_job, _is_moved, job_id), job_id)
    while moved or deleting:
        # A turn, a title or a compaction that read one of these
        # conversations before it moved may not have asked for the model yet,
        # and may still ask for an approval under the old one.
        await conversation_turns.wait_current()
        await _refuse_cards(moved, checkpointer)
        if not deleting:
            return
        moved = await _tried(lambda: _delete(job_id, *old), job_id)
        deleting = bool(moved)


def _is_moved(_db: Session, job: DownloadJobModel) -> bool:
    return job.update_state == UPDATE_MOVED


async def _give_up(job_id: int) -> None:
    """Record the failure, however long the database takes to accept it: until
    then the update reads as under way, and nothing can be done with it."""
    while True:
        try:
            await run_in_threadpool(_on_job, give_up, job_id)
            return
        except Exception as e:
            logger.warning(f"Could not record the failure of download job {job_id}'s update: {e}")
            await _pause(RETRY_DELAYS_S[-1])


async def finish_update(job_id: int, checkpointer) -> None:
    """The end of an update, once its download task has returned.

    Runs on the application's event loop, the one the generation lock lives
    on. Nobody awaits it: what fails is recorded here and on the job.
    """
    try:
        try:
            await _finish(job_id, checkpointer)
        except _Stopping:
            raise
        except Exception:
            logger.exception(f"Model update of download job {job_id} given up")
            await _give_up(job_id)
    except _Stopping:
        logger.info(f"Model update of download job {job_id} is left to the next start")
