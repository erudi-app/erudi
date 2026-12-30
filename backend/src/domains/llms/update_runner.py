"""Finishing a model update while the app runs (``src.domains.llms.model_update``):
the steps of ``update_steps``, placed among the turns that use the models."""

from __future__ import annotations

import asyncio
from typing import Any, Callable, List, Optional

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from src.core import config
from src.core.logging import logger
from src.database.core import SessionLocal
from src.domains.conversations.turns import conversation_turns
from src.domains.llms.deletion import is_resident
from src.domains.llms.repository import Llm_Repository
from src.domains.llms.update_steps import apply_update, delete_updated_model
from src.engines.base_engine import (
    HOLDER_MAINTENANCE,
    HOLDER_UNLOAD,
    GenerationHolder,
    ModelRef,
    wait_shielded,
)
from src.entities.DownloadJob import UPDATE_DONE, UPDATE_MOVED, UPDATE_PENDING, DownloadJobModel

# ============ Finishing an update while the app runs ============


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


def _update_facts(db: Session, job: DownloadJobModel) -> Optional[dict]:
    """The old model of an update still to finish, read once (None when the
    download did not complete, or nothing is left to do)."""
    if job.status != "completed" or job.update_state not in (UPDATE_PENDING, UPDATE_MOVED):
        return None
    old = Llm_Repository(db).get_by_id(job.update_of_llm_id)
    return {"id": old.id, "link": old.link} if old is not None else {"id": None, "link": None}


def _state_of(_db: Session, job: DownloadJobModel) -> Optional[str]:
    return job.update_state


async def _in_thread(fn: Callable, *args) -> Any:
    """``fn`` in a worker thread, waited for to its end even when cancelled:
    the generation lock its caller holds must outlive it."""
    task = asyncio.get_running_loop().create_task(asyncio.to_thread(fn, *args))
    if await wait_shielded(task):
        raise asyncio.CancelledError()
    return task.result()


async def _refuse_cards(conversation_ids: List[int], checkpointer) -> None:
    from src.domains.conversations import approvals
    from src.domains.conversations.services import ConversationService

    for conversation_id in conversation_ids:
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


async def _move(job_id: int, old: dict) -> List[int]:
    """``apply_update`` under the generation lock. The loaded child may be
    keyed to an assistant whose weights just changed: it is re-keyed to the
    old model, which it still serves, so the assistant's next turn loads the
    new one."""
    engine = config.LLM_Engine
    async with engine.generation_guard(GenerationHolder(HOLDER_MAINTENANCE)):
        waiting = await _in_thread(_on_job, apply_update, job_id)
        state = await _in_thread(_on_job, _state_of, job_id)
        if old["link"] and state in (UPDATE_MOVED, UPDATE_DONE):
            engine.adopt_loaded_model(old["id"], old["link"])
    return waiting


async def _delete_old_model(job_id: int, old: dict) -> List[int]:
    """Delete the old model once nothing uses it.

    A turn, a title or a compaction that read its conversation before the
    move may not have asked for the model yet: the work open now is waited
    for. Then the generation lock: whoever holds it or queues for it goes
    first (the Arena included), and nothing loads the old weights while they
    are unloaded and deleted.
    """
    await conversation_turns.wait_current()
    if conversation_turns.is_stopping():
        logger.info(f"Deleting model {old['id']} after its update is left to the next start")
        return []
    engine = config.LLM_Engine
    ref = ModelRef(old["id"], old["link"])
    # A load of the old model a stopped request left running is stopped; a
    # load of another model is waited for (``settle_pending_load``).
    async with engine.generation_guard(GenerationHolder(HOLDER_UNLOAD), model=ref, stop_load=True):
        if is_resident(old["id"], old["link"]):
            await _in_thread(engine.cleanup)
            logger.info(f"Unloaded model {old['id']} before deleting it")
        return await _in_thread(_on_job, delete_updated_model, job_id)


async def finish_update(job_id: int, checkpointer) -> None:
    """The end of an update, once its download task has returned.

    Runs on the application's event loop, the one the generation lock lives
    on. A failure is recorded here, nobody awaits it: the job keeps its
    state, and the next start takes the update up from there.
    """
    try:
        old = await run_in_threadpool(_on_job, _update_facts, job_id)
        if old is None:
            return
        await _refuse_cards(await _move(job_id, old) or [], checkpointer)
        if await run_in_threadpool(_on_job, _state_of, job_id) == UPDATE_MOVED:
            await _refuse_cards(await _delete_old_model(job_id, old) or [], checkpointer)
    except Exception:
        logger.exception(
            f"Model update of download job {job_id} could not be finished; "
            f"the next start takes it up again"
        )
