"""Updating an installed model to its newer release (#560).

The user confirms an update from its preview (``preview_update``). The new
release is an ordinary download whose job says which model it updates
(``download_jobs.update_*``), so everything a download does -- progress,
cancel, failure, the interruption by a quit -- is the download's own, and
none of it touches the old model. Once the new model is installed and its
capabilities are read, ``finish_update`` does the rest:

1. ``apply_update``: one transaction moves the old model's conversations,
   points its knowledge-base assistants at the new weights and carries over
   the values saved with ``/config global``; the same commit turns the job
   from ``pending`` to ``moved`` (``done`` when the user keeps the old model);
2. the approval cards asked under the old model are refused, as on a model
   switch: the new model never answers a step it did not write;
3. ``_delete_old_model``: once no work that may still load the old weights is
   left, and under the engine's generation lock, the old model is unloaded if
   it is the loaded one, then deleted, and the job is ``done``.

The state on the job row is what a crash leaves behind: ``pending`` on a
completed download means the move is due, ``moved`` that the deletion is. The
next start finishes either (``finish_updates_at_start``). An old model still
in use is waited for, never interrupted; if the app stops first, the next
start deletes it.

What names a model elsewhere, and what the move does with it:

* ``conversations.llm_id``: moved;
* ``llms.link`` of the KB assistants (a copy of the base's): ``COPIED_FIELDS``
  are copied from the new model, as a re-bind does; the assistants keep their
  ids, so their conversations and saved values stay theirs;
* ``model_defaults.llm_id``: ``_carry_defaults``;
* ``download_jobs.local_model_id`` and ``kb_jobs.base_model_id`` /
  ``new_model_id``: records of what was downloaded or built on what; left as
  they are, NULL once the old row is deleted.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from typing import Any, Callable, List, Optional

from fastapi import status as http_status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from src.core import config
from src.core.exceptions import StateConflictException
from src.core.logging import logger
from src.database.core import SessionLocal
from src.database.generation_hints import resolve_sampling_defaults
from src.domains.conversations.turns import conversation_turns
from src.domains.knowledge_base.repository import COPIED_FIELDS
from src.domains.llms.deletion import delete_model, is_resident
from src.domains.llms.repository import (
    Download_Job_Repository,
    Llm_Repository,
    Model_Defaults_Repository,
    detect_supports_vision,
)
from src.domains.llms.updates import compute_updates
from src.engines.base_engine import (
    HOLDER_MAINTENANCE,
    HOLDER_UNLOAD,
    GenerationHolder,
    ModelRef,
    wait_shielded,
)
from src.entities.Conversation import Conversation
from src.entities.DownloadJob import (
    UPDATE_DONE,
    UPDATE_MOVED,
    UPDATE_NOT_APPLIED,
    UPDATE_PENDING,
    DownloadJobModel,
)
from src.entities.Llm import Llm
from src.entities.ToolApproval import APPROVAL_PENDING, ToolApproval

# Why an update is refused (409, ``detail.reason``).
REASON_NO_UPDATE = "no_update"
REASON_TARGET_CHANGED = "target_changed"
REASON_DOWNLOAD_RUNNING = "download_running"
REASON_DISK_FULL = "disk_full"

# Why an installed update moved nothing (``update_error_code``).
ERROR_LOSES_IMAGES = "loses_images"
ERROR_NEW_MODEL_MISSING = "new_model_missing"

# What an update leaves free on the disk: the database, the logs and the
# system write to the same one while the download runs.
DISK_MARGIN_BYTES = 1024**3

# The values of ``/config global`` that say how the user works with a model
# rather than how that model samples: they follow to its newer release. The
# temperature and top-p were set against the old model; the new publisher's
# recommendation applies, as on a model switch.
_CARRIED_DEFAULTS = (
    "reasoning_effort",
    "compaction_threshold",
    "web_search_enabled",
    "custom_prompt",
)


def _refusal(reason: str, message: str, **detail: Any) -> StateConflictException:
    return StateConflictException(
        message,
        status_code=http_status.HTTP_409_CONFLICT,
        detail={"reason": reason, **detail},
    )


# ============ Preview and checks before the start ============


def _free_disk_bytes() -> Optional[int]:
    try:
        return shutil.disk_usage(config.LLM_DIR).free
    except OSError as e:
        logger.warning(f"Could not read the free space of {config.LLM_DIR}: {e}")
        return None


def preview_update(db: Session, llm: Llm) -> dict:
    """What updating ``llm`` would do (``ModelUpdatePreview``), computed now.

    Raises:
        StateConflictException: 409 ``no_update``: no newer release to
            download (none, none that fits, already installed, or a KB
            assistant, whose base carries the update).
    """
    llm_repo = Llm_Repository(db)
    target = None
    if llm.local == 1:
        target = compute_updates(db, llm_repo.get_all_local())[llm.id]["target"]
    if target is None or target["installed_llm_id"] is not None:
        raise _refusal(REASON_NO_UPDATE, f"There is no update to download for '{llm.name}'.")
    new_size, old_size = target["artifact_size_bytes"], llm.artifact_size_bytes
    assistants = llm_repo.get_dependent_assistants(llm)
    free = _free_disk_bytes()
    required = new_size + DISK_MARGIN_BYTES if new_size else None
    return {
        "llm_id": llm.id,
        "name": llm.name,
        "target": {
            field: target[field]
            for field in ("llm_id", "name", "base_repo", "release_date", "artifact_size_bytes")
        },
        "size_difference_bytes": new_size - old_size if new_size and old_size else None,
        "conversation_count": llm_repo.count_conversations(llm.id),
        "assistant_count": len(assistants),
        "assistant_conversation_count": sum(llm_repo.count_conversations(a.id) for a in assistants),
        "disk_free_bytes": free,
        "disk_required_bytes": required,
        "enough_disk": free is None or required is None or free >= required,
    }


def confirmed_target(db: Session, llm: Llm, target_base_repo: str) -> Llm:
    """The catalog row an update of ``llm`` downloads, checked against the
    release the user confirmed and against what else would stop it.

    Raises:
        StateConflictException: 409 with ``detail.reason``: ``no_update``,
            ``target_changed`` (``detail.preview`` is the new preview),
            ``download_running`` or ``disk_full``.
    """
    preview = preview_update(db, llm)
    target = preview["target"]
    if target["base_repo"] != target_base_repo:
        raise _refusal(
            REASON_TARGET_CHANGED,
            f"The update of '{llm.name}' is now {target['name']}; confirm it again.",
            preview=preview,
        )
    if Download_Job_Repository(db).has_unfinished():
        raise _refusal(REASON_DOWNLOAD_RUNNING, "Another model is being downloaded.")
    if not preview["enough_disk"]:
        raise _refusal(
            REASON_DISK_FULL,
            f"There is not enough free disk space to download {target['name']}.",
            disk_free_bytes=preview["disk_free_bytes"],
            disk_required_bytes=preview["disk_required_bytes"],
        )
    return Llm_Repository(db).get_by_id(target["llm_id"])


# ============ The move ============


def _follow_recommended_sampling(db: Session, llm_ids: List[int], old: Llm, new: Llm) -> None:
    """Give the conversations still on the old model's recommended sampling
    the new model's. A value the user set differently is theirs and stays."""
    before, after = resolve_sampling_defaults(old), resolve_sampling_defaults(new)
    for field in ("temperature", "top_p", "max_tokens"):
        column = getattr(Conversation, field)
        db.query(Conversation).filter(
            Conversation.llm_id.in_(llm_ids), column == getattr(before, field)
        ).update(
            # The column's own value: an update is no activity, and the
            # history keeps its order.
            {column: getattr(after, field), Conversation.updated_at: Conversation.updated_at},
            synchronize_session=False,
        )


def _carry_defaults(db: Session, old: Llm, new: Llm) -> None:
    """Save ``_CARRIED_DEFAULTS`` of the old model for the new one, where the
    new one has nothing saved."""
    repo = Model_Defaults_Repository(db)
    saved = repo.get(old.id)
    if saved is None:
        return
    own = repo.get(new.id)
    carried = {
        field: getattr(saved, field)
        for field in _CARRIED_DEFAULTS
        if getattr(saved, field) is not None and getattr(own, field, None) is None
    }
    if carried:
        repo.save(new.id, carried)


def _move_dependents(db: Session, old: Llm, new: Llm) -> List[int]:
    """Point everything that uses ``old`` at ``new`` (not committed).

    Returns the ids of the moved conversations, assistants' included, whose
    approval card still waits.
    """
    assistants = Llm_Repository(db).get_dependent_assistants(old)
    llm_ids = [old.id, *(a.id for a in assistants)]
    waiting = [
        conversation_id
        for (conversation_id,) in db.query(ToolApproval.conversation_id)
        .join(Conversation, Conversation.id == ToolApproval.conversation_id)
        .filter(Conversation.llm_id.in_(llm_ids), ToolApproval.status == APPROVAL_PENDING)
        .distinct()
    ]
    _follow_recommended_sampling(db, llm_ids, old, new)
    moved = (
        db.query(Conversation)
        .filter(Conversation.llm_id == old.id)
        .update(
            {Conversation.llm_id: new.id, Conversation.updated_at: Conversation.updated_at},
            synchronize_session=False,
        )
    )
    for assistant in assistants:
        for field in COPIED_FIELDS:
            setattr(assistant, field, getattr(new, field))
    db.flush()
    if moved or assistants:
        logger.info(
            f"Model update {old.id} -> {new.id}: moved {moved} conversation(s) and "
            f"{len(assistants)} KB assistant(s)"
        )
    return waiting


def _installed(llm: Optional[Llm]) -> bool:
    return llm is not None and llm.local == 1 and bool(llm.link) and os.path.exists(llm.link)


def _rows(db: Session, job: DownloadJobModel) -> tuple:
    """The old and the new model's rows (None once deleted)."""
    repo = Llm_Repository(db)
    return repo.get_by_id(job.update_of_llm_id), repo.get_by_id(job.local_model_id)


def _not_applied(job: DownloadJobModel, code: str, why: str) -> None:
    job.update_state = UPDATE_NOT_APPLIED
    job.update_error_code = code
    logger.warning(
        f"Model update of download job {job.id} not applied (code={code}): {why}; "
        f"model {job.update_of_llm_id} is kept as it was"
    )


def apply_update(db: Session, job: DownloadJobModel) -> List[int]:
    """Move everything from the old model to the new one, in one transaction
    with the job's state; the conversations whose card must be refused.

    Does nothing unless the job is a completed download whose move is due.
    Nothing moves either, and the state says why, when the new model is no
    longer installed or when its files read no image while the old one's do
    (the catalog speaks for the base release, the files for the quant).
    """
    if job.status != "completed" or job.update_state != UPDATE_PENDING:
        return []
    old, new = _rows(db, job)
    waiting: List[int] = []
    if not _installed(new):
        _not_applied(job, ERROR_NEW_MODEL_MISSING, "the new model is no longer installed")
    elif old is None:
        # Deleted meanwhile: there is nothing left to update.
        job.update_state = UPDATE_DONE
    elif detect_supports_vision(old.link) and detect_supports_vision(new.link) is False:
        _not_applied(job, ERROR_LOSES_IMAGES, f"model {new.id} does not read images")
    else:
        _carry_defaults(db, old, new)
        waiting = _move_dependents(db, old, new)
        job.update_state = UPDATE_DONE if job.update_keep_old else UPDATE_MOVED
    db.commit()
    return waiting


def delete_updated_model(db: Session, job: DownloadJobModel) -> List[int]:
    """Delete the old model of a ``moved`` update, in one transaction with the
    job's state. The caller made sure nothing runs on its weights.

    What was bound to it since the move (a conversation opened on it while it
    was still listed) moves first. Kept if the new model is gone meanwhile.
    """
    if job.update_state != UPDATE_MOVED:
        return []
    old, new = _rows(db, job)
    waiting: List[int] = []
    if old is None:
        job.update_state = UPDATE_DONE
    elif not _installed(new):
        _not_applied(job, ERROR_NEW_MODEL_MISSING, "the new model is no longer installed")
    else:
        old_id = old.id
        # No row can be bound to it from here to the commit.
        db.query(Llm.id).filter(Llm.id == old_id).with_for_update().one()
        waiting = _move_dependents(db, old, new)
        job.update_state = UPDATE_DONE
        delete_model(old, Llm_Repository(db))
        logger.info(f"Model update {old_id} -> {new.id}: the old model is deleted")
    db.commit()
    return waiting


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


# ============ Finishing an update at the next start ============


def finish_updates_at_start(db: Session) -> int:
    """Finish the updates the last run left between the end of their download
    and the deletion of the old model; how many. Nothing is loaded and no
    request is served yet, and the approval cards still waiting are closed
    right after this. A failure (ERROR) leaves that update to the next start.
    """
    jobs = (
        db.query(DownloadJobModel)
        .filter(
            DownloadJobModel.status == "completed",
            DownloadJobModel.update_state.in_([UPDATE_PENDING, UPDATE_MOVED]),
        )
        .order_by(DownloadJobModel.id)
        .all()
    )
    finished = 0
    for job_id in [job.id for job in jobs]:
        try:
            job = db.get(DownloadJobModel, job_id)
            apply_update(db, job)
            delete_updated_model(db, job)
            finished += 1
        except Exception:
            db.rollback()
            logger.exception(f"Model update of download job {job_id} not finished at the start")
    return finished
