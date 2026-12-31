"""The database steps of a model update (``src.domains.llms.model_update``):
what each one checks, moves or deletes, and the state it leaves on the job.

Blocking, and free of the engine's lock: ``update_runner`` runs them while the
app is in use, ``finish_updates_at_start`` before it serves anything.
"""

from __future__ import annotations

import os
from typing import Any, List, Optional, Tuple

from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from src.core import config
from src.core.exceptions import EngineException
from src.core.logging import logger
from src.database.generation_hints import resolve_sampling_defaults
from src.domains.knowledge_base.repository import fields_from_base
from src.domains.llms.deletion import delete_model
from src.domains.llms.repository import (
    Llm_Repository,
    Model_Defaults_Repository,
    detect_supports_vision,
    read_capabilities,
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

# Why an installed update moved nothing (``update_error_code``), and, for the
# last one, why the old model is still there after the move.
ERROR_LOSES_IMAGES = "loses_images"
ERROR_LOSES_TOOLS = "loses_tools"
ERROR_NEW_MODEL_UNUSABLE = "new_model_unusable"
ERROR_NEW_MODEL_MISSING = "new_model_missing"
ERROR_MOVE_FAILED = "move_failed"
ERROR_DELETE_FAILED = "delete_failed"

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


# ============ The move ============


def _follow_recommended_sampling(
    db: Session, conversation_ids: List[int], old: Llm, new: Llm
) -> None:
    """Give the conversations still on the old model's recommended sampling
    the new model's. A value the user set differently is theirs and stays."""
    before, after = resolve_sampling_defaults(old), resolve_sampling_defaults(new)
    for field in ("temperature", "top_p", "max_tokens"):
        column = getattr(Conversation, field)
        db.query(Conversation).filter(
            Conversation.id.in_(conversation_ids), column == getattr(before, field)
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


def _move_dependents(db: Session, old: Llm, new: Llm, *, keep_old: bool) -> List[int]:
    """Point everything that uses ``old`` at ``new`` (not committed); the
    conversations whose model changed, the assistants' included.

    With the old model kept, the ephemeral conversations stay on it: an open
    Arena panel compares the model it names.
    """
    assistants = Llm_Repository(db).get_dependent_assistants(old)
    affected = [c for (c,) in db.query(Conversation.id).filter(_uses(old, assistants, keep_old))]
    _follow_recommended_sampling(db, affected, old, new)
    moved = (
        db.query(Conversation)
        .filter(Conversation.id.in_(affected), Conversation.llm_id == old.id)
        .update(
            {Conversation.llm_id: new.id, Conversation.updated_at: Conversation.updated_at},
            synchronize_session=False,
        )
    )
    for assistant in assistants:
        for field, value in fields_from_base(new).items():
            setattr(assistant, field, value)
    db.flush()
    if moved or assistants:
        logger.info(
            f"Model update {old.id} -> {new.id}: moved {moved} conversation(s) and "
            f"{len(assistants)} KB assistant(s)"
        )
    return affected


def _uses(old: Llm, assistants: List[Llm], keep_old: bool) -> Any:
    own = Conversation.llm_id == old.id
    if keep_old:
        own = and_(own, Conversation.ephemeral.is_(False))
    return or_(own, Conversation.llm_id.in_([a.id for a in assistants]))


def is_installed(llm: Optional[Llm]) -> bool:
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


def is_move_due(job: DownloadJobModel) -> bool:
    return job.status == "completed" and job.update_state == UPDATE_PENDING


# ============ May the new model replace the old one? ============


class CapabilityUnknown(Exception):
    """A capability the old model has could not be read on the new one: the
    old model is kept, and the user can start the update again, which reads it
    again. Not a refusal for good: nothing says the new model lacks it."""


def _calls_tools(db: Session, llm: Llm) -> Optional[bool]:
    """Whether the engine parses the model's tool calls; None when it could
    not be read. What the download could not read is read once more (a
    download the start completed was never probed)."""
    flags = (llm.supports_tools, llm.supports_tools_wire)
    if False not in flags and None in flags:
        found = read_capabilities(llm.link)
        flags = (found["supports_tools"], found["supports_tools_wire"])
        llm.supports_tools, llm.supports_tools_wire = flags
        db.flush()
    if False in flags:
        return False
    return None if None in flags else True


def _why_not(db: Session, old: Llm, new: Llm) -> Optional[Tuple[str, str]]:
    """The code and the reason ``new`` may not replace ``old``, or None.

    The catalog speaks for the base release; these read the files that were
    downloaded, and load nothing. Raises ``CapabilityUnknown``.
    """
    try:
        config.LLM_Engine.assert_complete_artifact(new.link)
    except EngineException as e:
        return ERROR_NEW_MODEL_UNUSABLE, f"model {new.id} could not load: {e.message}"
    if detect_supports_vision(old.link):
        images = detect_supports_vision(new.link)
        if images is None:
            raise CapabilityUnknown(f"whether model {new.id} reads images")
        if not images:
            return ERROR_LOSES_IMAGES, f"model {new.id} does not read images"
    if old.supports_tools and old.supports_tools_wire:
        tools = _calls_tools(db, new)
        if tools is None:
            raise CapabilityUnknown(f"whether model {new.id} calls tools")
        if not tools:
            return ERROR_LOSES_TOOLS, f"model {new.id} does not call tools"
    return None


def check_new_model(db: Session, job: DownloadJobModel) -> bool:
    """Whether the move of ``job`` is due and may be made; the job says why
    when it may not. Reads files, for minutes at worst: never under the
    generation lock."""
    if not is_move_due(job):
        return False
    old, new = _rows(db, job)
    if not is_installed(new):
        _not_applied(job, ERROR_NEW_MODEL_MISSING, "the new model is no longer installed")
    elif old is not None and (refusal := _why_not(db, old, new)):
        _not_applied(job, *refusal)
    db.commit()
    return is_move_due(job)


# ============ The steps ============


def move_to_new_model(db: Session, job: DownloadJobModel) -> List[int]:
    """Move everything from the old model to the new one, in one transaction
    with the job's state; the conversations whose model changed.

    ``check_new_model`` allowed it. Does nothing unless the move is due.
    """
    if not is_move_due(job):
        return []
    old, new = _rows(db, job)
    affected: List[int] = []
    if not is_installed(new):
        _not_applied(job, ERROR_NEW_MODEL_MISSING, "the new model is no longer installed")
    elif old is None:
        # Deleted meanwhile: there is nothing left to update.
        job.update_state = UPDATE_DONE
    else:
        _carry_defaults(db, old, new)
        affected = _move_dependents(db, old, new, keep_old=job.update_keep_old)
        job.update_state = UPDATE_DONE if job.update_keep_old else UPDATE_MOVED
    db.commit()
    return affected


def delete_updated_model(db: Session, job: DownloadJobModel) -> List[int]:
    """Delete the old model of a ``moved`` update, in one transaction with the
    job's state. The caller made sure nothing runs on its weights.

    What was bound to it since the move (a conversation opened on it while it
    was still listed) moves first; then nothing is deleted yet and these
    conversations are returned: a turn of theirs may have read the old model.
    The caller waits for it and calls again. Empty: there is nothing left to
    do. Kept if the new model is gone meanwhile.
    """
    if job.update_state != UPDATE_MOVED:
        return []
    old, new = _rows(db, job)
    if old is None:
        job.update_state, job.update_error_code = UPDATE_DONE, None
    elif not is_installed(new):
        _not_applied(job, ERROR_NEW_MODEL_MISSING, "the new model is no longer installed")
    else:
        old_id = old.id
        # No row can be bound to it from here to the commit.
        db.query(Llm.id).filter(Llm.id == old_id).with_for_update().one()
        late = _move_dependents(db, old, new, keep_old=False)
        if late:
            db.commit()
            return late
        # An update that made ``old`` the new model, and could not delete the
        # one before it, follows to its successor.
        db.query(DownloadJobModel).filter(
            DownloadJobModel.local_model_id == old_id,
            DownloadJobModel.update_state == UPDATE_MOVED,
        ).update({"local_model_id": new.id}, synchronize_session=False)
        job.update_state, job.update_error_code = UPDATE_DONE, None
        delete_model(old, Llm_Repository(db))
        logger.info(f"Model update {old_id} -> {new.id}: the old model is deleted")
    db.commit()
    return []


def give_up(db: Session, job: DownloadJobModel) -> None:
    """Record that a step of ``job`` failed for good, so the user can act: the
    move (the old model is as it was) or the deletion (the next start tries it
    again)."""
    if is_move_due(job):
        job.update_state, job.update_error_code = UPDATE_NOT_APPLIED, ERROR_MOVE_FAILED
    elif job.update_state == UPDATE_MOVED:
        job.update_error_code = ERROR_DELETE_FAILED
    db.commit()


# ============ Finishing an update at the next start ============


def finish_updates_at_start(db: Session) -> int:
    """Finish the updates the last run left between the end of their download
    and the deletion of the old model; how many. Nothing is loaded and no
    request is served yet, and the approval cards still waiting are closed
    right after this. A step that fails is given up (ERROR)."""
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
            if check_new_model(db, job):
                move_to_new_model(db, job)
            while delete_updated_model(db, job):
                pass  # what was still bound to the old model moved first
            finished += 1
        except Exception:
            db.rollback()
            logger.exception(f"Model update of download job {job_id} not finished at the start")
            give_up(db, db.get(DownloadJobModel, job_id))
    return finished
