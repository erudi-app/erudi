"""The database steps of a model update (``src.domains.llms.model_update``):
what each one checks, moves or deletes, and the state it leaves on the job.

Blocking, and free of the engine's lock: ``update_runner`` runs them while the
app is in use, ``finish_updates_at_start`` before it serves anything.
"""

from __future__ import annotations

import os
from typing import List, Optional

from sqlalchemy.orm import Session

from src.core.logging import logger
from src.database.generation_hints import resolve_sampling_defaults
from src.domains.knowledge_base.repository import COPIED_FIELDS
from src.domains.llms.deletion import delete_model
from src.domains.llms.repository import (
    Llm_Repository,
    Model_Defaults_Repository,
    detect_supports_vision,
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

# Why an installed update moved nothing (``update_error_code``).
ERROR_LOSES_IMAGES = "loses_images"
ERROR_NEW_MODEL_MISSING = "new_model_missing"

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
