"""Updating an installed model to its newer release (#560).

The user confirms an update from its preview (``preview_update``). The new
release is an ordinary download whose job says which model it updates
(``download_jobs.update_*``), so everything a download does -- progress,
cancel, failure, the interruption by a quit -- is the download's own, and
none of it touches the old model. Once the new model is installed and its
capabilities are read, ``update_runner.finish_update`` does the rest, with the
database steps of ``update_steps``:

1. the new model's files are checked, and its capabilities against the old
   one's: a model that could not load, or that would take images or tool
   calls away, replaces nothing;
2. one transaction moves the old model's conversations, points its
   knowledge-base assistants at the new weights and carries over the values
   saved with ``/config global``; the same commit turns the job from
   ``pending`` to ``moved`` (``done`` when the user keeps the old model);
3. the approval cards asked under the old model are refused, as on a model
   switch: the new model never answers a step it did not write;
4. once no work that may still load the old weights is left, and under the
   engine's generation lock, the old model is unloaded if it is the loaded
   one, then deleted, and the job is ``done``.

An old model still in use is waited for, never interrupted. The state on the
job row is what a crash leaves behind: ``pending`` on a completed download
means the move is due, ``moved`` that the deletion is; the next start finishes
either (``update_steps.finish_updates_at_start``). A step that fails is tried
again a few times, then given up with an error code: ``move_failed`` leaves
the old model as it was, free to be deleted or updated again, and that update
goes on from the model already installed (``resume_failed_move``).

What names a model elsewhere, and what the move does with it:

* ``conversations.llm_id``: moved. With the old model kept, the ephemeral
  ones stay: an open Arena panel names the model it compares;
* ``llms.link`` of the KB assistants (a copy of the base's): ``fields_from_base``
  are copied from the new model, as a re-bind does; the assistants keep their
  ids, so their conversations and saved values stay theirs;
* ``model_defaults.llm_id``: ``_carry_defaults``;
* ``download_jobs.local_model_id`` and ``kb_jobs.base_model_id`` /
  ``new_model_id``: records of what was downloaded or built on what; left as
  they are, NULL once the old row is deleted. One exception: an update that
  still has an old model to delete follows its new model to its successor.
"""

from __future__ import annotations

import shutil
from typing import Any, Dict, Optional

from fastapi import status as http_status
from sqlalchemy.orm import Session

from src.core import config
from src.core.exceptions import StateConflictException
from src.core.logging import logger
from src.database.catalog_facts import STATE_AVAILABLE
from src.domains.llms.repository import Download_Job_Repository, Llm_Repository
from src.domains.llms.update_steps import ERROR_MOVE_FAILED, is_installed
from src.domains.llms.updates import compute_updates, identity_of
from src.entities.DownloadJob import UPDATE_NOT_APPLIED, UPDATE_PENDING, DownloadJobModel
from src.entities.Llm import Llm

# Why an update is refused (409, ``detail.reason``).
REASON_UPDATING = "updating"
REASON_NO_UPDATE = "no_update"
REASON_TARGET_CHANGED = "target_changed"
REASON_DOWNLOAD_RUNNING = "download_running"
REASON_DISK_FULL = "disk_full"

# What an update leaves free on the disk: the database, the logs and the
# system write to the same one while the download runs.
DISK_MARGIN_BYTES = 1024**3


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


def refuse_while_updating(db: Session, llm: Llm) -> None:
    """409 ``updating`` while an update still needs ``llm``, as the model it
    replaces or as the one it installs. ``detail.downloading``: a cancel can
    still end it."""
    job = Download_Job_Repository(db).update_under_way(llm.id)
    if job is None:
        return
    downloading = job.status != "completed"
    way_out = "cancel the update first" if downloading else "try again in a moment"
    raise _refusal(
        REASON_UPDATING,
        f"'{llm.name}' is part of an update under way; {way_out}.",
        downloading=downloading,
        job_id=job.id,
    )


def _failed_moves(db: Session, llm_id: Optional[int] = None) -> Dict[int, DownloadJobModel]:
    """The updates whose move failed and whose new model is still installed,
    by old model: starting one again has nothing to download."""
    query = db.query(DownloadJobModel).filter(
        DownloadJobModel.status == "completed",
        DownloadJobModel.update_state == UPDATE_NOT_APPLIED,
        DownloadJobModel.update_error_code == ERROR_MOVE_FAILED,
        DownloadJobModel.update_of_llm_id.is_not(None),
    )
    if llm_id is not None:
        query = query.filter(DownloadJobModel.update_of_llm_id == llm_id)
    llm_repo = Llm_Repository(db)
    return {
        job.update_of_llm_id: job
        for job in query.order_by(DownloadJobModel.id)
        if is_installed(llm_repo.get_by_id(job.local_model_id))
    }


def _installed_target(db: Session, job: DownloadJobModel) -> dict:
    """The installed new model of ``job``, as an update's target."""
    new = Llm_Repository(db).get_by_id(job.local_model_id)
    return {
        "llm_id": new.id,
        "name": new.name,
        "base_repo": identity_of(new) or job.remote_model_link,
        "release_date": (new.catalog_facts or {}).get("release_date"),
        "artifact_size_bytes": new.artifact_size_bytes,
        "params_b": new.param_size,
    }


def updates_to_resume(db: Session) -> Dict[int, dict]:
    """The Update state of the models whose move failed (``GET /llms/local``):
    still available, on the model already installed."""
    return {
        old_id: {"state": STATE_AVAILABLE, "target": _installed_target(db, job)}
        for old_id, job in _failed_moves(db).items()
    }


def preview_update(db: Session, llm: Llm) -> dict:
    """What updating ``llm`` would do (``ModelUpdatePreview``), computed now.

    Raises:
        StateConflictException: 409 ``updating``: an update of it, or to it,
            is under way. 409 ``no_update``: no newer release to download
            (none, none that fits, already installed, or a KB assistant,
            whose base carries the update).
    """
    refuse_while_updating(db, llm)
    llm_repo = Llm_Repository(db)
    failed = _failed_moves(db, llm.id).get(llm.id)
    target = None
    if failed is not None:
        target = _installed_target(db, failed)
    elif llm.local == 1:
        target = compute_updates(db, llm_repo.get_all_local())[llm.id]["target"]
    if target is None:
        raise _refusal(REASON_NO_UPDATE, f"There is no update to download for '{llm.name}'.")
    new_size, old_size = target["artifact_size_bytes"], llm.artifact_size_bytes
    assistants = llm_repo.get_dependent_assistants(llm)
    free = _free_disk_bytes()
    to_download = failed is None
    required = new_size + DISK_MARGIN_BYTES if to_download and new_size else None
    return {
        "llm_id": llm.id,
        "name": llm.name,
        "target": {
            field: target[field]
            for field in ("llm_id", "name", "base_repo", "release_date", "artifact_size_bytes")
        },
        "to_download": to_download,
        "size_difference_bytes": new_size - old_size if new_size and old_size else None,
        "conversation_count": llm_repo.count_conversations(llm.id),
        "assistant_count": len(assistants),
        "assistant_conversation_count": sum(llm_repo.count_conversations(a.id) for a in assistants),
        "disk_free_bytes": free,
        "disk_required_bytes": required,
        "enough_disk": free is None or required is None or free >= required,
    }


def _confirmed_preview(db: Session, llm: Llm, target_base_repo: str) -> dict:
    """The preview computed now, refused (409 ``target_changed``, with it as
    ``detail.preview``) unless it names the release the user confirmed."""
    preview = preview_update(db, llm)
    target = preview["target"]
    if target["base_repo"] != target_base_repo:
        raise _refusal(
            REASON_TARGET_CHANGED,
            f"The update of '{llm.name}' is now {target['name']}; confirm it again.",
            preview=preview,
        )
    return preview


def resume_failed_move(
    db: Session, llm: Llm, target_base_repo: str, keep_old: bool
) -> Optional[DownloadJobModel]:
    """Take up the update of ``llm`` whose move failed: its job, ready for
    ``finish_update``, or None when there is none to take up.

    Raises:
        StateConflictException: 409 ``target_changed``.
    """
    job = _failed_moves(db, llm.id).get(llm.id)
    if job is None:
        return None
    _confirmed_preview(db, llm, target_base_repo)
    job.update_state, job.update_error_code = UPDATE_PENDING, None
    job.update_keep_old = keep_old
    db.commit()
    logger.info(f"Model update of download job {job.id} taken up again (keep_old={keep_old})")
    return job


def confirmed_target(db: Session, llm: Llm, target_base_repo: str) -> Llm:
    """The catalog row an update of ``llm`` downloads, checked against the
    release the user confirmed and against what else would stop it.

    Raises:
        StateConflictException: 409 with ``detail.reason``: ``updating``,
            ``no_update``, ``target_changed``, ``download_running`` or
            ``disk_full``.
    """
    preview = _confirmed_preview(db, llm, target_base_repo)
    target = preview["target"]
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
