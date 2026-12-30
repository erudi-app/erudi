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

import shutil
from typing import Any, Optional

from fastapi import status as http_status
from sqlalchemy.orm import Session

from src.core import config
from src.core.exceptions import StateConflictException
from src.core.logging import logger
from src.domains.llms.repository import Download_Job_Repository, Llm_Repository
from src.domains.llms.updates import compute_updates
from src.entities.Llm import Llm

# Why an update is refused (409, ``detail.reason``).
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
    if target is None:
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
