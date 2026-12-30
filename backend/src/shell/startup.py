"""The shell's start: finish what a crash interrupted, then clear the mirrors.

In the lifespan, before the routes serve and before the work folders'
orphan sweep (``ephemeral.sweep_at_start``):

1. ``cow.recover`` on every work folder of this instance: an apply a crash
   interrupted after its journal's commit is rolled forward (its ops are
   idempotent, checked by inode), one never committed is discarded when it
   holds no original. An apply folder that still holds originals without a
   journal, an invalid journal, or a folder of another shape is left in
   place and logged (a WARNING): never deleted. A folder that fails is one
   WARNING, and the others are still recovered;
2. the same for the applies recorded in folders of the user's
   (``src.shell.applies``), for the ones whose folder answers now;
3. this instance's mirrors left over are deleted (``mirrors.sweep_at_start``).

Blocking (file system): call it from a thread.
"""

from __future__ import annotations

from pathlib import Path

from src.core.logging import logger
from src.domains.conversations import workdirs
from src.shell import applies, cow, folders, mirrors
from src.utils.trash import send_to_trash


def recover_at_start() -> dict:
    """Recover every work folder, then sweep the mirrors; returns counts. A
    folder that fails is one WARNING and waits for the next start; the
    others and the mirror sweep run all the same."""
    folders.remember_erudi_folders()
    recovered = failed = 0
    for folder, _marker in workdirs.own_workdirs():
        try:
            lines = cow.recover(folder, lambda path: send_to_trash(Path(path)))
        except Exception:
            failed += 1
            logger.warning(
                f"Work folder {folder.name} could not be recovered; the next start tries again",
                exc_info=True,
            )
            continue
        for line in lines:
            recovered += 1
            if "left" in line:
                logger.warning(f"Work folder {folder.name}: {line}")
            else:
                logger.info(f"Work folder {folder.name}: {line}")
    chosen = list({(folder, volume) for folder, volume, _token in applies.pending()})
    away = set(folders.missing_among(chosen))
    for i, (folder, _volume) in enumerate(chosen):
        if i in away:
            logger.warning(f"Folder {folder.name} is not there: its apply is finished when it is")
            continue
        try:
            recovered += applies.finish(folder, lambda path: send_to_trash(Path(path)))
        except Exception:
            failed += 1
            logger.warning(
                f"Folder {folder.name} could not be recovered; its next command tries again",
                exc_info=True,
            )
    try:
        swept = mirrors.sweep_at_start()
    except OSError:
        swept = 0
        logger.warning("Shell mirrors could not all be deleted at startup", exc_info=True)
    logger.info(
        f"Shell at startup: applies recovered={recovered}, folders failed={failed}, "
        f"mirrors deleted={swept}"
    )
    return {"recovered": recovered, "failed": failed, "mirrors": swept}
