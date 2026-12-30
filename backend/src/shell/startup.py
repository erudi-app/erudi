"""The shell's start: finish what a crash interrupted, then clear the mirrors.

In the lifespan, before the routes serve and before the work folders'
orphan sweep (``ephemeral.sweep_at_start``):

1. ``cow.recover`` on every work folder of this instance: an apply a crash
   interrupted after its journal's commit is rolled forward (its ops are
   idempotent, checked by inode), one never committed is discarded when it
   holds no original. An apply folder that still holds originals without a
   journal is left in place and logged (a WARNING): never deleted;
2. this instance's mirrors left over are deleted (``mirrors.sweep_at_start``).

Blocking (file system): call it from a thread.
"""

from __future__ import annotations

from pathlib import Path

from src.core.logging import logger
from src.domains.conversations import workdirs
from src.shell import cow, mirrors
from src.utils.trash import send_to_trash


def recover_at_start() -> dict:
    """Recover every work folder, then sweep the mirrors; returns counts."""
    recovered = 0
    for folder, _marker in workdirs.own_workdirs():
        for line in cow.recover(folder, lambda path: send_to_trash(Path(path))):
            recovered += 1
            if "left untouched" in line:
                logger.warning(f"Work folder {folder.name}: {line}")
            else:
                logger.info(f"Work folder {folder.name}: {line}")
    swept = mirrors.sweep_at_start()
    logger.info(f"Shell at startup: applies recovered={recovered}, mirrors deleted={swept}")
    return {"recovered": recovered, "mirrors": swept}
