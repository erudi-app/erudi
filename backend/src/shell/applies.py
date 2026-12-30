"""The applies under way in the user's own folders (#541).

An apply works inside the folder it changes (``.erudi-apply-<token>/``,
``src.shell.cow``), so a crash leaves that name in a folder of the user's.
Before each apply in a chosen folder its token is written, with the folder,
in the agent's home (``applies/<instance id>/<token>.json``), and removed once
the apply left nothing behind. ``finish`` completes what is recorded:

* only what THIS instance recorded is ever acted on: an apply folder that
  came with the user's files (an archive, a copy of another computer's
  folder) is theirs;
* a folder that is not there (a drive unplugged during the apply) keeps its
  record, and is completed when it is back: at the next start, or at the
  first command that runs in it.

Blocking (file system): call from a thread.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

from src.core.logging import logger
from src.domains.conversations.workdirs import instance_id
from src.launcher.runtime_paths import ensure_home_dir, home_dir
from src.shell import cow

APPLIES_FOLDER = "applies"


def _root() -> Path:
    return home_dir() / APPLIES_FOLDER / instance_id()


def record(folder: Path, volume: Optional[str], token: str) -> None:
    """Before the apply ``token`` starts in ``folder``. Raises ``OSError``:
    an apply that cannot be recorded does not start."""
    ensure_home_dir()
    root = _root()
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{token}.json"
    draft = root / f"{token}.tmp"
    with open(draft, "w", encoding="utf-8") as f:
        json.dump({"folder": str(folder), "volume": volume}, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(draft, target)


def settle(folder: Path, token: str) -> None:
    """After the apply: forget it unless it left its folder behind."""
    if not os.path.lexists(folder / f"{cow.APPLY_PREFIX}{token}"):
        (_root() / f"{token}.json").unlink(missing_ok=True)


def pending() -> list[tuple[Path, Optional[str], str]]:
    """``(folder, volume, token)`` of every apply recorded and not settled."""
    root = _root()
    if not root.is_dir():
        return []
    found = []
    for entry in sorted(root.glob("*.json")):
        try:
            data = json.loads(entry.read_text(encoding="utf-8"))
            found.append((Path(data["folder"]), data["volume"], entry.stem))
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning(
                f"Shell: the record of apply {entry.stem} is not readable; left in place"
            )
    return found


def finish(folder: Path, trash) -> int:
    """Complete the applies recorded in ``folder``, which is there; returns
    how many were completed."""
    tokens = {token for f, _volume, token in pending() if f == folder}
    if not tokens:
        return 0
    done = 0
    for line in cow.recover(folder, trash, tokens=tokens):
        (logger.warning if "left" in line else logger.info)(f"Folder {folder.name}: {line}")
    for token in tokens:
        settle(folder, token)
        done += not (_root() / f"{token}.json").exists()
    return done
