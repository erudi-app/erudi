"""The copy-on-write check of ``backend --bashkit-probe`` (#541).

Registered in ``src.core.bashkit_probe.EXTRA_CHECKS`` when imported (run.py
imports it before the probe runs): on a throwaway folder, the mirror this
system builds (an APFS clone or hard links), a bashkit command run on it, its
effects measured, then applied with a no-replace rename and a local Trash
folder (never the system's): what the frozen backend needs of ``ctypes``
(``clonefile``, ``renamex_np``/``renameat2``) and of the file system.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path

from src.core.bashkit_probe import EXTRA_CHECKS
from src.shell import cow
from src.shell.session import MODE_CLONE, probe_mode


def _check(root: Path) -> str:
    from bashkit import Bash

    real, mirrors, trash = root / "real", root / "mirrors", root / "trash"
    for folder in (real, mirrors, trash):
        folder.mkdir()
    (real / "a.txt").write_text("alpha\n", encoding="utf-8")
    (real / "b.txt").write_text("bravo\n", encoding="utf-8")
    mode = probe_mode(mirrors, real / "x")
    mirror = mirrors / "m"
    mirror.mkdir()
    clone = mode == MODE_CLONE
    R0, M0 = cow.build_mirror(real, mirror, clone=clone)
    bash = Bash(
        cwd="/workspace",
        timeout_seconds=30,
        mounts=[{"host_path": str(mirror), "vfs_path": "/workspace", "writable": True}],
        allowed_mount_paths=[str(root)],
    )

    async def run():
        return await bash.execute("mv a.txt c.txt && rm b.txt && echo new > d.txt")

    result = asyncio.run(run())
    if result.exit_code != 0:
        raise AssertionError(f"command failed: {result.stderr!r}")
    M1 = cow.scan(mirror, skip_reserved=False)
    plan = cow.diff(
        R0, M0, M1, content_changed=cow.content_changed_in(mirror, real) if clone else None
    )
    moved_ino = R0["a.txt"].ino
    cow.apply(real, mirror, plan, R0, M1, lambda p: shutil.move(p, trash / os.path.basename(p)))
    names = sorted(p.name for p in real.iterdir())
    if names != ["c.txt", "d.txt"] or (real / "c.txt").stat().st_ino != moved_ino:
        raise AssertionError(f"apply left {names}")
    if sorted(p.name for p in trash.iterdir()) != ["b.txt"]:
        raise AssertionError("the deleted file is not in the Trash folder")
    return f"mirror={mode}, moved in place, deleted to the Trash folder"


EXTRA_CHECKS.append(("copy_on_write", _check))
