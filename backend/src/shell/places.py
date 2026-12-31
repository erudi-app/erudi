"""Where a path of the shell is on the disk, for the commands that read files
themselves (``doc``, ``look``, ``install-skill``): through the folders mounted in
the instance that runs them, so they reach nothing ``cat`` does not."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
from typing import Iterable


def absolute(path: str, pwd: str) -> PurePosixPath:
    """``path`` against ``pwd``, ``.`` and ``..`` folded (the VFS root stops ``..``)."""
    p = PurePosixPath(path if path.startswith("/") else f"{pwd}/{path}")
    parts: list = []
    for part in p.parts[1:]:
        if part == "..":
            if parts:
                parts.pop()
        elif part not in (".", ""):
            parts.append(part)
    return PurePosixPath("/", *parts)


def on_disk(name: str, cwd: str, places: Iterable[tuple]) -> tuple:
    """``(whether a mounted folder holds the path, its real path)``: None for one
    whose links lead out of its folder. ``places``: ``(path in the shell, folder)``."""
    path = str(absolute(name, cwd))
    for mount, folder in sorted(places, key=lambda place: -len(place[0])):
        if path == mount or path.startswith(f"{mount}/"):
            root = os.path.realpath(folder)
            real = os.path.realpath(os.path.join(root, *path[len(mount) :].split("/")))
            inside = real == root or real.startswith(root + os.sep)
            return True, Path(real) if inside else None
    return False, None
