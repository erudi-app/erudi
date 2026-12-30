"""The oracle of the copy-on-write corpus (``tests/test_shell_cow.py``),
ported from the 1.6.0 trial (work/160/trial-bashkit/cow_check.py).

What the mirror holds after the command is the truth: after the apply, the
real folder must match it object for object (tree, kinds, contents, symlink
targets, and every original file, dir and symlink the SAME object, by inode,
never a copy), and the Trash must hold exactly the originals the command
destroyed (plus the removed names of a file that lives on under another),
with nothing lost.
"""

from __future__ import annotations

import os
from pathlib import Path

from src.shell import cow


def sha(p: str) -> str:
    return cow.file_sha(p)


class LocalTrash:
    """Stands for send2trash: a same-volume rename into a folder, so a
    trashed object keeps its inode and can be checked."""

    def __init__(self, root: Path):
        root.mkdir(parents=True)
        self.root = root
        self.items: list[tuple[str, int]] = []  # (path at trash time, inode)

    def __call__(self, path: str) -> None:
        st = os.lstat(path)
        dst = self.root / f"{len(self.items):04d}_{os.path.basename(path)}"
        os.rename(path, dst)
        self.items.append((str(path), st.st_ino))

    def file_inodes(self) -> dict[int, str]:
        out = {}
        for d, dn, fn in os.walk(self.root):
            for n in fn + dn:
                p = os.path.join(d, n)
                if os.path.isfile(p) and not os.path.islink(p):
                    out[os.lstat(p).st_ino] = os.path.relpath(p, self.root)
        return out


def observe(mirror, M1) -> dict:
    """The expected end state, from the mirror: contents hashed, a symlink's
    target, whether a folder carries the mark of the mirror's own."""

    def value(q, n):
        if n.kind == "f":
            return sha(cow._abs(mirror, q))
        return n.target if n.kind == "l" else n.marked

    return {q: (n.kind, n.ino, value(q, n)) for q, n in M1.items()}


def real_shas(real, R0) -> dict[int, str]:
    """Content of every original file before the apply, by real inode."""
    return {n.ino: sha(cow._abs(real, p)) for p, n in R0.items() if n.kind == "f"}


def verify(real: Path, trash: LocalTrash, R0, M0, expected: dict, plan, r0sha=None) -> list:
    """The problems of an applied case (empty: it is right). ``r0sha`` (clone
    mirror): real inode -> content before the apply; a mirror file is the
    original real file when its mirror inode maps to it and its content is
    unchanged."""
    problems: list[str] = []
    m2r = {M0[p].ino: R0[p].ino for p in M0 if M0[p].kind == "f"}

    def want_ino(mino: int, content: str) -> int:
        r = m2r.get(mino)
        if r is None or (r0sha is not None and r0sha.get(r) != content):
            return mino  # new content: the mirror's inode, linked into the folder
        return r

    leftovers = [n for n in os.listdir(real) if n.startswith(cow.APPLY_PREFIX)]
    if leftovers:
        problems.append(f"apply folder left: {leftovers}")
    after = cow.scan(real)
    if set(after) != set(expected):
        problems.append(
            f"tree differs: missing={sorted(set(expected) - set(after))[:6]} "
            f"extra={sorted(set(after) - set(expected))[:6]}"
        )
    m0_dir_real = {n.ino: R0[p].ino for p, n in M0.items() if n.kind in "dl"}
    # ext4 reuses a freed inode at once: a symlink made where one was deleted
    # may carry the old one's inode with another target, a folder without the
    # mark. ``diff`` counts them new: an original has the same value too.
    m0_value = {
        n.ino: n.target if n.kind == "l" else n.marked for n in M0.values() if n.kind in "dl"
    }
    for q, (kind, mino, val) in expected.items():
        a = after.get(q)
        if a is None:
            continue
        if a.kind != kind:
            problems.append(f"{q}: kind {a.kind} != {kind}")
            continue
        if kind == "f":
            if sha(cow._abs(real, q)) != val:
                problems.append(f"{q}: content differs")
            if a.ino != want_ino(mino, val):
                problems.append(f"{q}: inode {a.ino} != expected {want_ino(mino, val)}")
        elif kind == "l" and a.target != val:
            problems.append(f"{q}: symlink target {a.target!r} != {val!r}")
        original = kind in "dl" and mino in m0_dir_real and m0_value[mino] == val
        if original and a.ino != m0_dir_real[mino]:
            problems.append(f"{q}: original {kind} recreated instead of moved")
    orig_files = {n.ino for n in R0.values() if n.kind == "f"}
    kept_files = {
        want_ino(mino, val) for _q, (k, mino, val) in expected.items() if k == "f"
    } & orig_files
    destroyed = orig_files - kept_files
    in_trash = trash.file_inodes()
    in_real = {n.ino for n in after.values() if n.kind == "f"}
    lost = [i for i in orig_files if i not in in_real and i not in in_trash]
    if lost:
        problems.append(f"LOST {len(lost)} original files")
    if destroyed - set(in_trash):
        problems.append(f"{len(destroyed - set(in_trash))} destroyed originals not in the trash")
    names0: dict = {}
    for n in R0.values():
        if n.kind == "f":
            names0[n.ino] = names0.get(n.ino, 0) + 1
    names1: dict = {}
    for _q, (k, mino, val) in expected.items():
        if k == "f":
            i = want_ino(mino, val)
            names1[i] = names1.get(i, 0) + 1
    spurious = [
        in_trash[i]
        for i in in_trash
        if i not in destroyed and not (i in orig_files and names1.get(i, 0) < names0.get(i, 0))
    ]
    if spurious:
        problems.append(f"trash holds files the command did not destroy: {spurious[:5]}")
    want_top = sorted(os.path.basename(p) for p in plan.effects.trashed)
    got_top = sorted(os.path.basename(p) for p, _ in trash.items)
    if want_top != got_top:
        problems.append(f"trash items {got_top[:6]} != announced {want_top[:6]}")
    return problems


def all_inodes(real: Path) -> set:
    """Every file inode under ``real``, the apply folder included."""
    out = set()
    for d, _dn, fn in os.walk(real):
        for n in fn:
            p = os.path.join(d, n)
            if not os.path.islink(p):
                out.add(os.lstat(p).st_ino)
    return out


def same_as_before(real: Path, R0) -> list:
    """The problems of a folder that must be exactly as before (same paths,
    same objects, no apply folder)."""
    now = cow.scan(real)
    probs = []
    if set(now) != set(R0):
        probs.append(
            f"tree differs from before: missing={sorted(set(R0) - set(now))[:5]} "
            f"extra={sorted(set(now) - set(R0))[:5]}"
        )
    for p, n in R0.items():
        m = now.get(p)
        if m and (m.kind, m.ino, m.target) != (n.kind, n.ino, n.target):
            probs.append(f"{p} is another object")
    if [x for x in os.listdir(real) if x.startswith(cow.APPLY_PREFIX)]:
        probs.append("apply folder left")
    return probs
