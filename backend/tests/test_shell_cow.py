"""The shell's copy-on-write (``src.shell.cow``) on the 61-case corpus of the
1.6.0 trial (work/160/trial-bashkit/cow_corpus.py, COW_MOVES.md), with its
crash, rollback and conflict sweeps.

Each case runs a command (bashkit 0.25, or a Python mutation of the mirror
for what bashkit cannot do) on a mirror of a fresh folder, then applies its
measured effects to the folder:

* **apply**: the folder equals the mirror object for object, every original
  is the same object (inode) as expected, the Trash holds exactly what the
  command destroyed, and nothing is lost (``_shell_cow_oracle.verify``);
* **effects**: whether something goes to the Trash is pinned, and what the
  case asks under the default rules follows: the overwrite and delete keys for
  what is lost, the move key for what only moves;
* **crash sweep**: the process dies after every op, before the journal's
  commit and inside the first Trash call: at that instant no original is
  missing, and ``recover`` then reaches the end state of an uninterrupted
  apply (before the commit: the folder as before);
* **rollback sweep**: an error (a file in use) at every op before the Trash
  phase puts the folder back exactly as before, with an empty Trash;
* **conflicts**: the user changes the folder while the command runs:
  nothing is applied.

Both mirrors are played: hard links everywhere, and the APFS clone where the
system has ``clonefile`` (macOS). Every folder is under the test's
``tmp_path``; the Trash is a local folder (``LocalTrash``).
"""

from __future__ import annotations

import os
import shutil
import unicodedata
from pathlib import Path

import pytest

from src.agents.permissions import PERMISSION_TOOLS, RULE_ASK
from src.shell import cow
from src.shell.effects import FILES_MOVE, ShellEffects, keys_of
from tests import _shell_cow_oracle as oracle

NFC = unicodedata.normalize("NFC", "café.txt")
NFD = unicodedata.normalize("NFD", "café.txt")
NAIVE_NFD = unicodedata.normalize("NFD", "naïve.txt")


def _symlinks_supported() -> bool:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.symlink("x", os.path.join(tmp, "l"))
            return True
        except OSError:
            return False


pytestmark = pytest.mark.skipif(
    not _symlinks_supported(), reason="the corpus folder holds symlinks"
)

ASKED_BY_DEFAULT = {t.key for t in PERMISSION_TOOLS if t.default == RULE_ASK}


def loses_something(effects: cow.Effects) -> bool:
    """Whether something the folder held is lost from it (to the Trash), or
    was written in place."""
    return bool(effects.trashed or effects.inplace_writes)


MODES = ["hardlinks"] + (["clone"] if cow.clone_supported() else [])


def fixture(real: Path) -> None:
    real.mkdir(parents=True)

    def w(rel, text):
        (real / rel).write_text(text, encoding="utf-8")

    for n, t in [
        ("a.txt", "alpha\n"),
        ("b.txt", "bravo\n"),
        ("c.txt", "charlie\n"),
        ("same1.txt", "same content\n"),
        ("same2.txt", "same content\n"),
        ("notes with spaces.txt", "spaces\n"),
        (NFC, "nfc name\n"),
        (NAIVE_NFD, "nfd name\n"),
        ("Readme.md", "readme\n"),
        ("hl1.txt", "hard linked\n"),
    ]:
        w(n, t)
    for d in ("dirA/sub", "dirB/dirA", "empty dir", "deep/l1/l2/l3"):
        (real / d).mkdir(parents=True)
    w("dirA/a1.txt", "a1\n")
    w("dirA/a2.txt", "a2\n")
    w("dirA/sub/deep.txt", "deep\n")
    w("dirB/b1.txt", "b1\n")
    w("dirB/dirA/keep.txt", "keep\n")
    w("deep/l1/l2/l3/f.txt", "f\n")
    os.link(real / "hl1.txt", real / "dirA" / "hl2.txt")  # the user's own hard link
    os.symlink("a.txt", real / "link-to-a")
    os.symlink("dirA", real / "dirlink")
    (real / "big.bin").write_bytes(bytes(range(256)) * 2048)  # 512 KiB


# ------------------------------------------------------------ synthetic cases
# What bashkit 0.25 cannot do (ln makes a symlink, Monty has no os.link,
# `mv dirA DIRA` is refused), done on the mirror in Python.


def _s_hardlink_new(m: Path):
    os.link(m / "a.txt", m / "a-hard.txt")


def _s_new_two_names(m: Path):
    (m / "n1.txt").write_text("new with two names\n")
    os.link(m / "n1.txt", m / "dirB" / "n2.txt")


def _s_dir_case(m: Path):
    os.rename(m / "dirA", m / "DIRA")


def _s_file_to_dir(m: Path):
    os.unlink(m / "a.txt")
    (m / "a.txt").mkdir()
    (m / "a.txt" / "inner.txt").write_text("inner\n")


def _s_dir_swap(m: Path):
    os.rename(m / "dirA", m / "tmpdir")
    os.rename(m / "dirB", m / "dirA")
    os.rename(m / "tmpdir", m / "dirB")


def _s_inplace_write(m: Path):
    with open(m / "c.txt", "r+") as f:  # the shared inode under hard links
        f.write("CHARLIE")


def _s_hl_name_swap(m: Path):
    os.rename(m / "hl1.txt", m / "dirB" / "hl1.txt")
    os.unlink(m / "dirA" / "hl2.txt")
    os.link(m / "dirB" / "hl1.txt", m / "hl3.txt")


def _s_nfd_dir(m: Path):
    os.rename(m / "dirB", m / unicodedata.normalize("NFD", "dossé"))
    os.rename(m / unicodedata.normalize("NFD", "dossé"), m / unicodedata.normalize("NFC", "dossé"))


# (id, script or callable, loses something under hard links)
CASES = [
    ("rename", "mv a.txt z.txt", False),
    ("rename-case", "mv a.txt A.txt", False),
    ("rename-case-dir", "mv dirA DIRA", False),
    ("rename-nfc-nfd", f"mv {NFC} {NFD}", False),
    ("rename-nfd-file", f"mv {NAIVE_NFD} {unicodedata.normalize('NFC', 'naïve.txt')}", False),
    ("move-new-dir", "mkdir new && mv a.txt b.txt new/", False),
    ("move-existing-dir", "mv a.txt dirB/", False),
    ("chain-3", "mv a.txt t && mv t u && mv u v", False),
    ("chain-reuse", "mv b.txt c2.txt && mv a.txt b.txt", False),
    ("swap", "mv a.txt tmp && mv b.txt a.txt && mv tmp b.txt", False),
    ("cycle-3", "mv a.txt t && mv c.txt a.txt && mv b.txt c.txt && mv t b.txt", False),
    ("dir-rename-child-out", "mv dirA dirC && mv dirC/a1.txt .", False),
    ("dir-rename-sub-out", "mv dirA dirX && mv dirX/sub dirB/", False),
    ("dir-under-former-child", "mv dirA/sub . && mv dirA sub/", False),
    ("dir-depth-swap", "mv deep/l1/l2 . && mv l2/l3 deep/", False),
    ("dir-into-new-then-old-name", "mkdir arch && mv dirA dirB arch/ && mv arch dirA", False),
    ("dir-moved-new-same-name", "mv dirA dirA2 && mkdir dirA && echo x > dirA/a1.txt", False),
    (
        "nested-move-chain",
        "mkdir -p x/y/z && mv dirA x/y/z/ && mv x/y/z/dirA/sub x/ && mv x/y/z/dirA/a1.txt x/y/",
        False,
    ),
    ("mv-all-into-new", "mkdir all && mv * all/", False),
    (
        "t7-exact",
        "mkdir -p drafts/archive && mv * drafts/ && mv drafts/* archive/ && rm -rf drafts/",
        False,
    ),
    (
        "t7-semicolons",
        "mkdir -p drafts/archive && mv * drafts/ ; mv drafts/* archive/ ; rm -rf drafts/",
        True,
    ),
    ("mv-overwrite", "mv a.txt b.txt", True),
    ("mv-overwrite-in-dir", "mv a.txt dirA/a1.txt", True),
    ("mv-overwrite-same-content", "mv same1.txt same2.txt", True),
    ("mv-into-existing-dir-file", "mv dirB/dirA/keep.txt dirA/", False),
    ("sed-i", "sed -i s/alpha/ALPHA/ a.txt", True),
    ("truncate", ": > b.txt", True),
    ("append", "echo more >> c.txt", True),
    ("sed-then-rename", "sed -i s/alpha/ALPHA/ a.txt && mv a.txt a2.txt", True),
    ("rename-then-truncate", "mv big.bin dirB/big.bin && : > dirB/big.bin", True),
    ("cp-new", "cp a.txt a-copy.txt && cp -r dirA dirA-copy", False),
    ("cp-overwrite", "cp a.txt b.txt", True),
    ("rm-recreate", "rm a.txt && echo new > a.txt", True),
    ("mv-recreate", "mv a.txt a.bak && echo new > a.txt", False),
    ("rm-dir-with-hardlink-name", "rm -rf dirA", True),
    ("rm-one-hardlink-name", "rm hl1.txt", True),
    ("mv-one-hardlink-name", "mv hl1.txt dirB/", False),
    ("rm-both-hardlink-names", "rm hl1.txt dirA/hl2.txt", True),
    ("rescue-then-rm-parent", "mv dirA/sub/deep.txt . && rm -rf dirA", True),
    ("rm-same-content", "rm same1.txt", True),
    ("merge", "cat a.txt b.txt > ab.txt && rm a.txt b.txt", True),
    ("batch-rename", 'for f in *.txt; do mv "$f" "${f%.txt}.md"; done', False),
    ("rename-spaces", 'mv "notes with spaces.txt" "notes  final.txt"', False),
    (
        "python-renames",
        "python3 -c \"import os; os.rename('a.txt','py.txt'); os.makedirs('pd'); "
        "os.rename('dirA','pd/dirA')\"",
        False,
    ),
    ("python-write", "python3 -c \"open('b.txt','w').write('py')\"", True),
    ("symlinks-new", "ln -s a.txt s1 && ln -s dirA s2 && ln b.txt s3", False),
    ("symlink-move", "mv link-to-a link2 && mv dirlink dirB/dl", False),
    ("symlink-retarget", "rm link-to-a && ln -s b.txt link-to-a", True),
    ("move-through-dirlink", "mv a.txt dirlink/", False),
    ("rm-all", "rm -rf *", True),
    ("touch-chmod", "touch a.txt && chmod 600 b.txt", False),
    ("empty-dir-recreate", 'rm -rf "empty dir" && mkdir "empty dir"', True),
    (
        "mixed",
        "mkdir out && mv dirA out/ && sed -i s/b1/B1/ dirB/b1.txt && rm c.txt && "
        "mv a.txt out/dirA/ && cp b.txt out/",
        True,
    ),
    ("S-hardlink-created", _s_hardlink_new, False),
    ("S-new-file-two-names", _s_new_two_names, False),
    ("S-dir-case-rename", _s_dir_case, False),
    ("S-file-replaced-by-dir", _s_file_to_dir, True),
    ("S-dir-swap", _s_dir_swap, False),
    ("S-inplace-write", _s_inplace_write, False),
    ("S-hardlink-names-reshuffled", _s_hl_name_swap, False),
    ("S-dir-nfd-to-nfc", _s_nfd_dir, False),
]
CASE_IDS = [c[0] for c in CASES]


class _Crash(BaseException):
    """The process dies here: no rollback, no cleanup."""


async def _run_script(mirror: Path, script, allowed: Path) -> None:
    if callable(script):
        script(mirror)
        return
    from bashkit import Bash

    bash = Bash(
        cwd="/workspace",
        timeout_seconds=10,
        python=True,
        mounts=[{"host_path": str(mirror), "vfs_path": "/workspace", "writable": True}],
        allowed_mount_paths=[str(allowed)],
    )
    await bash.execute(script)


class Run:
    """One case played on a fresh folder: measured, then applied."""

    def __init__(self, root: Path, mode: str):
        self.root = root
        self.clone = mode == "clone"
        self.real = root / "real"
        self.trash = None

    async def measure(self, script, meddle=None):
        if self.real.exists():
            shutil.rmtree(self.real)
        for name in ("mirror", "trash"):
            if (self.root / name).exists():
                shutil.rmtree(self.root / name)
        fixture(self.real)
        self.trash = oracle.LocalTrash(self.root / "trash")
        self.mirror = self.root / "mirror"
        self.mirror.mkdir()
        self.R0, self.M0 = cow.build_mirror(self.real, self.mirror, clone=self.clone)
        await _run_script(self.mirror, script, self.root)
        if meddle is not None:
            meddle(self.real)  # the user, in the real folder, while the command runs
        self.M1 = cow.scan(self.mirror, skip_reserved=False)
        changed = cow.content_changed_in(self.mirror, self.real) if self.clone else None
        self.plan = cow.diff(self.R0, self.M0, self.M1, content_changed=changed)
        self.expected = oracle.observe(self.mirror, self.M1)
        self.r0sha = oracle.real_shas(self.real, self.R0) if self.clone else None
        return self.plan

    def apply(self, trash=None, **hooks):
        return cow.apply(
            self.real, self.mirror, self.plan, self.R0, self.M1, trash or self.trash, **hooks
        )

    def verify(self):
        return oracle.verify(
            self.real, self.trash, self.R0, self.M0, self.expected, self.plan, self.r0sha
        )


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
async def test_the_folder_ends_as_the_mirror_and_nothing_is_lost(case, mode, tmp_path):
    cid, script, loses = case
    run = Run(tmp_path, mode)
    plan = await run.measure(script)

    run.apply()

    assert run.verify() == []
    # In a clone the in-place write stays in the mirror and is a real
    # modification; under hard links it already reached the shared inode.
    expected = True if (mode == "clone" and cid == "S-inplace-write") else loses
    assert loses_something(plan.effects) is expected, plan.effects.summary()
    asked = set(keys_of(ShellEffects(measured=plan.effects))) & ASKED_BY_DEFAULT
    assert bool(asked - {FILES_MOVE}) is expected
    assert (FILES_MOVE in asked) is bool(plan.effects.moved)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
async def test_a_crash_at_any_point_loses_nothing_and_recover_finishes(case, mode, tmp_path):
    _cid, script, _asks = case
    run = Run(tmp_path, mode)
    plan = await run.measure(script)
    points = list(range(1, len(plan.ops) + 1)) + ["before-commit"]
    if any(o["op"] == "trash" for o in plan.ops):
        points.append("inside-trash")
    failures = []
    for k in points:
        plan = await run.measure(script)
        hooks, trash = {}, run.trash
        if k == "before-commit":
            hooks["before_commit"] = lambda: (_ for _ in ()).throw(_Crash())
        elif k == "inside-trash":

            def trash(path):  # dies inside the first Trash call
                raise _Crash()

        else:

            def on_op(acted, op, k=k):
                if acted == k:
                    raise _Crash()

            hooks["on_op"] = on_op
        try:
            run.apply(trash=trash, **hooks)
        except _Crash:
            pass
        else:
            continue
        originals = {n.ino for n in run.R0.values() if n.kind == "f"}
        lost = originals - (oracle.all_inodes(run.real) | set(run.trash.file_inodes()))
        cow.recover(run.real, run.trash)
        problems = oracle.same_as_before(run.real, run.R0) if k == "before-commit" else run.verify()
        if lost or problems:
            failures.append((k, len(lost), problems[:3]))
    assert failures == []


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
async def test_an_error_before_the_trash_phase_rolls_everything_back(case, mode, tmp_path):
    _cid, script, _asks = case
    run = Run(tmp_path, mode)
    plan = await run.measure(script)
    failures = []
    for k in range(1, len(plan.ops) + 1):
        if plan.ops[k - 1]["phase"] == 3:
            break
        await run.measure(script)

        def on_op(acted, op, k=k):
            if acted == k:
                raise PermissionError(13, "file in use (simulated)", op.get("dst"))

        with pytest.raises((PermissionError, cow.ApplyError)):
            run.apply(on_op=on_op)
        problems = oracle.same_as_before(run.real, run.R0)
        if os.listdir(run.trash.root):
            problems.append("trash not empty after rollback")
        if problems:
            failures.append((k, problems[:3]))
    assert failures == []


def _user_resaves_a(real):  # an editor's atomic save: a new inode at a.txt
    tmp = real / ".a.txt.tmp"
    tmp.write_text("user edit\n")
    os.replace(tmp, real / "a.txt")


def _user_creates_new(real):
    (real / "new").mkdir()
    (real / "new" / "mine.txt").write_text("mine\n")


def _user_adds_into_dirA(real):
    (real / "dirA" / "added-by-user.txt").write_text("mine\n")


CONFLICTS = [
    ("user-resaves-moved-file", "mv a.txt z.txt", _user_resaves_a),
    ("user-resaves-modified-file", "sed -i s/alpha/A/ a.txt", _user_resaves_a),
    ("user-creates-target-dir", "mkdir new && mv a.txt new/", _user_creates_new),
    ("user-adds-into-deleted-dir", "rm -rf dirA", _user_adds_into_dirA),
]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("conflict", CONFLICTS, ids=[c[0] for c in CONFLICTS])
async def test_a_folder_changed_during_the_command_gets_nothing_applied(conflict, mode, tmp_path):
    cid, script, meddle = conflict
    run = Run(tmp_path, mode)
    await run.measure(script, meddle=meddle)

    with pytest.raises(cow.Conflict):
        run.apply()

    now = cow.scan(run.real)
    for p, n in run.R0.items():
        if cid.startswith("user-resaves") and p == "a.txt":
            continue
        assert now.get(p) is not None and now[p].ino == n.ino, p
    assert os.listdir(run.trash.root) == []
    assert not [x for x in os.listdir(run.real) if x.startswith(cow.APPLY_PREFIX)]


@pytest.mark.parametrize("mode", MODES)
async def test_a_case_variant_the_user_made_meanwhile_is_never_written_over(mode, tmp_path):
    # Z.TXT is z.txt where the volume folds case (macOS, Windows): a
    # conflict, nothing applied. Elsewhere (Linux) it is another file: the
    # command applies beside it.
    run = Run(tmp_path, mode)
    await run.measure("mv a.txt z.txt", meddle=lambda real: (real / "Z.TXT").write_text("mine\n"))

    if (run.real / "z.txt").exists():
        with pytest.raises(cow.Conflict):
            run.apply()
        assert (run.real / "a.txt").read_text() == "alpha\n"
    else:
        run.apply()
        assert (run.real / "z.txt").read_text() == "alpha\n"
        assert not (run.real / "a.txt").exists()
    assert (run.real / "Z.TXT").read_text() == "mine\n"
    assert os.listdir(run.trash.root) == []


async def test_a_command_that_creates_a_reserved_name_at_the_root_is_refused(tmp_path):
    # Else it could forge an apply folder recover() would act on.
    run = Run(tmp_path, "hardlinks")
    with pytest.raises(cow.ReservedName):
        await run.measure("mkdir .erudi-apply-x && touch .erudi-apply-x/journal.json")


async def test_a_reserved_name_deeper_down_is_the_folders_own(tmp_path):
    run = Run(tmp_path, "hardlinks")
    plan = await run.measure("mkdir -p sub/.erudi-apply-x")
    assert plan.effects.created == ["sub"]


async def test_reserved_names_of_the_real_folder_are_never_mirrored(tmp_path):
    real = tmp_path / "real"
    fixture(real)
    (real / ".erudi-workdir.json").write_text("{}")
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    R0, M0 = cow.build_mirror(real, mirror, clone=False)
    assert ".erudi-workdir.json" not in R0
    assert not (mirror / ".erudi-workdir.json").exists()


async def test_a_folder_not_created_yet_mirrors_as_empty(tmp_path):
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    assert cow.build_mirror(tmp_path / "absent", mirror, clone=False) == ({}, {})
    assert cow.scan(tmp_path / "absent") == {}
    assert cow.recover(tmp_path / "absent", lambda p: None) == []


def test_effects_survive_a_round_trip_through_json():
    import json

    effects = cow.Effects(
        created=["n"], moved=[("a", "b")], overwritten=[("c", "d")], trashed=["c"]
    )
    again = cow.Effects.from_dict(json.loads(json.dumps(effects.to_dict())))
    assert again == effects


# ------------------------------------------------------------ review: Windows ids (B1)


class _ZeroIdEntry:
    """A ``DirEntry`` as Windows gives it: ``stat()`` carries no inode, no
    device and no link count (the Python docs: "always set to zero")."""

    def __init__(self, entry):
        self._entry = entry
        self.name = entry.name
        self.path = entry.path

    def stat(self, follow_symlinks=True):
        st = self._entry.stat(follow_symlinks=follow_symlinks)
        return os.stat_result(
            (st.st_mode, 0, 0, 0, st.st_uid, st.st_gid, st.st_size)
            + (int(st.st_atime), int(st.st_mtime), int(st.st_ctime))
        )

    def is_dir(self, **kw):
        return self._entry.is_dir(**kw)

    def is_symlink(self):
        return self._entry.is_symlink()


class _ZeroIdScandir:
    def __init__(self, path):
        self._it = _REAL_SCANDIR(path)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._it.close()

    def __iter__(self):
        return (_ZeroIdEntry(e) for e in self._it)


_REAL_SCANDIR = os.scandir


async def test_identity_never_comes_from_a_windows_direntry(tmp_path, monkeypatch):
    # Three new files are three files, never one file with three names; a
    # second command on a folder that holds files is no "other volume".
    monkeypatch.setattr(cow.os, "scandir", _ZeroIdScandir)
    real, mirror = tmp_path / "real", tmp_path / "mirror"
    real.mkdir()
    mirror.mkdir()
    R0, M0 = cow.build_mirror(real, mirror, clone=False)
    await _run_script(
        mirror, "echo alpha > a.txt && echo bravo > b.txt && echo charlie > c.txt", tmp_path
    )
    M1 = cow.scan(mirror, skip_reserved=False)
    assert all(n.ino != 0 for n in M1.values())
    plan = cow.diff(R0, M0, M1)
    assert plan.effects.created == ["a.txt", "b.txt", "c.txt"] and plan.effects.linked == []
    cow.apply(real, mirror, plan, R0, M1, lambda p: None)
    assert [(real / n).read_text() for n in ("a.txt", "b.txt", "c.txt")] == [
        "alpha\n",
        "bravo\n",
        "charlie\n",
    ]
    second = tmp_path / "second"
    second.mkdir()
    R0, M0 = cow.build_mirror(real, second, clone=False)
    assert set(R0) == {"a.txt", "b.txt", "c.txt"} and all(n.ino != 0 for n in R0.values())


# ------------------------------------------------------------ review: recover (B2)


def test_recover_never_deletes_a_folder_it_did_not_make(tmp_path):
    real = tmp_path / "w"
    real.mkdir()
    mine = real / ".erudi-apply-my-notes"
    mine.mkdir()
    (mine / "thesis.docx").write_text("months of work")
    odd = real / ".erudi-apply-0123456789ab"  # Erudi's shape, a stranger inside
    (odd / "s").mkdir(parents=True)
    (odd / "n").mkdir()
    (odd / "t").mkdir()
    (odd / "notes.txt").write_text("mine")

    report = cow.recover(real, lambda p: pytest.fail("nothing goes to the Trash"))

    assert (mine / "thesis.docx").read_text() == "months of work"
    assert (odd / "notes.txt").read_text() == "mine"
    assert all("left" in line for line in report)


def test_recover_discards_an_uncommitted_apply_folder_without_rmtree(tmp_path, monkeypatch):
    real = tmp_path / "w"
    real.mkdir()
    T = real / ".erudi-apply-0123456789ab"
    for sub in ("s", "n", "t", "t/0"):
        (T / sub).mkdir(parents=True)
    (T / "n" / "0").write_text("new content")
    (T / "journal.json.tmp").write_text("{")
    monkeypatch.setattr(cow.shutil, "rmtree", lambda *a, **k: pytest.fail("no rmtree"))

    report = cow.recover(real, lambda p: None)

    assert not T.exists()
    assert report == [".erudi-apply-0123456789ab: discarded (not committed)"]


@pytest.mark.parametrize(
    "ops",
    [
        [{"op": "mkdir", "dst": "../../escaped-dir", "phase": 2}],
        [{"op": "link", "src": "../../secret.txt", "dst": "stolen.txt", "ino": None, "phase": 2}],
        [{"op": "rename", "src": "/etc/hosts", "dst": "h", "ino": 1, "phase": 2}],
        [{"op": "mkdir", "dst": "a/./b", "phase": 2}],
        [{"op": "trash", "at": "x", "origin": "../y", "ino": 1, "destroyed": True, "phase": 3}],
    ],
)
def test_recover_refuses_a_journal_that_names_a_path_outside_the_folder(tmp_path, ops):
    import json

    real = tmp_path / "home" / "w"
    real.mkdir(parents=True)
    (tmp_path / "secret.txt").write_text("TOP SECRET")
    T = real / ".erudi-apply-0123456789ab"
    for sub in ("s", "n", "t"):
        (T / sub).mkdir(parents=True)
    (T / "journal.json").write_text(json.dumps({"version": 1, "token": "0123456789ab", "ops": ops}))

    report = cow.recover(real, lambda p: pytest.fail("no Trash"))

    assert (
        not (tmp_path / "escaped-dir").exists() and not (tmp_path / "home" / "escaped-dir").exists()
    )
    assert not (real / "stolen.txt").exists() and not (real / "h").exists()
    assert T.is_dir() and "left" in report[0]


def test_recover_never_follows_a_symlink_inside_the_folder(tmp_path):
    import json

    real = tmp_path / "w"
    real.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (real / "door").symlink_to(outside, target_is_directory=True)
    T = real / ".erudi-apply-0123456789ab"
    for sub in ("s", "n", "t"):
        (T / sub).mkdir(parents=True)
    ops = [{"op": "mkdir", "dst": "door/planted", "phase": 2}]
    (T / "journal.json").write_text(json.dumps({"version": 1, "token": "0123456789ab", "ops": ops}))

    cow.recover(real, lambda p: None)

    assert not (outside / "planted").exists()


# ------------------------------------------------------------ round 2


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "script, new",
    [
        ("mkdir box && mv dirA box/", {"box"}),
        ("mv a.txt b.txt", set()),
        ("rm -r dirB && mv dirA dirB", set()),
        ("mkdir n && echo x > n/f.txt && mv c.txt n/", {"n", "n/f.txt"}),
    ],
)
async def test_the_plan_names_only_new_content(mode, tmp_path, script, new):
    # B1 (round 2): an original moved into a new folder, renamed onto a path
    # or put in place of a folder is never new content.
    run = Run(tmp_path, mode)
    plan = await run.measure(script)
    assert set(plan.new_paths) == new


@pytest.mark.parametrize("mode", MODES)
async def test_a_failure_in_the_trash_phase_says_what_was_applied(mode, tmp_path):
    # S3 (round 2): the renames and creations are done when the Trash fails;
    # the error says so, with what waits in the apply folder for recover.
    run = Run(tmp_path, mode)
    plan = await run.measure("rm a.txt b.txt && echo n > new.txt && mv c.txt z.txt")
    trash_ops = [o for o in plan.ops if o["op"] == "trash"]
    assert len(trash_ops) == 2

    calls = []

    def failing(path):
        calls.append(path)
        if len(calls) == 2:
            raise OSError(5, "the Trash refused (simulated)")
        run.trash(path)

    with pytest.raises(cow.TrashIncomplete) as caught:
        run.apply(trash=failing)
    assert (run.real / "new.txt").read_text() == "n\n"
    assert (run.real / "z.txt").exists() and not (run.real / "c.txt").exists()
    assert caught.value.pending == [trash_ops[1]["origin"]]
    assert caught.value.folder == cow.APPLY_PREFIX + plan.token
    (line,) = cow.recover(run.real, run.trash)
    assert line.startswith(f"{caught.value.folder}: rolled forward")
    assert not (run.real / trash_ops[1]["origin"]).exists()
    assert len(run.trash.items) == 2


def test_the_conflict_check_of_many_deleted_folders_is_not_quadratic(tmp_path):
    # S7 (round 2): one pass over the sorted paths, not one per folder.
    import time as _time

    real = tmp_path / "real"
    R0 = {}
    for i in range(500):
        (real / f"d{i:03d}").mkdir(parents=True)
        R0[f"d{i:03d}"] = None
    R0 = cow.scan(real)
    for i in range(100_000):
        R0[f"zz/{i:06d}"] = R0["d000"]  # paths outside every deleted folder
    plan = cow.Plan(
        "0" * 12, cow.Effects(), [], [], {}, sorted(f"d{i:03d}" for i in range(500)), []
    )
    started = _time.perf_counter()
    cow._check_conflicts(real, plan, R0)
    assert _time.perf_counter() - started < 1.0


def _journal(real, ops):
    import json

    T = real / ".erudi-apply-0123456789ab"
    for sub in ("s", "n", "t"):
        (T / sub).mkdir(parents=True)
    (T / "journal.json").write_text(json.dumps({"version": 1, "token": "0123456789ab", "ops": ops}))
    return T


@pytest.mark.parametrize(
    "ops",
    [
        [{"op": "rename", "src": "a", "dst": "b", "phase": 2}],  # no ino
        [{"op": "rename", "src": "a", "dst": "b", "ino": "1", "phase": 2}],
        [{"op": "meta", "dst": "a", "ino": 1, "phase": 2}],  # no mode, no date
        [{"op": "mkdir", "dst": "d"}],  # no phase
        [{"op": "mkdir", "dst": "d", "phase": 7}],
        [
            {
                "op": "trash",
                "at": ".erudi-apply-0123456789ab/t/0/x",
                "origin": "x",
                "ino": 1,
                "phase": 3,
            }
        ],
        # Attributes taken from anywhere but what this apply set aside.
        [{"op": "carry", "src": "a", "dst": "b", "ino": 1, "to": 1, "state": None, "phase": 2}],
        [
            {
                "op": "carry",
                "src": ".erudi-apply-0123456789ab/n/0",
                "dst": "b",
                "ino": 1,
                "to": 1,
                "state": None,
                "phase": 2,
            }
        ],
    ],
)
def test_recover_refuses_a_journal_op_of_the_wrong_shape(tmp_path, ops):
    # N1 (round 2): every key and type an op is read with is checked first.
    real = tmp_path / "w"
    real.mkdir()
    (real / "a").write_text("a")
    _journal(real, ops)
    (line,) = cow.recover(real, lambda p: pytest.fail("no Trash"))
    assert "journal not valid" in line
    assert (real / "a").read_text() == "a" and not (real / "b").exists()


def test_a_meta_op_never_follows_a_final_symlink(tmp_path):
    # N2 (round 2): chmod and utime act on a regular file only.
    real = tmp_path / "w"
    real.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    before = os.stat(outside)
    (real / "a").symlink_to(outside)
    ino = os.lstat(real / "a").st_ino
    op = {
        "op": "meta", "dst": "a", "ino": ino, "mtime_ns": 1, "mode": 0o777,
        "old_mtime_ns": 1, "old_mode": 0o644, "phase": 2,
    }  # fmt: skip
    _journal(real, [op])
    cow.recover(real, lambda p: None)
    # The date tells on Windows too, where a file has no POSIX mode.
    after = os.stat(outside)
    assert (after.st_mode, after.st_mtime_ns) == (before.st_mode, before.st_mtime_ns)


def test_a_symlink_made_on_a_reused_inode_is_new_content():
    # ext4 hands a freed inode out again at once: `rm l && ln -s b l` may give
    # the new link the old one's inode. Another target makes it new (the old
    # link goes to the Trash), as the oracle expects on Linux.
    old = cow.Node("l", 77, 0, 0, 1, target="a.txt")
    new = cow.Node("l", 77, 0, 0, 1, target="b.txt")
    plan = cow.diff({"l": old}, {"l": old}, {"l": new})
    assert plan.effects.modified == ["l"]
    assert plan.new_paths == {"l"}


# ------------------------------------------------------------ inode reuse


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "script, deleted, created",
    [
        ('rmdir "empty dir" && mkdir other', ["empty dir"], ["other"]),
        ("rm -r deep && mkdir p q r s", ["deep"], ["p", "q", "r", "s"]),
        ("rm -r dirB && mkdir out", ["dirB"], ["out"]),
    ],
)
async def test_a_folder_made_after_a_deleted_one_is_never_that_one_moved(
    mode, tmp_path, script, deleted, created
):
    # ext4 gives a new folder the inode of the one just deleted, and nothing
    # holds a mirror folder's inode: told apart by inode alone, the user's
    # folder reads as renamed, its deletion never asks, and its files go to
    # the Trash one by one instead of with their folder.
    run = Run(tmp_path, mode)
    plan = await run.measure(script)
    assert (plan.effects.deleted, plan.effects.created, plan.effects.moved) == (
        deleted,
        created,
        [],
    )
    assert loses_something(plan.effects)
    run.apply()
    assert run.verify() == []
    assert [Path(p).name for p, _ino in run.trash.items] == deleted


@pytest.mark.parametrize("mode", MODES)
async def test_a_folder_moved_or_changed_inside_is_still_the_same_folder(mode, tmp_path):
    run = Run(tmp_path, mode)
    plan = await run.measure('mv deep "empty dir"/ && mv dirB d2 && echo x > d2/n && chmod 700 d2')
    assert sorted(plan.effects.moved) == [("deep", "empty dir/deep"), ("dirB", "d2")]
    assert plan.effects.deleted == [] and plan.effects.created == ["d2/n"]


def test_a_folder_on_a_reused_inode_without_the_mark_is_new_content():
    # The same, without a file system that reuses inodes.
    keep = cow.Node("d", 5, 0, 0, 1, marked=True)
    mine = cow.Node("d", 77, 0, 0, 1, marked=True)
    made = cow.Node("d", 77, 0, 0, 1)
    before = {"keep": keep, "mine": mine}
    plan = cow.diff(before, before, {"keep": keep, "new": made})
    assert (plan.effects.deleted, plan.effects.created, plan.effects.moved) == (
        ["mine"],
        ["new"],
        [],
    )
    assert plan.new_paths == {"new"}
    # Where no inode comes back (macOS, Windows), folders carry no mark.
    bare = {p: cow.replace(n, marked=False) for p, n in before.items()}
    plan = cow.diff(bare, bare, {"keep": bare["keep"], "new": made})
    assert plan.effects.moved == [("mine", "new")]


@pytest.mark.skipif(not hasattr(os, "setxattr"), reason="only Linux reuses the inodes of folders")
async def test_the_mirror_s_folders_are_marked_and_never_the_user_s(tmp_path):
    run = Run(tmp_path, "hardlinks")
    await run.measure("mkdir made && cp -r dirA copied && mv dirB moved")
    folders = {p for p, n in run.M0.items() if n.kind == "d"}
    assert folders and all(run.M0[p].marked for p in folders)
    assert run.M1["moved"].marked and run.M1["dirA"].marked
    assert not run.M1["made"].marked and not run.M1["copied"].marked
    run.apply()
    for folder, _dirs, _files in os.walk(run.real):
        assert os.listxattr(folder) == []


@pytest.mark.parametrize("failing", ["write", "read"])
def test_a_volume_that_keeps_no_marks_gets_the_strict_fallback(tmp_path, monkeypatch, failing):
    # Where a new folder may get a deleted one's inode, hard links alone do
    # not tell what a command did: no mark, no mirror.
    import errno

    def unsupported(*a, **k):
        raise OSError(errno.ENOTSUP, "no user attributes here (simulated)")

    (tmp_path / "mirrors").mkdir()
    monkeypatch.setattr(cow, "clonefile", None)
    monkeypatch.setattr(cow, "INODES_COME_BACK", True)
    monkeypatch.setattr(cow, "_mode_cache", {})
    kept = {}
    monkeypatch.setattr(
        os, "setxattr", lambda p, k, v, **o: kept.__setitem__(os.lstat(p).st_ino, v), raising=False
    )

    def read(path, key, **o):
        if os.lstat(path).st_ino not in kept:
            raise OSError(errno.ENODATA, "no such attribute")
        return kept[os.lstat(path).st_ino]

    monkeypatch.setattr(os, "getxattr", read, raising=False)
    assert cow.probe_mode(tmp_path / "mirrors", tmp_path) == cow.MODE_HARDLINKS

    cow._mode_cache.clear()
    monkeypatch.setattr(os, "setxattr" if failing == "write" else "getxattr", unsupported)
    assert cow.probe_mode(tmp_path / "mirrors", tmp_path) == cow.MODE_FALLBACK
    assert os.listdir(tmp_path / "mirrors") == []


def test_a_mirror_whose_folders_cannot_be_marked_is_refused(tmp_path, monkeypatch):
    # The probe passed, the attribute fails later (a full volume): refused.
    import errno

    def full(*a, **k):
        raise OSError(errno.ENOSPC, "no space (simulated)")

    (tmp_path / "real" / "d").mkdir(parents=True)
    (tmp_path / "mirror").mkdir()
    monkeypatch.setattr(cow, "INODES_COME_BACK", True)
    monkeypatch.setattr(os, "setxattr", full, raising=False)
    with pytest.raises(cow.MirrorUnsupported):
        cow.build_mirror(tmp_path / "real", tmp_path / "mirror", clone=False)
