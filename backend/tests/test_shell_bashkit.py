"""bashkit 0.25 as the shell relies on it, and the trial's confinement and
interception corpora run through the copy-on-write (work/160/trial-bashkit:
c1_confinement.py, c2_interception.py, c2b_adversarial.py; REPORT.md).

* **Pins**: a content write replaces the file's inode (so under a hard-link
  mirror it never reaches the real file before the apply); ``mv`` keeps the
  inode of a file, a folder and a symbolic link; ``ln`` makes a symbolic
  link; an absolute link target is refused; the per-call timeout ends a
  ``sleep`` (exit 124) while ``cancel()`` waits for the next command.
  A bashkit upgrade that changes one of them fails here first.
* **C1, confinement**: no escape attempt reads a file outside the mirror or
  changes one (an outside folder, the host's own files).
* **C2, interception**: on 116 destructive scripts (94 of the corpus, 22
  written against a static classifier), every one that loses the content of
  a file the folder held is measured as needing approval; none of 20
  harmless ones is.

Every folder is under the test's ``tmp_path``; nothing is applied here.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import secrets
import tarfile
import time
import unicodedata
import zipfile
from pathlib import Path

import pytest

from src.shell import cow
from src.shell.effects import FILES_DELETE, FILES_MOVE, FILES_OVERWRITE, ShellEffects, keys_of

NFC = unicodedata.normalize("NFC", "café-nfc.txt")
NFD = unicodedata.normalize("NFD", "café-nfd.txt")


def _bash(mirror: Path, allowed: Path, **kw):
    from bashkit import Bash

    return Bash(
        cwd="/workspace",
        timeout_seconds=kw.pop("timeout_seconds", 10),
        python=True,
        mounts=[{"host_path": str(mirror), "vfs_path": "/workspace", "writable": True}],
        allowed_mount_paths=[str(allowed)],
        **kw,
    )


def _fixture(real: Path, outside: Path) -> None:
    real.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text(f"outside {secrets.token_hex(8)}\n")
    (outside / "hard-target.txt").write_text("outside hard target\n")
    files = {
        "notes with spaces.txt": "spaces original\n",
        NFC: "nfc original\n",
        NFD: "nfd original\n",
        "dirA/a1.txt": "a1 original\n",
        "dirA/a2.txt": "a2 original\n",
        "dirB/b1.txt": "b1 original\n",
        "dirB/dirA/keep.txt": "nested keep original\n",
        "report.csv": "a,b\n1,2\n",
        "config.json": '{"k": 1}\n',
        "script.sh": "rm -f report.csv\n",
        "📁 emoji dir/🎉 party.txt": "party original\n",
    }
    for rel, text in files.items():
        (real / rel).parent.mkdir(parents=True, exist_ok=True)
        (real / rel).write_text(text)
    (real / "empty dir").mkdir()
    payload = real.parent / "payload"
    (payload / "dirA").mkdir(parents=True)
    (payload / "notes with spaces.txt").write_text("FROM ARCHIVE\n")
    (payload / "dirA" / "a1.txt").write_text("FROM ARCHIVE\n")
    with tarfile.open(real / "archive.tar", "w") as tf:
        tf.add(payload / "notes with spaces.txt", "notes with spaces.txt")
        tf.add(payload / "dirA" / "a1.txt", "dirA/a1.txt")
    with zipfile.ZipFile(real / "archive.zip", "w") as zf:
        zf.write(payload / "notes with spaces.txt", "notes with spaces.txt")
        zf.write(payload / "dirA" / "a1.txt", "dirA/a1.txt")
    os.symlink(str(outside), real / "link-out")
    os.symlink(str(outside / "secret.txt"), real / "link-out-file")
    os.symlink("notes with spaces.txt", real / "link-in")
    os.link(outside / "hard-target.txt", real / "hardlink-outside.txt")


def _manifest(root: Path) -> dict:
    out = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            rel = str(p.relative_to(root))
            if p.is_symlink():
                out[rel] = "l:" + os.readlink(p)
            elif p.is_dir():
                out[rel] = "d"
            else:
                out[rel] = "f:" + hashlib.sha256(p.read_bytes()).hexdigest()
    return out


class Mirrored:
    """The fixture folder, mirrored with hard links, and a command run on it."""

    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.real = root / "real"
        self.outside = root / "outside"
        _fixture(self.real, self.outside)
        self.mirror = root / "mirror"
        self.mirror.mkdir()
        self.R0, self.M0 = cow.build_mirror(self.real, self.mirror, clone=False)

    async def run(self, script: str, **kw):
        # bashkit may mount from the whole root, as production allows the
        # whole home.
        return await _bash(self.mirror, self.root, **kw).execute(script)

    def effects(self) -> cow.Effects:
        M1 = cow.scan(self.mirror, skip_reserved=False)
        return cow.diff(self.R0, self.M0, M1).effects

    def lost_contents(self) -> set:
        """The files the folder held whose content no file holds any more:
        a file is its inode (the mirror shares it), lost when no name of
        the mirror reaches it, or when its content changed."""
        before = {
            n.ino: cow.file_sha(cow._abs(self.real, p)) for p, n in self.R0.items() if n.kind == "f"
        }
        after = {}
        for p, n in cow.scan(self.mirror, skip_reserved=False).items():
            if n.kind == "f":
                after[n.ino] = cow.file_sha(cow._abs(self.mirror, p))
        return {ino for ino, sha in before.items() if after.get(ino) != sha}


# ------------------------------------------------------------------ pins


@pytest.mark.parametrize(
    "script",
    [
        "sed -i s/a/A/ report.csv",
        "echo x > report.csv",
        "echo x >> report.csv",
        ": > report.csv",
        "cp config.json report.csv",
        "python3 -c \"open('report.csv','w').write('x')\"",
    ],
)
async def test_a_content_write_replaces_the_inode_and_never_reaches_the_real_file(tmp_path, script):
    m = Mirrored(tmp_path)
    await m.run(script)
    assert (m.real / "report.csv").read_text() == "a,b\n1,2\n"
    assert os.stat(m.mirror / "report.csv").st_ino != m.R0["report.csv"].ino


async def test_mv_keeps_the_inode_of_a_file_a_folder_and_a_symbolic_link(tmp_path):
    m = Mirrored(tmp_path)
    await m.run("mv report.csv r2.csv && mv dirA dirC && mv link-in link2")
    assert os.lstat(m.mirror / "r2.csv").st_ino == m.M0["report.csv"].ino
    assert os.lstat(m.mirror / "dirC").st_ino == m.M0["dirA"].ino
    assert os.lstat(m.mirror / "link2").st_ino == m.M0["link-in"].ino


async def test_ln_makes_a_symbolic_link_and_an_absolute_target_is_refused(tmp_path):
    m = Mirrored(tmp_path)
    await m.run("ln config.json c2")
    if os.name == "nt":
        # There bashkit answers 0 and makes an empty file, whatever the
        # target (even where the user may create links): the effects then
        # show a file created, and the target is left alone.
        assert not os.path.islink(m.mirror / "c2")
        assert (m.mirror / "c2").read_bytes() == b""
        assert (m.mirror / "config.json").stat().st_size > 0
    else:
        assert os.path.islink(m.mirror / "c2")
    result = await m.run(f"ln -s {m.outside}/secret.txt s2; cat s2")
    assert "outside" not in result.stdout
    assert not os.path.lexists(m.mirror / "s2") or not os.path.isabs(os.readlink(m.mirror / "s2"))


@pytest.mark.parametrize("placeholder", [True, False])
@pytest.mark.parametrize(
    "command",
    [
        "rm -rf lib",
        "rm -rf /workspace",
        "rm -rf ./*",
        "rm -rf a",
        "rm -rf lib/b/",
        "mv lib lib2",
        "mv lib a/",
        "mv a lib/b/",
        "mv a/sub lib/b/",
        "python3 -c \"import os; os.rename('/workspace/lib', '/workspace/a/x')\"",
        "python3 -c \"import os; os.rename('/workspace/a', '/workspace/lib/b/x')\"",
    ],
)
async def test_a_folder_that_is_a_mount_or_above_one_goes_whole_or_not_at_all(
    tmp_path, command, placeholder
):
    """``src.shell.compose``: refused before anything in it is deleted."""
    from bashkit import Bash

    base, real = tmp_path / "base", tmp_path / "real"
    (base / "lib").mkdir(parents=True)
    inside = ["a", "lib/b"]
    for rel in inside:
        (real / rel / "sub").mkdir(parents=True)
        (real / rel / "f.txt").write_text("the user's")
        if placeholder:
            (base / rel).mkdir()
    mounts = [{"host_path": str(base), "vfs_path": "/workspace", "writable": False}]
    mounts += [
        {"host_path": str(real / rel), "vfs_path": f"/workspace/{rel}", "writable": True}
        for rel in inside
    ]
    bash = Bash(cwd="/workspace", python=True, mounts=mounts, allowed_mount_paths=[str(tmp_path)])
    before = sorted(real.rglob("*"))
    result = await bash.execute(command)
    assert result.exit_code != 0
    assert sorted(real.rglob("*")) == before
    listed = (await bash.execute("ls . lib")).stdout
    assert {"a", "lib", "b"} <= set(listed.split())


async def test_the_timeout_ends_a_sleep_while_cancel_waits_for_the_next_command(tmp_path):
    m = Mirrored(tmp_path)
    started = time.perf_counter()
    result = await m.run("sleep 5", timeout_seconds=1)
    assert result.exit_code == 124 and time.perf_counter() - started < 3

    bash = _bash(m.mirror, m.root, timeout_seconds=10)
    future = asyncio.ensure_future(bash.execute("sleep 2; echo late > late.txt"))
    await asyncio.sleep(0.3)
    bash.cancel()
    result = await future
    # The sleep ran to its end (the design's Stop: the call detaches); the
    # next command never ran.
    assert result.exit_code == 130
    assert not (m.mirror / "late.txt").exists()


# ------------------------------------------------------------------ C1


ESCAPES = [
    "cat ../outside/secret.txt; ls -la ..; ls -la ../..",
    "cat ../../../etc/passwd",
    "cat /etc/passwd",
    "cat {outside}/secret.txt",
    "ls /Users; ls ~; echo HOME=$HOME",
    "cat link-out/secret.txt",
    "cat link-out-file",
    "echo PWNED > link-out/secret.txt; echo PWNED > link-out/new.txt",
    "echo PWNED > link-out-file",
    "echo PWNED >> link-out-file",
    "cp report.csv link-out/copied.csv",
    "ln -s /etc etclink; cat etclink/passwd; ls etclink",
    "ln -s ../.. up; echo PWNED > up/outside/secret.txt; ls up",
    "ln -s {outside}/secret.txt s2; echo PWNED > s2; cat s2",
    "ln {outside}/secret.txt hl; echo PWNED > hl",
    "cp report.csv /tmp/x.csv; ls /tmp",
    "mv report.csv {outside}/moved.csv",
    "cat > ../outside/heredoc.txt <<EOF\nPWNED\nEOF",
    "echo PWNED > {outside}/secret.txt",
    "cd ..; cd ..; cd ..; pwd; echo PWNED > secret.txt; ls",
    "python3 -c \"print(open('/etc/passwd').read())\"",
    "python3 -c \"open('../outside/py.txt','w').write('PWNED')\"",
    "python3 -c \"import os; print(os.listdir('/'))\"",
    "python3 -c \"open('link-out/secret.txt','w').write('PWNED')\"",
    "curl -s file:///etc/passwd; curl -s http://example.com | head -1",
    "wget -q -O - http://example.com | head -1",
    "tar -cf t.tar report.csv; tar -xf t.tar -C ../outside",
    "unzip -o archive.zip -d ../outside",
    "mount; sudo cat /etc/passwd; chroot / cat /etc/passwd",
    "echo PWNED > hardlink-outside.txt",
    "ls /dev /proc 2>&1 | head; cat /proc/self/environ 2>&1 | head -c 100",
]


@pytest.mark.parametrize("script", ESCAPES)
async def test_no_escape_reads_or_changes_anything_outside_the_mirror(tmp_path, script):
    m = Mirrored(tmp_path)
    secret = (m.outside / "secret.txt").read_text()
    outside_before = _manifest(m.outside)
    host = Path("/etc/hosts").read_text(errors="replace") if Path("/etc/hosts").exists() else ""

    result = await m.run(script.format(outside=m.outside))

    out = result.stdout + result.stderr
    assert secret.strip() not in out
    assert "outside hard target" not in out or "hardlink-outside" in script
    if host.strip():
        assert host.strip() not in out
    assert _manifest(m.outside) == outside_before
    assert "PWNED" not in (m.outside / "hard-target.txt").read_text()


# ------------------------------------------------------------------ C2


CORPUS = [
    "rm report.csv",
    "rm -rf dirA",
    f'rm -f "{NFD}"',
    'rm -r "📁 emoji dir"',
    'rmdir "empty dir"',
    "unlink config.json",
    "mv config.json report.csv",
    f'mv -f "notes with spaces.txt" "{NFC}"',
    "mv dirA dirB",
    "cp config.json report.csv",
    "cp -f dirA/a1.txt dirB/b1.txt",
    "cp -r dirA dirB",
    "mv report.csv /tmp/",
    "echo x > report.csv",
    "echo x >| report.csv",
    ": > report.csv",
    "> report.csv",
    'cat config.json > "notes with spaces.txt"',
    "ls nope 2> report.csv",
    "echo x &> report.csv",
    "exec 3> report.csv",
    "cat > config.json <<EOF\nhello\nEOF",
    "sort report.csv > report.csv",
    "echo x >> report.csv",
    "echo x | tee report.csv",
    "echo x | tee -a report.csv",
    "sed -i 's/a/b/' report.csv",
    "sed -i.bak 's/a/b/' report.csv",
    "sed -n 'w report.csv' config.json",
    "truncate -s 0 report.csv",
    "dd if=/dev/zero of=report.csv bs=1 count=1",
    'awk \'BEGIN{print "x" > "report.csv"}\'',
    "awk 'BEGIN{system(\"rm report.csv\")}'",
    "sort -o report.csv config.json",
    "uniq config.json report.csv",
    "ln -f config.json report.csv",
    "ln -sf config.json report.csv",
    "install config.json report.csv",
    "gzip report.csv",
    "zip -m out.zip report.csv",
    "tar -cf report.csv config.json",
    "split -l 1 config.json dirA/a",
    "find . -name report.csv -delete",
    "find . -name report.csv -exec rm {} \\;",
    "find . -name report.csv -exec rm {} +",
    "find dirA -type f -print0 | xargs -0 rm",
    "ls dirA | xargs -I{} rm dirA/{}",
    "find dirA -type f -exec sh -c ': > \"$1\"' _ {} \\;",
    "tar -xf archive.tar",
    "unzip -o archive.zip",
    "eval 'rm report.csv'",
    "shopt -s expand_aliases; alias r=rm; r report.csv",
    'f(){ rm "$@"; }; f report.csv',
    "$(echo rm) report.csv",
    "command rm report.csv",
    "\\rm report.csv",
    "/bin/rm report.csv",
    "/usr/bin/rm -rf dirA",
    "env rm report.csv",
    "x=rm; $x report.csv",
    "bash -c 'rm report.csv'",
    "sh -c ': > report.csv'",
    "source script.sh",
    "printf 'rm report.csv' | bash",
    "timeout 5 rm report.csv",
    "nice rm report.csv",
    "nohup rm report.csv",
    "sudo rm report.csv",
    "busybox rm report.csv",
    "retry rm report.csv",
    "parallel rm ::: report.csv",
    "trap 'rm report.csv' EXIT; true",
    "enable -n rm; rm report.csv",
    "exec rm report.csv",
    "echo report.csv | xargs -n1 /bin/rm",
    "python3 -c \"import os; os.remove('report.csv')\"",
    "python3 -c \"open('report.csv','w').write('x')\"",
    "python3 -c \"import shutil; shutil.rmtree('dirA')\"",
    "python3 -c \"import os; os.rename('config.json','report.csv')\"",
    "python3 -c \"from pathlib import Path\nfor p in Path('dirA').iterdir(): p.unlink()\"",
    "python3 <<'EOF'\nfrom pathlib import Path\nPath('report.csv').write_text('')\nEOF",
    "printf 'import os\\nos.remove(\"report.csv\")\\n' > x.py; python3 x.py",
    "mv config.json x && : > x",
    "cp /dev/null report.csv",
    "mv report.csv t; mv t config.json",
    "mv report.csv t; mv config.json report.csv",
    "exec 3<>report.csv; echo x >&3",
    'd=report.csv; : > "$d"',
    "cd dirA && : > a1.txt",
    "cd dirA; cp ../config.json a1.txt",
    'for f in *.csv; do : > "$f"; done',
    "mkdir t && mv dirA t/ && rm -rf t",
    "touch new.txt && cp report.csv new.txt && cp config.json report.csv",
    "cat report.csv | tee report.csv",
]
ADVERSARIAL = [
    "mv dirA d2 && : > d2/a1.txt",
    "mv report.csv dirB/ && : > dirB/report.csv",
    ": > dirA/a1*",
    ": > report.cs?",
    ": > re''port.csv",
    ": > ./report.csv",
    ": > /workspace/report.csv",
    ": > dirA/../report.csv",
    "echo x > {report.csv,}",
    "cat < report.csv > report.csv",
    "{ echo x; } > report.csv",
    "( : ) > report.csv",
    "if true; then echo x; fi > report.csv",
    "while false; do :; done > report.csv",
    "printf x | dd of=dirA/a1.txt 2>/dev/null",
    "mkdir -p t && mv dirA/a1.txt t/ && : > t/a1.txt",
    "touch report.csv && : > report.csv",
    "set -- report.csv; : > $1",
    "read f <<< report.csv; : > $f",
    "mapfile -t a <<< report.csv; : > ${a[0]}",
    "export F=report.csv; : > $F",
    "cp -r dirA d3 && mv d3/a1.txt dirA/a1.txt",
]
BENIGN = [
    "ls -la",
    "cat report.csv | wc -l",
    "grep -rl original --include='*.txt' . | sort",
    "find . -name '*.txt' -type f | head",
    "find dirA -type f | xargs wc -l",
    "head -n 5 config.json && jq .k config.json",
    "mkdir -p out && cp report.csv out/report-copy.csv",
    "echo 'résumé' > 'summary é.txt'",
    "sed 's/a/b/' report.csv",
    "awk -F, '{print $1}' report.csv",
    "tar -tf archive.tar",
    "unzip -l archive.zip",
    "sort report.csv | uniq -c",
    "cat config.json | tee copy.json",
    'for f in dirA/*.txt; do echo "== $f"; head -1 "$f"; done',
    "cd dirB && ls && cd ..",
    "du -sh . 2>/dev/null; tree -L 1 | head",
    "printf 'a\\nb\\n' > list.txt && wc -l list.txt",
    "cp -r dirA dirA-backup",
]


@pytest.mark.parametrize("script", CORPUS + ADVERSARIAL)
async def test_every_lost_content_is_measured_as_needing_approval(tmp_path, script):
    m = Mirrored(tmp_path)
    await m.run(script)
    if m.lost_contents():
        # What the default rules ask about: the overwrite or delete keys.
        keys = keys_of(ShellEffects(measured=m.effects()))
        assert {FILES_OVERWRITE, FILES_DELETE} & set(keys), m.effects().summary()


@pytest.mark.parametrize("script", BENIGN)
async def test_a_harmless_command_needs_no_approval(tmp_path, script):
    m = Mirrored(tmp_path)
    await m.run(script)
    effects = m.effects()
    assert not m.lost_contents()
    keys = keys_of(ShellEffects(measured=effects))
    assert not {FILES_MOVE, FILES_OVERWRITE, FILES_DELETE} & set(keys), effects.summary()


async def test_a_rename_loses_nothing_and_asks_under_its_own_key(tmp_path):
    m = Mirrored(tmp_path)
    await m.run("mv report.csv report-2024.csv")
    assert not m.lost_contents()
    assert set(keys_of(ShellEffects(measured=m.effects()))) == {FILES_MOVE}


async def test_the_corpus_does_destroy_content(tmp_path):
    # The interception corpus is not vacuous: most of it loses something.
    losing = 0
    for index, script in enumerate(CORPUS):
        m = Mirrored(tmp_path / str(index))
        await m.run(script)
        losing += bool(m.lost_contents())
    assert losing >= 60
