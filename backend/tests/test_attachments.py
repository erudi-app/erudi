"""The copies of what is attached to a conversation (#890).

Real files, in a home of the test's own; bounds lowered where a test reaches one.
"""

import base64
import io
import os
import stat
import subprocess
import sys
import threading
import time
import unicodedata
import uuid
from pathlib import Path

import pytest
from PIL import Image

from src.domains.conversations import attachments, workdirs
from src.domains.conversations.attachments import AttachmentKeeper, stored_name, tidy
from src.utils.attachment_utils import resolve_attachments

pytestmark = pytest.mark.unit


@pytest.fixture
def workdir_id(tmp_path, monkeypatch):
    monkeypatch.setenv("ERUDI_HOME_DIR", str(tmp_path / "home"))
    return str(uuid.uuid4())


def _keeper(workdir_id, ephemeral=False):
    return AttachmentKeeper(workdir_id, ephemeral=ephemeral)


def _file(folder: Path, name: str, content="hello") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


def _png(color="red") -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(out, "PNG")
    return out.getvalue()


def _url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode()


def _kept(workdir_id):
    folder = attachments.attachments_folder(workdir_id)
    return sorted(os.listdir(folder)) if folder.is_dir() else []


def test_a_file_is_copied_and_the_original_can_go_or_change(workdir_id, tmp_path):
    original = _file(tmp_path / "docs", "report.txt", "first")
    (copy,) = _keeper(workdir_id).files([original])

    assert copy.parent == attachments.attachments_folder(workdir_id)
    # An edit in place, which a hard link would follow.
    with open(original, "r+") as handle:
        handle.write("OTHER")
    assert copy.read_text() == "first"
    original.unlink()
    assert copy.read_text() == "first"
    assert not stat.S_IMODE(copy.stat().st_mode) & 0o222
    # The work folder is marked, so it goes with its conversation.
    assert workdirs.read_marker(workdirs.workdir_path(workdir_id)) is not None


def test_the_same_file_sent_again_is_one_copy_and_a_changed_one_another(workdir_id, tmp_path):
    original = _file(tmp_path / "docs", "report.txt", "one")
    (first,) = _keeper(workdir_id).files([original])
    (again,) = _keeper(workdir_id).files([original])
    original.write_text("two")
    (changed,) = _keeper(workdir_id).files([original])

    assert first == again
    assert changed.name == "report-2.txt"
    assert (first.read_text(), changed.read_text()) == ("one", "two")


def test_two_names_one_disk_would_mix_up_stay_apart(workdir_id, tmp_path):
    upper = _file(tmp_path / "a", "Report.txt", "upper")
    lower = _file(tmp_path / "b", "report.txt", "lower")
    one, two = _keeper(workdir_id).files([upper, lower])
    assert (one.name, two.name) == ("Report.txt", "report-2.txt")
    assert (one.read_text(), two.read_text()) == ("upper", "lower")


def test_a_copy_sent_again_is_used_as_it_is(workdir_id, tmp_path):
    (copy,) = _keeper(workdir_id).files([_file(tmp_path / "docs", "a.txt")])
    assert _keeper(workdir_id).files([copy]) == [copy]
    assert _kept(workdir_id) == ["a.txt"]


@pytest.mark.parametrize(
    "name, stored",
    [
        ("Rapport annuel.pdf", "Rapport annuel.pdf"),
        ("l'avenant [v2].docx", "l'avenant (v2).docx"),
        ("a\u2028b\u2029c.txt", "a_b_c.txt"),
        ("COM¹.txt", "_COM¹.txt"),
        (unicodedata.normalize("NFD", "été.pdf"), unicodedata.normalize("NFC", "été.pdf")),
        ('a"b$(rm)`c`.txt', "a_b_(rm)_c_.txt"),
        ("a\nb\u202ec.txt", "a_bc.txt"),
        ("CON.txt", "_CON.txt"),
        ("nul", "_nul"),
        (".erudi-workdir.json", "erudi-workdir.json"),
        ("name. . ", "name"),
        ("...", "file"),
        ("-rf.txt", "_rf.txt"),
    ],
)
def test_a_stored_name_is_safe_on_every_disk_and_in_a_shell(name, stored):
    assert stored_name(name) == stored


@pytest.mark.parametrize("stem", ["x" * 300, "漢" * 300])
def test_a_long_name_is_cut_and_keeps_its_extension(stem):
    name = stored_name(f"{stem}.pdf")
    assert name.endswith(".pdf")
    assert len(name) <= 100 and len(name.encode()) <= 200


def test_past_a_bound_the_original_is_used_and_said(workdir_id, tmp_path, monkeypatch):
    monkeypatch.setattr(attachments, "MAX_FILE_BYTES", 10)
    monkeypatch.setattr(attachments, "MAX_CONVERSATION_BYTES", 12)
    big = _file(tmp_path / "docs", "big.txt", "x" * 11)
    small = _file(tmp_path / "docs", "small.txt", "x" * 8)
    last = _file(tmp_path / "docs", "last.txt", "y" * 8)
    keeper = _keeper(workdir_id)

    kept = keeper.files([big, small, last])

    assert kept[0] == big and kept[2] == last
    assert kept[1].parent == attachments.attachments_folder(workdir_id)
    assert keeper.not_kept == [("big.txt", "too_large"), ("last.txt", "conversation_full")]


def test_a_full_disk_leaves_the_question_its_file(workdir_id, tmp_path, monkeypatch):
    monkeypatch.setattr(attachments, "MIN_FREE_BYTES", 1 << 62)
    original = _file(tmp_path / "docs", "a.txt")
    keeper = _keeper(workdir_id)
    assert keeper.files([original]) == [original]
    assert keeper.not_kept == [("a.txt", "disk_full")]
    assert _kept(workdir_id) == []


def test_a_write_that_fails_leaves_nothing_behind(workdir_id, tmp_path, monkeypatch):
    def fails(_source, target):
        Path(target).write_text("half")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(attachments, "_copy_file", fails)
    original = _file(tmp_path / "docs", "a.txt")
    keeper = _keeper(workdir_id)
    assert keeper.files([original]) == [original]
    assert keeper.not_kept == [("a.txt", "disk_full")]
    assert _kept(workdir_id) == []


def test_a_file_that_is_not_there_is_left_to_the_reader(workdir_id, tmp_path):
    keeper = _keeper(workdir_id)
    gone = tmp_path / "gone.pdf"
    assert keeper.files([gone]) == [gone]
    assert keeper.not_kept == []


def test_an_image_is_written_from_what_the_model_reads(workdir_id):
    keeper = _keeper(workdir_id)
    red, blue = _png(), _png("blue")
    paths = keeper.images(
        [_url(red), _url(blue), _url(red)],
        ["/gone/pasted-images/paste-1-a.png", "/gone/chart.png", ""],
    )
    assert [Path(p).name for p in paths] == ["pasted-image.png", "chart.png", "image.png"]
    assert Path(paths[0]).read_bytes() == red
    assert Path(paths[1]).read_bytes() == blue


def test_what_is_no_image_keeps_its_path(workdir_id):
    keeper = _keeper(workdir_id)
    assert keeper.images(["data:image/png;base64,AAAA", "nonsense"], ["/x/a.png", ""]) == [
        "/x/a.png",
        "",
    ]
    assert _kept(workdir_id) == []


def test_tidy_removes_what_no_message_names_except_what_a_send_holds(workdir_id, tmp_path):
    docs = tmp_path / "docs"
    sent = _keeper(workdir_id)
    named, unnamed = sent.files([_file(docs, "a.txt"), _file(docs, "b.txt", "b")])
    sent.release()
    sending = _keeper(workdir_id)
    (held,) = sending.files([_file(docs, "c.txt", "c")])

    assert tidy(workdir_id, [str(named)]) == 1
    assert _kept(workdir_id) == ["a.txt", "c.txt"]
    sending.release()
    assert tidy(workdir_id, [str(named)]) == 1
    assert _kept(workdir_id) == ["a.txt"]
    assert not unnamed.exists() and not held.exists()


def test_tidy_of_a_conversation_without_files_makes_nothing(workdir_id):
    assert tidy(workdir_id, []) == 0
    assert not workdirs.workdir_path(workdir_id).exists()


def test_the_text_is_read_from_the_copies_of_a_folders_files(workdir_id, tmp_path):
    docs = tmp_path / "docs"
    _file(docs, "a.txt", "alpha")
    _file(docs / "sub", "a.txt", "beta")
    keeper = _keeper(workdir_id)
    resolved = resolve_attachments([str(docs)], keep=keeper.files)
    folder = attachments.attachments_folder(workdir_id)
    assert resolved.paths == [str(folder / "a.txt"), str(folder / "a-2.txt")]
    assert "[Attached file: a-2.txt]\nbeta" in resolved.block


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_a_locked_original_is_copied_and_its_copy_can_go(workdir_id, tmp_path):
    original = _file(tmp_path / "docs", "a.txt")
    original.chmod(0o400)
    keeper = _keeper(workdir_id)
    (copy,) = keeper.files([original])
    keeper.release()
    assert stat.S_IMODE(original.stat().st_mode) == 0o400
    assert tidy(workdir_id, []) == 1
    assert not copy.exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="a macOS file flag")
def test_a_file_macos_compressed_keeps_its_content(workdir_id, tmp_path):
    plain = _file(tmp_path / "docs", "plain.csv", "name,amount\n" + "alice,10\n" * 20_000)
    original = tmp_path / "docs" / "compressed.csv"
    subprocess.run(["ditto", "--hfsCompression", str(plain), str(original)], check=True)
    assert original.stat().st_flags & stat.UF_COMPRESSED
    (copy,) = _keeper(workdir_id).files([original])
    assert copy.parent == attachments.attachments_folder(workdir_id)
    assert copy.read_bytes() == plain.read_bytes()


@pytest.mark.skipif(sys.platform != "darwin", reason="a macOS file flag")
def test_the_lock_of_an_original_does_not_hold_its_copy(workdir_id, tmp_path):
    original = _file(tmp_path / "docs", "a.txt")
    os.chflags(original, stat.UF_IMMUTABLE)
    try:
        keeper = _keeper(workdir_id)
        (copy,) = keeper.files([original])
        assert not copy.stat().st_flags & stat.UF_IMMUTABLE
        assert original.stat().st_flags & stat.UF_IMMUTABLE
        keeper.release()
        assert tidy(workdir_id, []) == 1
    finally:
        os.chflags(original, 0)


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS clones a file")
@pytest.mark.parametrize(
    "wrong",
    [b"", b"X" * 300_000, b"a" * 299_999 + b"X"],
    ids=["empty", "other-bytes", "last-byte"],
)
def test_a_clone_that_is_not_the_original_is_replaced_by_its_bytes(
    workdir_id, tmp_path, monkeypatch, wrong
):
    original = _file(tmp_path / "docs", "a.txt", "a" * 300_000)
    monkeypatch.setattr(
        attachments.cow, "clonefile", lambda _source, target: Path(target).write_bytes(wrong)
    )
    (copy,) = _keeper(workdir_id).files([original])
    assert copy.read_bytes() == b"a" * 300_000


def test_a_slow_copy_holds_no_other_conversation(workdir_id, tmp_path, monkeypatch):
    copying, go = threading.Event(), threading.Event()
    real = attachments._copy_file

    def slow(source, target):
        if source.name == "slow.txt":
            copying.set()
            go.wait(10)
        real(source, target)

    monkeypatch.setattr(attachments, "_copy_file", slow)
    docs = tmp_path / "docs"
    keeper = _keeper(workdir_id)
    kept: list = []
    sending = threading.Thread(target=lambda: kept.extend(keeper.files([_file(docs, "slow.txt")])))
    sending.start()
    try:
        assert copying.wait(5)
        began = time.monotonic()
        other = _keeper(str(uuid.uuid4()))
        assert other.files([_file(docs, "b.txt")])[0].is_file()
        other.release()
        # Nor does a turn that starts take the draft being written.
        assert tidy(workdir_id, []) == 0
        assert time.monotonic() - began < 2
    finally:
        go.set()
        sending.join(10)
    assert kept[0].read_text() == "hello"


def test_a_release_takes_no_lock(workdir_id, tmp_path):
    keeper = _keeper(workdir_id)
    keeper.files([_file(tmp_path / "docs", "a.txt")])
    with attachments._lock:
        keeper.release()  # on the event loop: it must never wait
    assert tidy(workdir_id, []) == 1


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX modes")
def test_a_file_that_cannot_be_read_says_so(workdir_id, tmp_path, monkeypatch):
    monkeypatch.setattr(attachments.cow, "clonefile", None)
    original = _file(tmp_path / "docs", "a.txt")
    original.chmod(0)
    keeper = _keeper(workdir_id)
    assert keeper.files([original]) == [original]
    assert keeper.not_kept == [("a.txt", "no_access")]


def test_a_folder_that_cannot_be_written_says_so(workdir_id, tmp_path, monkeypatch):
    def fails(_source, _target):
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(attachments, "_copy_file", fails)
    keeper = _keeper(workdir_id)
    keeper.files([_file(tmp_path / "docs", "a.txt")])
    assert keeper.not_kept == [("a.txt", "not_saved")]


def test_an_image_is_on_the_disk_before_its_name(workdir_id, monkeypatch):
    synced: list = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(os.fstat(fd).st_mode), real(fd))[1])
    _keeper(workdir_id).images([_url(_png())], ["/gone/pasted-images/paste-1.png"])
    assert stat.S_ISREG(synced[0])
    if os.name != "nt":
        assert stat.S_ISDIR(synced[-1])
