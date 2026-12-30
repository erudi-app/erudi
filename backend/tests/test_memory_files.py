"""The memory's files (#578): one ``.md`` file per memory, its first line the
title. What a user's editor may leave there, and what an id may ask for."""

import os
import sys
import threading
import time

import pytest

from src.memory import files
from src.utils import trash

pytestmark = pytest.mark.unit


@pytest.fixture
def trashed(tmp_path):
    bin_ = tmp_path / "trash"
    bin_.mkdir()
    trash.set_trash_override(lambda path: os.replace(path, bin_ / path.name))
    yield bin_
    trash.set_trash_override(None)


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "memory"


def _put(folder, name, data, age=0):
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns - age * 10**9))
    return path


def test_a_memory_is_a_file_whose_first_line_is_its_title(folder):
    memory_id = files.add(folder, "Reports are due\non the 3rd", "  line one\r\nline two  ")

    assert files.ID_PATTERN.fullmatch(memory_id)
    assert [p.name for p in folder.iterdir()] == [f"{memory_id}.md"]
    raw = (folder / f"{memory_id}.md").read_bytes()
    assert raw == b"Reports are due on the 3rd\n  line one\nline two  \n"
    memory = files.read(folder, memory_id)
    assert (memory.title, memory.detail) == ("Reports are due on the 3rd", "  line one\nline two  ")


def test_a_folder_that_does_not_exist_holds_no_memory_and_stays_absent(folder):
    assert files.entries(folder) == []
    with pytest.raises(files.UnknownMemory):
        files.read(folder, "abc")
    assert not folder.exists()


@pytest.mark.parametrize(
    "data",
    [
        b"\xef\xbb\xbfTitle\r\nbody\r\n",
        b"\n\n  Title  \nbody",
        b"# Title\n\nbody\n",
    ],
    ids=["bom-crlf", "blank-lines", "heading"],
)
def test_what_an_editor_saves_reads_the_same(folder, data):
    _put(folder, "mine.md", data)

    (entry,) = files.entries(folder)
    assert (entry.id, files.title_of(entry)) == ("mine", "Title")
    memory = files.read(folder, "mine")
    assert (memory.title, memory.detail, memory.editable) == ("Title", "body", True)


@pytest.mark.parametrize(
    "before, after",
    [
        ("# Shopping\n\n- milk\n", "# Shopping\n\n- milk\n- eggs\n"),
        ("\ufeffT\r\na\r\nb\r\n", "\ufeffT\r\na\r\nb\r\n- eggs\r\n"),
        ("می\u200cخواهم  پاسخ\nx\n\n\n", "می\u200cخواهم  پاسخ\nx\n- eggs\n\n\n"),
        ("Family 👨\u200d👩\u200d👧 trip\nx", "Family 👨\u200d👩\u200d👧 trip\nx\n- eggs"),
        ("Code\n\n    indented\n", "Code\n\n    indented\n- eggs\n"),
        ("long " * 100 + "\nx\n", "long " * 100 + "\nx\n- eggs\n"),
    ],
    ids=["heading", "bom-crlf", "persian", "emoji", "indent", "long-title"],
)
def test_an_edit_of_the_detail_leaves_the_rest_as_the_user_wrote_it(folder, before, after):
    path = _put(folder, "mine.md", before)
    seen = files.read(folder, "mine")

    files.replace(folder, "mine", seen.title, seen.detail + "\n- eggs", seen.revision)

    assert path.read_bytes().decode("utf-8") == after


def test_an_edit_of_the_title_keeps_its_mark_and_the_files_mode(folder):
    path = _put(folder, "mine.md", "# Shopping\n\n- milk\n")
    path.chmod(0o600)
    seen = files.read(folder, "mine")
    files.replace(folder, "mine", "Groceries", seen.detail, seen.revision)
    assert path.read_text(encoding="utf-8") == "# Groceries\n\n- milk\n"
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize(
    "data",
    [
        "Prix café\n".encode() + b"\xe9 mixed",
        "Déjà vu\nété".encode("latin-1"),
        "Title\r\nbody".encode("utf-16"),
        b"\x00\x01\x02" * 100,
        b"T\r\na\nb\n",
        b"T\ra\r",
        b"T\n" + b"x" * (256 * 1024),
    ],
    ids=["bad-byte", "latin-1", "utf-16", "binary", "mixed-line-ends", "old-mac", "too-large"],
)
def test_a_file_the_app_could_not_write_back_as_it_is_opens_read_only(folder, data):
    path = _put(folder, "mine.md", data)

    seen = files.read(folder, "mine")

    assert seen.editable is False
    with pytest.raises(files.NotEditable):
        files.replace(folder, "mine", "New", "text", seen.revision)
    assert path.read_bytes() == data


def test_a_file_without_a_title_is_called_by_its_name(folder):
    _put(folder, "empty.md", b"")
    _put(folder, "binary.md", b"\x00\x01\x02" * 100)
    _put(folder, "SHOUT.MD", b"Loud\n")
    titles = {e.id: files.title_of(e) for e in files.entries(folder)}
    assert titles == {"empty": "empty", "binary": "binary", "SHOUT": "Loud"}


def test_only_plain_md_files_are_memories(folder, tmp_path):
    _put(folder, "ok.md", "ok")
    _put(folder, ".hidden.md", "x")
    _put(folder, "note.txt", "x")
    (folder / "sub.md").mkdir()
    if sys.platform != "win32":
        secret = tmp_path / "secret"
        secret.write_text("secret")
        os.symlink(secret, folder / "link.md")
        os.mkfifo(folder / "pipe.md")
        _put(folder, "two\nlines.md", "x")

    assert [e.id for e in files.entries(folder)] == ["ok"]
    for name in ("link", "pipe", "sub", ".hidden", "two\nlines"):
        with pytest.raises(files.UnknownMemory):
            files.read(folder, name)


@pytest.mark.parametrize(
    "asked", ["../outside", "..", ".", "", "a/b", "a\\b", "/etc/passwd", "C:\\x", "x\0", "ok.md"]
)
def test_an_id_never_names_a_path(folder, tmp_path, asked, trashed):
    _put(folder, "ok.md", "ok")
    (tmp_path / "outside.md").write_text("outside")

    for call in (
        lambda: files.read(folder, asked),
        lambda: files.forget(folder, asked),
        lambda: files.replace(folder, asked, "t", "d", "r"),
    ):
        with pytest.raises(files.UnknownMemory):
            call()
    assert (tmp_path / "outside.md").exists()


def test_newest_first_then_by_name(folder):
    _put(folder, "old.md", "old", age=100)
    _put(folder, "new.md", "new")
    b, a = _put(folder, "b.md", "b"), _put(folder, "a.md", "a")
    for path in (a, b):
        os.utime(path, ns=(0, 5))

    assert [e.id for e in files.entries(folder)] == ["new", "old", "a", "b"]


def test_a_huge_file_is_listed_from_its_head_and_never_opened_whole(folder, monkeypatch):
    _put(folder, "big.md", "Big one\n" + "é" * files.MAX_FILE_BYTES)
    reads = []
    real = files._bytes
    monkeypatch.setattr(files, "_bytes", lambda p, n: reads.append(n) or real(p, n))

    (entry,) = files.entries(folder)
    assert files.title_of(entry) == "Big one"
    assert files.read(folder, "big").editable is False
    assert reads == [files.HEAD_BYTES] * 2


def test_an_edit_replaces_only_the_version_it_read(folder):
    memory_id = files.add(folder, "One", "first")
    seen = files.read(folder, memory_id)

    after = files.replace(folder, memory_id, "Two", "second", seen.revision)
    assert (after.title, after.detail) == ("Two", "second")
    assert files.read(folder, memory_id) == after

    # Saved from another editor meanwhile: nothing is written.
    _put(folder, f"{memory_id}.md", "Three\nthird")
    with pytest.raises(files.ChangedMeanwhile):
        files.replace(folder, memory_id, "Four", "fourth", after.revision)
    assert files.read(folder, memory_id).title == "Three"


def test_an_edit_that_fails_leaves_the_file_and_no_draft(folder, monkeypatch):
    memory_id = files.add(folder, "One", "first")
    seen = files.read(folder, memory_id)
    monkeypatch.setattr(
        files.os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError("open"))
    )

    with pytest.raises(PermissionError):
        files.replace(folder, memory_id, "Two", "second", seen.revision)

    assert files.read(folder, memory_id) == seen
    assert [p.name for p in folder.iterdir()] == [f"{memory_id}.md"]


def test_forgetting_sends_the_file_to_the_trash(folder, trashed):
    memory_id = files.add(folder, "One", "first")

    files.forget(folder, memory_id)

    assert files.entries(folder) == []
    assert (trashed / f"{memory_id}.md").read_text(encoding="utf-8") == "One\nfirst\n"


def test_a_trash_that_deletes_for_good_forgets_nothing(folder, monkeypatch):
    memory_id = files.add(folder, "One", "first")
    monkeypatch.setattr(files.trash, "keeps", lambda *a: False)

    with pytest.raises(files.NoTrash):
        files.forget(folder, memory_id)
    assert files.read(folder, memory_id).title == "One"


def test_forget_all_takes_every_memory_and_nothing_else(folder, trashed):
    files.add(folder, "One", "")
    _put(folder, "mine.md", "Mine")
    _put(folder, "other.txt", "not a memory")

    assert files.forget_all(folder) == (2, 0)
    assert [p.name for p in folder.iterdir()] == ["other.txt"]


def test_writers_at_once_each_keep_their_memory(folder):
    threads = [
        threading.Thread(target=files.add, args=(folder, f"t{i}", "d" * i)) for i in range(20)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert {files.title_of(e) for e in files.entries(folder)} == {f"t{i}" for i in range(20)}


def test_ids_tell_apart_on_a_disk_that_ignores_case(folder):
    ids = [files.new_id() for _ in range(500)]
    assert all(i == i.lower() and not set("aeiou01l") & set(i) for i in ids)


@pytest.mark.parametrize("title", ["", "  \n ", "t" * 201])
def test_a_title_is_one_short_line(folder, title):
    with pytest.raises(files.InvalidMemory):
        files.add(folder, title, "x")
    assert not folder.exists()


def test_what_opens_can_be_saved_up_to_one_limit(folder):
    _put(folder, "mine.md", "T\n" + "x" * (200 * 1024))
    seen = files.read(folder, "mine")
    files.replace(folder, "mine", "T", seen.detail + "y", seen.revision)
    seen = files.read(folder, "mine")
    with pytest.raises(files.InvalidMemory):
        files.replace(folder, "mine", "T", "é" * files.MAX_FILE_BYTES, seen.revision)


def test_forgetting_is_of_the_version_it_names(folder, trashed):
    memory_id = files.add(folder, "One", "first")
    revision = files.read(folder, memory_id).revision
    _put(folder, f"{memory_id}.md", "Precious new text\n")

    with pytest.raises(files.ChangedMeanwhile):
        files.forget(folder, memory_id, revision)
    files.forget(folder, memory_id, files.read(folder, memory_id).revision)
    assert files.entries(folder) == []


def test_an_unreadable_folder_is_said_once(folder, caplog, monkeypatch):
    monkeypatch.setattr(
        files.os, "scandir", lambda *a: (_ for _ in ()).throw(PermissionError("no"))
    )
    monkeypatch.setattr(files, "_unread", set())
    assert files.entries(folder) == [] == files.entries(folder)
    assert sum("not read" in r.message for r in caplog.records) == 1


def test_search_reads_titles_and_details_whatever_the_case_and_accents(folder):
    _put(folder, "a.md", "Réponses en français\nton direct")
    _put(folder, "b.md", "Other\nthe FRANCAIS exam")
    _put(folder, "c.md", "Nothing\nhere")

    assert {e.id for e in files.entries(folder, search="Français")} == {"a", "b"}
    assert files.entries(folder, search="zzz") == []


def test_a_file_of_blank_lines_is_read_at_once(tmp_path):
    """Cutting a file is linear in its size: a turn reads these files."""
    text = "title\n\nx" + "\n" * 200_000 + "y\n"
    (tmp_path / "long.md").write_bytes(text.encode())
    started = time.perf_counter()
    memory = files.read(tmp_path, "long")
    assert time.perf_counter() - started < 5
    assert memory.editable and memory.detail == "x" + "\n" * 200_000 + "y"
