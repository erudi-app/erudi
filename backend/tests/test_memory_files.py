"""The memory's files (#578): one ``.md`` file per memory, its first line the
title. What a user's editor may leave there, and what an id may ask for."""

import os
import sys
import threading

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
    assert raw == b"Reports are due on the 3rd\n  line one\nline two\n"
    memory = files.read(folder, memory_id)
    assert (memory.title, memory.detail) == ("Reports are due on the 3rd", "  line one\nline two")


def test_a_folder_that_does_not_exist_holds_no_memory_and_stays_absent(folder):
    assert files.entries(folder) == []
    with pytest.raises(files.UnknownMemory):
        files.read(folder, "abc")
    assert not folder.exists()


@pytest.mark.parametrize(
    "data",
    [
        b"\xef\xbb\xbfTitle\r\nbody\r\n",
        b"Title\rbody\r",
        b"\n\n  Title  \nbody",
        b"# Title\n\nbody\n",
        "Title\r\nbody".encode("utf-16"),
    ],
    ids=["bom-crlf", "cr", "blank-lines", "heading", "utf-16"],
)
def test_what_an_editor_saves_reads_the_same(folder, data):
    _put(folder, "mine.md", data)

    (entry,) = files.entries(folder)
    assert (entry.id, files.title_of(entry)) == ("mine", "Title")
    memory = files.read(folder, "mine")
    assert (memory.title, memory.detail) == ("Title", "body")


def test_bytes_that_are_no_text_never_raise(folder):
    _put(folder, "latin.md", "Déjà vu\nété".encode("latin-1"))
    _put(folder, "empty.md", b"")
    _put(folder, "binary.md", b"\x00\x01\x02" * 100)

    titles = {e.id: files.title_of(e) for e in files.entries(folder)}
    assert titles["latin"] == "Déjà vu"  # an older Windows editor
    # No title in the file: the name stands for it.
    assert titles["empty"] == "empty"
    assert titles["binary"] == "binary"
    # An edit would lose what it holds.
    with pytest.raises(files.NotEditable):
        files.read(folder, "binary")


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
    with pytest.raises(files.NotEditable):
        files.read(folder, "big")
    assert reads == [files.HEAD_BYTES]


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

    assert files.forget(folder, memory_id) == "One"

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


@pytest.mark.parametrize("title, detail", [("", "x"), ("  \n ", "x"), ("t" * 201, "x")])
def test_a_title_is_one_short_line(folder, title, detail):
    with pytest.raises(files.InvalidMemory):
        files.add(folder, title, detail)
    assert not folder.exists()


def test_a_detail_has_a_limit(folder):
    with pytest.raises(files.InvalidMemory):
        files.add(folder, "t", "é" * files.MAX_DETAIL_BYTES)


def test_search_reads_titles_and_details_whatever_the_case_and_accents(folder):
    _put(folder, "a.md", "Réponses en français\nton direct")
    _put(folder, "b.md", "Other\nthe FRANCAIS exam")
    _put(folder, "c.md", "Nothing\nhere")

    assert {e.id for e in files.entries(folder, search="Français")} == {"a", "b"}
    assert files.entries(folder, search="zzz") == []
