"""The skills' files (#542): what a folder of the user's gives, what an import
takes and refuses, and what becomes of the version it replaces."""

import io
import os
import shutil
import stat
import struct
import zipfile

import pytest

from src.skills import library, package
from src.skills.manifest import read_manifest
from src.skills.package import InvalidPackage
from src.utils import trash

pytestmark = pytest.mark.unit

SKILL = "---\nname: monthly-report\ndescription: Write the monthly report.\n---\n# How\nDo it.\n"


@pytest.fixture(autouse=True)
def trashed(tmp_path):
    bin_ = tmp_path / "trash"
    bin_.mkdir()
    trash.set_trash_override(lambda path: os.replace(path, bin_ / path.name))
    yield bin_
    trash.set_trash_override(None)


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "skills"


def _put(root, name, text=SKILL, file="SKILL.md"):
    place = root / name
    place.mkdir(parents=True)
    (place / file).write_bytes(text if isinstance(text, bytes) else text.encode())
    return place


def _found(folder, **states):
    return {s.name: s for s in library.skills(states, folder=folder)}


# ------------------------------------------------------------ SKILL.md


@pytest.mark.parametrize(
    "text, description",
    [
        (SKILL, "Write the monthly report."),
        ("\ufeff" + SKILL.replace("\n", "\r\n"), "Write the monthly report."),
        # Not YAML, and what people write most.
        (
            "---\nname: a\ndescription: Use when: a report is due\n---\nx",
            "Use when: a report is due",
        ),
        ('---\ndescription: "Quoted: text"\n---\nx', "Quoted: text"),
        ("---\ndescription: >\n  On two\n  lines\nname: a\n---\nx", "On two lines"),
        ("---\nname: [a\ndescription: Still read\n---\nx", "Still read"),
        ("---\ndescription: 2026\n---\nx", "2026"),
        # Folded or literal, beside a line that is no YAML.
        ("---\ntags: x: y\ndescription: >\n  On two\n\n  lines\nname: a\n---\nx", "On two lines"),
        ("---\ntags: x: y\ndescription: |-\n  Kept\nname: a\n---\nx", "Kept"),
        ("---\ntags: x: y\ndescription: >\n---\nWhat it does.", "What it does."),
        # What does not show is left out.
        ("---\ndescription: Say\u200b \u202ehello\U000e0041\n---\nx", "Say hello"),
        # None: the first line that is no heading.
        ("# Title\n\nWhat it does.\nMore.", "What it does."),
        ("---\nname: a\n---\n# Title\n\nWhat it does.", "What it does."),
        ("---\nname: a\n---\n# Only a title", ""),
        ("", ""),
    ],
)
def test_a_description_is_read_however_it_is_written(text, description):
    assert read_manifest(text).description == description


def test_the_body_comes_without_the_frontmatter():
    assert read_manifest(SKILL).body == "# How\nDo it."
    assert read_manifest("No frontmatter").body == "No frontmatter"


@pytest.mark.skipif(os.name == "nt", reason="a link needs a privilege on Windows")
def test_a_linked_manifest_is_not_followed(folder, tmp_path):
    (tmp_path / "secret.md").write_text("Secret words.")
    (folder / "a").mkdir(parents=True)
    (folder / "a" / "SKILL.md").symlink_to(tmp_path / "secret.md")
    found = _found(folder)["a"]
    assert (found.problem, found.description) == ("unreadable", "")


def test_a_hostile_frontmatter_ends():
    bomb = "a: &a [x,x,x,x,x,x,x,x,x]\n" + "\n".join(
        f"{chr(98 + i)}: &{chr(98 + i)} [{','.join(['*' + chr(97 + i)] * 9)}]" for i in range(12)
    )
    assert read_manifest(f"---\n{bomb}\ndescription: ok\n---\nx").description == "ok"
    assert read_manifest("---\nx: " + "[" * 6000 + "\ndescription: ok\n---\nx").description == "ok"


# ------------------------------------------------------------ the folder


def test_what_the_folder_holds(folder):
    _put(folder, "monthly-report")
    _put(folder, "été", SKILL)
    _put(folder, "lower", SKILL, file="skill.md")
    (folder / "empty").mkdir()
    _put(folder, "mute", "---\nname: mute\n---\n")
    _put(folder, "two words")
    _put(folder, "compact")
    _put(folder, "huge", b"x" * (library.MAX_SKILL_BYTES + 1))
    _put(folder, ".hidden")
    (folder / "note.txt").write_text("not a skill")
    if os.name != "nt":
        (folder / "linked").symlink_to(folder / "monthly-report")

    found = _found(folder)

    assert found["monthly-report"].usable and found["été"].usable and found["lower"].usable
    assert found["lower"].file == found["lower"].file.lower() or os.name == "nt"
    problems = {name: s.problem for name, s in found.items() if s.problem}
    expected = {
        "empty": "no_skill_md",
        "mute": "no_description",
        "two words": "name",
        "compact": "reserved_name",
        "huge": "too_large",
    }
    if os.name != "nt":
        expected["linked"] = "link"
    assert problems == expected
    assert ".hidden" not in found and "note.txt" not in found


def test_the_built_in_skill_comes_first_and_gives_way_to_the_users(folder):
    _put(folder, "a-first")
    first, second = library.skills({}, folder=folder)[:2]
    assert (first.name, first.origin) == ("skill-creator", library.BUILT_IN)
    assert second.name == "a-first" and second.origin == library.ADDED

    _put(folder, "skill-creator", SKILL)
    found = _found(folder)
    assert found["skill-creator"].origin == library.ADDED
    assert found["skill-creator"].folder == folder / "skill-creator"


def test_what_is_switched_off_is_not_usable(folder):
    _put(folder, "monthly-report")
    state = library.State(enabled=False, origin=library.IMPORTED)
    skill = _found(folder, **{"monthly-report": state})["monthly-report"]
    assert (skill.enabled, skill.usable, skill.origin) == (False, False, library.IMPORTED)


def test_no_folder_yet_is_the_built_in_alone(folder):
    assert [s.name for s in library.skills({}, folder=folder)] == ["skill-creator"]


def test_past_the_cap_a_skill_can_still_be_replaced_and_removed(folder, trashed, monkeypatch):
    monkeypatch.setattr(library, "MAX_SKILLS", 2)
    for name in ("a", "b", "monthly-report"):
        _put(folder, name)
    assert list(_found(folder)) == ["skill-creator", "a", "b"]
    with pytest.raises(library.AlreadyInstalled):
        library.install(_package(), folder=folder)
    library.install(_package(SKILL + "New."), folder=folder, over=library.ADDED)
    assert "New." in (folder / "monthly-report" / "SKILL.md").read_text()
    assert library.lookup("monthly-report", {}, folder=folder).usable
    shutil.rmtree(trashed / "monthly-report")
    library.remove("monthly-report", folder=folder)
    with pytest.raises(InvalidPackage) as refused:
        library.install(_package(), folder=folder)
    assert refused.value.reason == "too_many_skills"
    assert sorted(os.listdir(folder)) == ["a", "b"]


def test_files_and_scripts_are_counted(folder):
    place = _put(folder, "monthly-report")
    (place / "scripts").mkdir()
    (place / "scripts" / "run.sh").write_text("echo")
    (place / "notes.md").write_text("x")
    (place / ".DS_Store").write_text("x")
    assert library.count_files(place) == (3, 1)


# ------------------------------------------------------------ an import


def _zip(tmp_path, entries, name="pack.zip", **kw):
    target = tmp_path / name
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for entry, data in entries:
            z.writestr(entry, data, **kw)
    return target


def _refusal(path):
    with pytest.raises(InvalidPackage) as refused:
        package.read_path(path)
    return refused.value.reason


def test_a_zip_with_a_nested_root_and_macos_leftovers(tmp_path):
    source = _zip(
        tmp_path,
        [
            ("pack/README.md", "about"),
            ("pack/report/SKILL.md", SKILL),
            ("pack/report/scripts/run.sh", "echo"),
            ("pack/report/.DS_Store", "x"),
            ("__MACOSX/pack/report/._SKILL.md", "x"),
            ("pack/report/._run.sh", "x"),
        ],
    )
    read = package.read_path(source)
    assert (read.name, read.description) == ("monthly-report", "Write the monthly report.")
    assert sorted(read.files) == ["SKILL.md", "scripts/run.sh"]


def test_a_folder_gives_the_same(tmp_path):
    place = _put(tmp_path / "from", "Any Name", "# T\n\nWhat it does.")
    (place / "sub").mkdir()
    (place / "sub" / "a.txt").write_bytes(b"a")
    (place / ".git").mkdir()
    (place / ".git" / "config").write_bytes(b"x")
    read = package.read_path(place)
    # No name in it: the folder's, made one a command can carry.
    assert (read.name, sorted(read.files)) == ("any-name", ["SKILL.md", "sub/a.txt"])


@pytest.mark.parametrize(
    "entry, reason",
    [
        ("../evil.txt", "path"),
        ("a/../../evil.txt", "path"),
        ("/etc/evil", "path"),
        ("C:/evil", "path"),
        ("..\\evil", "path"),
        ("a:stream", "path"),
        ("con.txt", "path"),
        ("end.", "path"),
        ("line\nbreak", "path"),
        ("/".join("abcdefghijk"), "path"),
        ("skill.MD", "duplicate"),
        ("SKILL.md/x", "duplicate"),
    ],
)
def test_a_path_that_leaves_the_folder_or_no_disk_holds_is_refused(tmp_path, entry, reason):
    assert _refusal(_zip(tmp_path, [("SKILL.md", SKILL), (entry, "x")])) == reason


def test_links_are_refused(tmp_path):
    link = zipfile.ZipInfo("to-home")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    assert _refusal(_zip(tmp_path, [("SKILL.md", SKILL), (link, "/etc/passwd")])) == "link"
    if os.name != "nt":
        place = _put(tmp_path, "with-link")
        (place / "out").symlink_to("/etc")
        assert _refusal(place) == "link"


def test_bombs_are_refused_before_they_open(tmp_path, monkeypatch):
    many = [("SKILL.md", SKILL)] + [(f"f{i}", "") for i in range(package.MAX_FILES)]
    assert _refusal(_zip(tmp_path, many, "many.zip")) == "too_many_files"

    ratio = [("SKILL.md", SKILL), ("zeros", b"\0" * 5_000_000)]
    assert _refusal(_zip(tmp_path, ratio, "ratio.zip")) == "compressed"

    monkeypatch.setattr(package, "MAX_BYTES", 2000)
    assert _refusal(_zip(tmp_path, [("SKILL.md", SKILL), ("a", os.urandom(3000))])) == "too_large"
    big = _put(tmp_path, "big")
    (big / "a").write_bytes(b"x" * 3000)
    assert _refusal(big) == "too_large"


def test_a_size_the_archive_lies_about_is_not_believed(tmp_path):
    source = _zip(tmp_path, [("SKILL.md", SKILL), ("a", b"\0" * 900_000)])
    data = bytearray(source.read_bytes())
    central = data.rfind(b"PK\x01\x02")
    data[central + 24 : central + 28] = struct.pack("<I", 10)
    source.write_bytes(data)
    assert _refusal(source) in ("damaged", "compressed")


def test_a_huge_directory_is_not_parsed(tmp_path, monkeypatch):
    source = _zip(tmp_path, [(f"{i:050}", "") for i in range(12_000)])
    monkeypatch.setattr(zipfile, "ZipFile", lambda *a, **k: pytest.fail("parsed"))
    assert _refusal(source) == "too_many_files"


def test_a_zip64_list_of_files_is_not_followed(tmp_path, monkeypatch):
    source = _zip(tmp_path, [("SKILL.md", SKILL)])
    data = source.read_bytes()
    end = data.rfind(b"PK\x05\x06")
    source.write_bytes(data[:end] + b"PK\x06\x07" + b"\0" * 16 + data[end:])
    monkeypatch.setattr(zipfile, "ZipFile", lambda *a, **k: pytest.fail("parsed"))
    assert _refusal(source) == "damaged"


@pytest.mark.parametrize(
    "written, name",
    [
        ("sk\u0456ll-creator", None),  # a Cyrillic letter among Latin ones
        ("rapport-\u03bfmega", None),
        ("\uff53kill-creator", "skill-creator"),  # another width of the same letter
        ("\u043e\u0442\u0447\u0451\u0442", "\u043e\u0442\u0447\u0451\u0442"),
        ("\u5468\u62a5-weekly", "\u5468\u62a5-weekly"),
        ("\u00e9t\u00e9-2026", "\u00e9t\u00e9-2026"),
    ],
)
def test_a_name_that_only_looks_like_another_is_refused(written, name):
    text = SKILL.replace("monthly-report", written)
    if name is not None:
        assert _package(text).name == name
        return
    with pytest.raises(InvalidPackage) as refused:
        _package(text)
    assert refused.value.reason == "name"


def test_what_is_no_skill_says_why(tmp_path):
    assert _refusal(_zip(tmp_path, [("a.md", "x")])) == "no_skill_md"
    pack = [("a/SKILL.md", SKILL), ("b/SKILL.md", SKILL)]
    assert _refusal(_zip(tmp_path, pack)) == "several"
    assert _refusal(_zip(tmp_path, [("SKILL.md", "---\nname: a\n---\n")])) == "no_description"
    assert _refusal(_zip(tmp_path, [("SKILL.md", SKILL.replace("monthly-report", "Compact"))])) == (
        "reserved_name"
    )
    assert _refusal(_zip(tmp_path, [("SKILL.md", SKILL.replace("monthly-report", "!!"))], "!.zip"))
    (tmp_path / "not.zip").write_bytes(b"hello")
    assert _refusal(tmp_path / "not.zip") == "damaged"
    assert _refusal(tmp_path / "absent.zip") == "unreadable"
    (tmp_path / "a.txt").write_text("x")
    assert _refusal(tmp_path / "a.txt") == "damaged"


def test_an_encrypted_zip_is_refused(tmp_path):
    source = _zip(tmp_path, [("SKILL.md", SKILL)])
    data = bytearray(source.read_bytes())
    for mark, at in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        data[data.find(mark) + at] |= 1
    source.write_bytes(data)
    assert _refusal(source) == "encrypted"


# ------------------------------------------------------------ installing


def _package(text=SKILL, **files):
    return package.checked({"SKILL.md": text.encode(), **files}, "x")


def test_an_installed_skill_is_whole_and_runs_nothing(folder):
    made = _package(**{"scripts/run.sh": b"#!/bin/sh\n"})
    assert library.install(made, folder=folder) == "monthly-report"
    script = folder / "monthly-report" / "scripts" / "run.sh"
    assert script.read_bytes() == b"#!/bin/sh\n"
    if os.name != "nt":
        assert not stat.S_IMODE(script.stat().st_mode) & 0o111
    assert os.listdir(folder) == ["monthly-report"]


def test_an_installed_name_is_replaced_only_when_asked(folder, trashed):
    library.install(_package(), folder=folder)
    newer = _package(SKILL.replace("Do it", "Do it better"))
    with pytest.raises(library.AlreadyInstalled):
        library.install(newer, folder=folder)
    assert "better" not in (folder / "monthly-report" / "SKILL.md").read_text()

    library.install(newer, folder=folder, over=library.ADDED)
    assert "better" in (folder / "monthly-report" / "SKILL.md").read_text()
    assert "Do it." in (trashed / "monthly-report" / "SKILL.md").read_text()


def test_the_built_in_skill_gives_way_only_when_asked(folder):
    mine = _package(SKILL.replace("monthly-report", "skill-creator"))
    for over in (None, library.ADDED):
        with pytest.raises(library.AlreadyInstalled) as refused:
            library.install(mine, folder=folder, over=over)
        assert refused.value.origin == library.BUILT_IN
    library.install(mine, folder=folder, over=library.BUILT_IN)
    # The user's own, there since, is not what was agreed to.
    with pytest.raises(library.AlreadyInstalled):
        library.install(mine, folder=folder, over=library.BUILT_IN)


@pytest.mark.parametrize("fails", ["the new one", "the Trash"])
def test_a_replacement_that_fails_leaves_the_installed_one(folder, trashed, monkeypatch, fails):
    library.install(_package(), folder=folder)
    real = os.rename

    def rename(old, new):
        if fails == "the new one" and ".erudi-draft-" in str(old):
            raise PermissionError("held")
        real(old, new)

    def no_trash(_path):
        raise PermissionError("held")

    monkeypatch.setattr(library.os, "rename", rename)
    if fails == "the Trash":
        trash.set_trash_override(no_trash)
    with pytest.raises(PermissionError):
        library.install(_package(SKILL + "New."), folder=folder, over=library.ADDED)
    assert os.listdir(folder) == ["monthly-report"]
    assert "New." not in (folder / "monthly-report" / "SKILL.md").read_text()
    assert not any(trashed.iterdir())


def test_a_file_that_has_the_name_is_said(folder):
    folder.mkdir()
    (folder / "monthly-report").write_text("mine")
    with pytest.raises(InvalidPackage) as refused:
        library.install(_package(), folder=folder)
    assert refused.value.reason == "file_there"
    assert (folder / "monthly-report").read_text() == "mine"


@pytest.mark.skipif(os.name == "nt", reason="a link needs a privilege on Windows")
def test_removing_a_link_never_looks_at_what_it_leads_to(folder, tmp_path, monkeypatch):
    (tmp_path / "big").mkdir()
    (tmp_path / "big" / "f").write_bytes(b"x" * 1000)
    folder.mkdir()
    (folder / "linked").symlink_to(tmp_path / "big")
    sizes = []
    monkeypatch.setattr(trash, "keeps", lambda _folder, size: sizes.append(size) or True)
    library.remove("linked", folder=folder)
    assert sizes == [0] and (tmp_path / "big" / "f").exists()


def test_a_name_that_differs_by_case_is_the_same_skill(folder):
    _put(folder, "Monthly-Report")
    with pytest.raises(library.AlreadyInstalled):
        library.install(_package(), folder=folder)
    assert library.install(_package(), folder=folder, over=library.ADDED) == "Monthly-Report"
    assert os.listdir(folder) == ["Monthly-Report"]


def test_a_trash_that_keeps_nothing_leaves_the_installed_one(folder, monkeypatch):
    library.install(_package(), folder=folder)
    monkeypatch.setattr(trash, "keeps", lambda *_: False)
    with pytest.raises(library.NoTrash):
        library.install(_package(SKILL + "new"), folder=folder, over=library.ADDED)
    with pytest.raises(library.NoTrash):
        library.remove("monthly-report", folder=folder)
    assert os.listdir(folder) == ["monthly-report"]


def test_what_a_crash_left_goes_at_the_next_install(folder):
    (folder / ".erudi-draft-0123").mkdir(parents=True)
    library.install(_package(), folder=folder)
    assert os.listdir(folder) == ["monthly-report"]


def test_removing_sends_to_the_trash_and_never_leaves_the_folder(folder, trashed):
    library.install(_package(), folder=folder)
    (folder.parent / "outside").mkdir()
    for name in ("../outside", "outside", ".", "", "skill-creator"):
        with pytest.raises(library.UnknownSkill):
            library.remove(name, folder=folder)
    library.remove("monthly-report", folder=folder)
    assert (trashed / "monthly-report" / "SKILL.md").exists()
    assert (folder.parent / "outside").exists()


def test_an_install_that_fails_leaves_nothing(folder, monkeypatch):
    monkeypatch.setattr(library.os, "rename", lambda *_: (_ for _ in ()).throw(OSError("no")))
    with pytest.raises(OSError):
        library.install(_package(), folder=folder)
    assert os.listdir(folder) == []


def test_the_zip_is_closed_before_it_returns(tmp_path):
    source = _zip(tmp_path, [("SKILL.md", SKILL)])
    package.read_path(source)
    os.replace(source, tmp_path / "moved.zip")  # refused on Windows while open
    assert io.BytesIO((tmp_path / "moved.zip").read_bytes())
