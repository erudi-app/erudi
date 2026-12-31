"""``doc``, ``look`` and the conversation's attachments in the shell (#890).

The real bashkit and copy-on-write on a home of the test's own; the real
extractors but for the PDF, whose pages are given (no PDF is written here).
"""

import asyncio
import io
import os
import threading
import time
import uuid
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from src.domains.conversations import workdirs
from src.ingestion import bounds
from src.ingestion.extractors import pdf
from src.shell import documents, folders
from src.shell.cow import MODE_FALLBACK
from src.shell.documents import Documents
from src.shell.effects import FILES_READ
from src.shell.session import ChosenSpace, ShellSession
from tests import test_shell_turns as turns

home = turns.home  # fixture

pytestmark = pytest.mark.unit


class Shell:
    """A session on a conversation's work folder, or on ``chosen``."""

    def __init__(self, home, *, chosen=None, vision=False, one_image=False):
        self.workdir_id = str(uuid.uuid4())
        self.folder = workdirs.ensure_workdir(self.workdir_id, ephemeral=False)
        self.attachments = self.folder / "attachments"
        self.attachments.mkdir()
        self.session = ShellSession(
            chosen or self.folder,
            ensure_workdir=lambda: chosen or self.folder,
            allowed_root=home,
            chosen=ChosenSpace(folders.mount_point(chosen)) if chosen else None,
            documents=Documents(self.attachments, vision=vision, one_image=one_image),
            hidden=frozenset() if chosen else frozenset({"attachments"}),
        )

    async def run(self, command):
        measured = await self.session.measure(command)
        await self.session.release()
        return measured


@pytest.fixture
async def shell(home):
    made = []

    def make(**kwargs):
        made.append(Shell(home, **kwargs))
        return made[-1]

    yield make
    for one in made:
        one.session.close()


def _pdf(monkeypatch, path: Path, pages, delay=0.0):
    """``path`` read as a PDF of ``pages``."""

    class Pages:
        def __init__(self, _path):
            self.count = len(pages)

        def text(self, number):
            time.sleep(delay)
            return pages[number - 1]

    path.write_bytes(PDF_BYTES)
    monkeypatch.setattr(pdf, "PdfPages", Pages)


def _png(path: Path, size=(40, 20)):
    Image.new("RGB", size, "red").save(path, "PNG")


async def test_an_attachment_is_read_and_nothing_can_write_there(shell):
    s = shell()
    (s.attachments / "a.txt").write_text("alpha")

    assert "alpha" in (await s.run("cat /erudi/attachments/a.txt")).stdout
    for command in (
        "rm /erudi/attachments/a.txt",
        "echo x > /erudi/attachments/a.txt",
        "echo x > /erudi/attachments/b.txt",
        "mkdir attachments && echo x > attachments/a.txt",
    ):
        measured = await s.run(command)
        assert measured.exit_code or measured.error, command
    assert [p.name for p in s.attachments.iterdir()] == ["a.txt"]
    assert (s.attachments / "a.txt").read_text() == "alpha"
    assert "attachments" not in (await s.run("ls -a")).stdout


async def test_a_file_attached_while_the_answer_is_written_appears(shell):
    s = shell()
    assert (await s.run("ls /erudi/attachments")).stdout == ""
    (s.attachments / "late.txt").write_text("late")
    assert "late" in (await s.run("cat /erudi/attachments/late.txt")).stdout


async def test_doc_prints_the_lines_asked_for_and_says_how_to_go_on(shell):
    s = shell()
    (s.attachments / "my notes.txt").write_text("\n".join(f"line {i}" for i in range(1, 3001)))

    first = await s.run('doc "/erudi/attachments/my notes.txt"')
    assert first.stdout.startswith("line 1\nline 2\n")
    # One contiguous part: the cap of the output cuts nothing out of its middle.
    assert "characters omitted" not in first.output()
    note = first.stdout.splitlines()[-1]
    shown = len(first.stdout.splitlines()) - 1
    assert note == (
        f"[lines 1-{shown} of 3000. Go on with: "
        f'doc "/erudi/attachments/my notes.txt" {shown + 1}-]'
    )

    then = await s.run('doc "/erudi/attachments/my notes.txt" 2999-')
    assert then.stdout == "line 2999\nline 3000\n[lines 2999-3000 of 3000: the end]\n"
    one = await s.run("cd /erudi/attachments && doc 'my notes.txt' 7")
    assert one.stdout.startswith("line 7\n[line 7 of 3000.")
    assert one.effects.safe == FILES_READ or not one.effects.measured.any


async def test_in_a_pipe_doc_gives_the_whole_text(shell):
    s = shell()
    (s.attachments / "n.txt").write_text("\n".join(f"line {i}" for i in range(1, 3001)))
    assert (await s.run("doc /erudi/attachments/n.txt | grep -c line")).stdout.strip() == "3000"
    assert "line 3000" in (await s.run("doc /erudi/attachments/n.txt | tail -1")).stdout


async def test_doc_reads_only_the_pages_asked_for(shell, monkeypatch):
    s = shell()
    _pdf(monkeypatch, s.attachments / "r.pdf", [f"text of {n}" for n in range(1, 42)])
    read = await s.run("doc /erudi/attachments/r.pdf 3-4")
    assert read.stdout == (
        "[page 3]\ntext of 3\n[page 4]\ntext of 4\n"
        '[pages 3-4 of 41. Go on with: doc "/erudi/attachments/r.pdf" 5-]\n'
    )
    past = await s.run("doc /erudi/attachments/r.pdf 50-")
    assert past.exit_code == 1 and "has 41 pages" in past.stderr


async def test_a_page_longer_than_the_output_says_how_to_read_its_rest(shell, monkeypatch):
    s = shell()
    page = "".join(f"<{i:05d}>" for i in range(3000))
    _pdf(monkeypatch, s.attachments / "r.pdf", ["short", page])
    first = await s.run("doc /erudi/attachments/r.pdf 2")
    assert "characters omitted" not in first.output()
    shown, note = first.stdout.split("\n[page 2 of 2, its beginning. Go on with: ")
    rest = await s.run(note.rstrip("]\n"))
    whole = f"[page 2]\n{page}\n"
    assert whole.startswith(shown + rest.stdout) and len(rest.stdout) > 5000


async def test_a_long_pdf_stops_at_its_time_and_says_where(shell, monkeypatch):
    s = shell()
    monkeypatch.setattr(documents, "DOC_SECONDS", 0.3)
    _pdf(monkeypatch, s.attachments / "r.pdf", [f"p{n}" for n in range(1, 1000)], delay=0.05)
    began = time.monotonic()
    read = await s.run("doc /erudi/attachments/r.pdf | cat")
    assert time.monotonic() - began < 3
    assert "p1\n" in read.stdout
    assert "doc: stopped at page" in read.stderr and "Go on with: doc" in read.stderr


async def test_a_stuck_parser_is_interrupted_and_gives_its_place_back(shell, monkeypatch):
    s = shell()
    monkeypatch.setattr(documents, "DOC_SECONDS", 0.2)
    monkeypatch.setattr(documents, "GRACE_SECONDS", 0.2)
    ended = threading.Event()

    def stuck(_self, _path):
        try:
            while True:
                sum(range(100))
        finally:
            ended.set()

    (s.attachments / "a.docx").write_bytes(b"x")
    monkeypatch.setattr(documents.DocumentReader, "read", stuck)
    for _ in range(documents.READERS + 1):  # none keeps the place of the next
        ended.clear()
        read = await s.run("doc /erudi/attachments/a.docx")
        assert read.exit_code == 1 and "took too long" in read.stderr
        assert await asyncio.to_thread(ended.wait, 5)


async def test_a_stop_ends_the_parser_too(shell, monkeypatch):
    s = shell()
    began, ended = threading.Event(), threading.Event()

    def stuck(_self, _path):
        began.set()
        try:
            while True:
                sum(range(100))
        finally:
            ended.set()

    (s.attachments / "a.docx").write_bytes(b"x")
    monkeypatch.setattr(documents.DocumentReader, "read", stuck)
    running = asyncio.ensure_future(s.session.measure("doc /erudi/attachments/a.docx"))
    assert await asyncio.to_thread(began.wait, 5)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert await asyncio.to_thread(ended.wait, 5)


async def test_what_unzips_to_too_much_is_not_opened(shell, monkeypatch):
    s = shell()
    monkeypatch.setattr(bounds, "MAX_UNZIPPED_BYTES", 1000)
    with zipfile.ZipFile(s.attachments / "bomb.xlsx", "w", zipfile.ZIP_DEFLATED) as made:
        made.writestr("xl/workbook.xml", b"0" * 100_000)
    read = await s.run("doc /erudi/attachments/bomb.xlsx")
    assert read.exit_code == 1 and "too large" in read.stderr


@pytest.mark.parametrize(
    "command, said",
    [
        ("doc", "usage: doc"),
        ("doc nothing.pdf", "no such file"),
        ("doc /erudi/attachments", "a folder"),
        ("doc /erudi/attachments/a.json", "use cat"),
        ("doc /erudi/attachments/p.png", "an image"),
        ("doc /erudi/attachments/broken.docx", "damaged"),
        ("doc /erudi/attachments/a.json x-y", "usage: doc"),
        ("look", "usage: look"),
        ("look /erudi/attachments/p.png", "cannot see images"),
    ],
)
async def test_what_cannot_be_read_is_said(shell, command, said):
    s = shell()
    (s.attachments / "a.json").write_text("{}")
    (s.attachments / "broken.docx").write_text("no zip")
    _png(s.attachments / "p.png")
    read = await s.run(command)
    assert read.exit_code == 1
    assert said in read.stderr


async def test_look_gives_the_image_the_model_reads(shell):
    s = shell(vision=True)
    _png(s.attachments / "p.png")
    seen = await s.run("look /erudi/attachments/p.png")
    (image,) = seen.images
    assert image.startswith("data:image/png;base64,")
    assert seen.exit_code == 0 and "base64" not in seen.output()
    # The next command shows nothing of it.
    assert (await s.run("ls")).images == ()


async def test_look_is_bounded_and_refuses_what_is_no_image(shell):
    s = shell(vision=True)
    for i in range(documents.MAX_IMAGES + 1):
        _png(s.attachments / f"{i}.png", (40 + i, 20))
    (s.attachments / "t.png").write_text("text")
    seen = await s.run("look /erudi/attachments/t.png")
    assert "not an image" in seen.stderr and seen.images == ()
    many = await s.run("cd /erudi/attachments; look 0.png 1.png 2.png 3.png 4.png")
    assert len(many.images) == documents.MAX_IMAGES and "at most" in many.stderr


async def test_a_model_that_reads_one_image_is_shown_one_and_told_so(shell):
    s = shell(vision=True, one_image=True)
    _png(s.attachments / "a.png")
    _png(s.attachments / "b.png", (60, 20))
    seen = await s.run("cd /erudi/attachments; look a.png b.png")
    assert len(seen.images) == 1
    assert "a.png: shown to you" in seen.stdout and "b.png" not in seen.stdout
    assert "one image at a time" in seen.stdout and "one image at a time" in seen.stderr
    assert len((await s.run("look /erudi/attachments/b.png")).images) == 1


@pytest.mark.parametrize("words", ["-p 7 n.txt", "7 n.txt", "n.txt --lines 7", "n.txt 7"])
async def test_the_range_may_come_first(shell, words):
    s = shell()
    (s.attachments / "n.txt").write_text("\n".join(f"line {i}" for i in range(1, 11)))
    read = await s.run(f"cd /erudi/attachments; doc {words}")
    assert read.stdout.startswith("line 7\n[line 7 of 10.")


async def test_one_line_is_said_in_the_singular(shell):
    s = shell()
    (s.attachments / "n.txt").write_text("only")
    assert (await s.run("doc /erudi/attachments/n.txt")).stdout == "only\n[line 1 of 1: the end]\n"
    assert "it has 1 line\n" in (await s.run("doc /erudi/attachments/n.txt 5")).stderr


async def test_both_read_the_folder_the_user_chose(shell, tmp_path):
    chosen = tmp_path / "Mes documents"
    chosen.mkdir()
    (chosen / "é.txt").write_text("contenu")
    _png(chosen / "p.png")
    secret = tmp_path / "secret.txt"
    secret.write_text("secret")
    os.symlink(secret, chosen / "way out.txt")
    s = shell(chosen=chosen, vision=True)

    assert (await s.run("doc é.txt")).stdout.startswith("contenu\n")
    assert len((await s.run("look p.png")).images) == 1
    # In a command that writes, on the copy.
    both = await s.run("doc é.txt > out.txt && look p.png")
    assert len(both.images) == 1 and both.effects.measured.created
    for command in ('doc "way out.txt"', "doc ../secret.txt", f'doc "{secret}"'):
        read = await s.run(command)
        assert read.exit_code == 1 and "secret\n" not in read.stdout, command


async def test_both_read_what_a_command_made_in_the_scratch_space(shell):
    s = shell(vision=True)
    _png(s.attachments / "p.png")
    assert "one" in (await s.run("echo one > /tmp/x.txt; doc /tmp/x.txt")).stdout
    assert len((await s.run("cp /erudi/attachments/p.png /tmp/; look /tmp/p.png")).images) == 1


def test_the_pages_of_a_real_pdf_are_the_readers(tmp_path):
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.add_blank_page(100, 100)
    out = io.BytesIO()
    writer.write(out)
    path = tmp_path / "blank.pdf"
    path.write_bytes(out.getvalue())
    pages = pdf.PdfPages(path)
    assert pages.count == 2 and pages.text(2) == ""


async def test_a_scan_says_it_has_no_text(shell, monkeypatch):
    s = shell()
    _pdf(monkeypatch, s.attachments / "scan.pdf", ["", ""])
    read = await s.run("doc /erudi/attachments/scan.pdf")
    assert "no text on these pages (a scan?)" in read.stdout


# ------------------------------------------------------------ bytes in an output

PDF_BYTES = (
    b"%PDF-1.3\n%\xc4\xe5\n1 0 obj\n<< /Length 9 >>\nstream\nx\x9c\x01\x00\xffz\x13\nendstream\n"
)


def _zip(path: Path, inside: str):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(inside, "x" * 50)


@pytest.mark.parametrize(
    "command",
    [
        "cat report.pdf",
        "head -3 report.pdf",
        "tail -c 20 report.pdf",
        "sed -n 1,5p report.pdf",
        "cat < report.pdf",
        "cat *.pdf",
        "cat /erudi/attachments/report.pdf | head -4",
    ],
)
async def test_the_bytes_of_a_pdf_never_reach_the_model(shell, command):
    s = shell()
    (s.attachments / "report.pdf").write_bytes(PDF_BYTES)
    read = await s.run(f"cd /erudi/attachments && {command}")
    assert read.exit_code == 0
    assert read.stdout.startswith("[/erudi/attachments/report.pdf is a PDF.")
    assert "doc /erudi/attachments/report.pdf 5-9" in read.stdout
    assert len(read.stdout.splitlines()) == 1 and "obj" not in read.stdout


async def test_a_pipe_or_a_file_gets_every_byte(shell):
    s = shell()
    (s.attachments / "report.pdf").write_bytes(PDF_BYTES)
    made = await s.session.measure(
        "cat /erudi/attachments/report.pdf > a.pdf; cat a.pdf | cat > b.pdf; wc -c < b.pdf"
    )
    assert made.stdout.strip() == str(len(PDF_BYTES))
    for name in ("a.pdf", "b.pdf"):
        assert (s.session.mirror / name).read_bytes() == PDF_BYTES
    await s.session.release()


async def test_a_file_is_told_by_its_content_and_the_command_given_reads_it(shell, monkeypatch):
    s = shell(vision=True)
    _pdf(monkeypatch, s.attachments / "scan 1.txt", ["the page"])
    _zip(s.attachments / "letter.docx", "word/document.xml")
    _zip(s.attachments / "table.bin", "xl/workbook.xml")
    _zip(s.attachments / "all.zip", "a.txt")
    _png(s.attachments / "photo.png")
    _png(s.attachments / "photo")
    (s.attachments / "wide.txt").write_bytes("h\xe9 oui".encode("utf-16"))
    (s.attachments / "data.bin").write_bytes(b"\x00\x01\x02 data")
    at = "/erudi/attachments"
    for name, said in {
        "scan 1.txt": f"a PDF. {{}} To read it: doc '{at}/scan 1.txt'",
        "letter.docx": f"a Word document. {{}} To read it: doc {at}/letter.docx]",
        "table.bin": f"an Excel file. {{}} To read it: cp {at}/table.bin /tmp/copy.xlsx && doc",
        "all.zip": "a zip archive. {} No command here opens it.",
        "photo.png": f"an image. {{}} To see it: look {at}/photo.png]",
        "photo": f"an image. {{}} To see it: cp {at}/photo /tmp/copy.png && look /tmp/copy.png]",
        "wide.txt": f"a text in UTF-16. {{}} To read it: iconv -f UTF-16 -t UTF-8 {at}/wide.txt]",
        "data.bin": "no text. {} No command here reads it.",
    }.items():
        read = await s.run(f"cat '{at}/{name}'")
        middle = "Its bytes are not shown, nor is the rest of this output."
        assert said.format(middle) in read.stdout, name

    assert "the page" in (await s.run(f"doc '{at}/scan 1.txt'")).stdout
    copied = await s.run(f"cp {at}/photo /tmp/copy.png && look /tmp/copy.png")
    assert len(copied.images) == 1
    assert (await s.run(f"iconv -f UTF-16 -t UTF-8 {at}/wide.txt")).stdout == "h\xe9 oui"


async def test_an_image_is_not_offered_to_a_model_that_sees_none(shell):
    s = shell()
    _png(s.attachments / "photo.png")
    read = await s.run("cat /erudi/attachments/photo.png")
    assert "This model cannot see images." in read.stdout and "look" not in read.stdout


async def test_a_text_is_shown_whatever_its_encoding_or_its_subject(shell):
    s = shell()
    (s.attachments / "old.txt").write_bytes("d\xe9j\xe0 vu\n".encode("latin-1"))
    (s.attachments / "code.txt").write_bytes(b"a PDF starts with %PDF-\n")
    for name, shown in (("old.txt", "j\ufffd vu"), ("code.txt", "starts with %PDF-")):
        assert shown in (await s.run(f"cat /erudi/attachments/{name}")).stdout


async def test_a_file_the_command_does_not_name_loses_its_lines_alone(shell):
    s = shell()
    (s.attachments / "data.bin").write_bytes(b"\x00\xff\xfe\x01\n")
    read = await s.run('echo before; for f in /erudi/attachments/*; do cat "$f"; done; echo after')
    assert read.stdout.startswith("before\nafter\n")
    assert "[1 line(s) left out" in read.stdout and "\x00" not in read.stdout


async def test_it_holds_in_the_folder_the_user_chose(shell, tmp_path):
    chosen = tmp_path / "docs"
    chosen.mkdir()
    (chosen / "report.pdf").write_bytes(PDF_BYTES)
    s = shell(chosen=chosen)
    for command in ("cat report.pdf", "cat report.pdf; echo x > made.txt"):
        assert (await s.run(command)).stdout.startswith("[/workspace/report.pdf is a PDF.")


LONG = "a sentence about nothing. " * 14  # longer than a file name may be


async def test_looking_for_the_file_never_costs_what_the_command_did(shell):
    s = shell()
    (s.attachments / "report.pdf").write_bytes(PDF_BYTES)
    made = await s.session.measure(
        f"echo '{LONG}' > notes.md; head -3 /erudi/attachments/report.pdf"
    )
    assert made.ran and made.error is None
    assert made.stdout.startswith("[/erudi/attachments/report.pdf is a PDF.")
    assert (s.session.mirror / "notes.md").read_text() == LONG + "\n"
    await s.session.release()


async def test_what_was_written_in_the_folder_itself_is_never_said_undone(shell, tmp_path):
    chosen = tmp_path / "docs"
    chosen.mkdir()
    (chosen / "report.pdf").write_bytes(PDF_BYTES)
    s = shell(chosen=chosen)
    s.session.mode = MODE_FALLBACK
    asked = await s.session.measure(f"echo '{LONG}' > notes.md; head -3 report.pdf")
    done = await s.session.run_on_folder(asked, lambda _started: None)
    assert done.error is None and "report.pdf is a PDF." in done.stdout
    assert (chosen / "notes.md").read_text() == LONG + "\n"


async def test_a_file_that_cannot_be_opened_is_passed_over(shell, monkeypatch):
    s = shell()
    (s.attachments / "report.pdf").write_bytes(PDF_BYTES)
    (s.attachments / "held.txt").write_text("x")
    head = documents._head

    def held(path):
        if path.name == "held.txt":
            raise PermissionError(path)
        return head(path)

    monkeypatch.setattr(documents, "_head", held)
    read = await s.run("cd /erudi/attachments && cat held.txt report.pdf")
    assert read.stdout.startswith("[/erudi/attachments/report.pdf is a PDF.")


@pytest.mark.parametrize(
    "data, shown",
    [
        (b"first\r\nlast\r\n\x1a", "last"),
        (b"a,b\n1,\x002\n3,4\n", "3,4"),
        (b"10%\x08\x08\x0820%\x08\x08\x0830%\n", "30%"),
        ("caf\u00e9 \x08 fini\n".encode() * 9_000, "caf\u00e9"),
        ("d\xe9j\xe0 vu\r\n\x1a".encode("cp1252"), "vu"),
        ("\xe9tape 10%\x08\x08\x0820%\n".encode("latin-1") * 200, "tape 10%20%"),
        ("Zo\u00e9\x01Dupr\u00e9\n".encode(), "Zo\u00e9 Dupr\u00e9"),
    ],
    ids=["dos", "nul", "progress", "accents", "cp1252", "latin", "fields"],
)
async def test_a_text_with_a_few_control_characters_is_shown(shell, data, shown):
    s = shell()
    (s.attachments / "build.log").write_bytes(data)
    read = await s.run("cat /erudi/attachments/build.log")
    assert shown in read.stdout and "no text" not in read.stdout
    assert not documents.holds_bytes(read.stdout)


async def test_a_result_that_is_not_the_bytes_of_the_file_is_shown(shell):
    s = shell()
    (s.attachments / "report.pdf").write_bytes(PDF_BYTES)
    at = "cd /erudi/attachments && "
    listed = await s.run(at + "find . -name '*.pdf' -print0")
    assert listed.stdout.strip() == "./report.pdf"
    counted = await s.run(at + "grep -c obj report.pdf; printf 'a\\0b\\n'")
    assert counted.stdout.splitlines()[0].isdigit() and "a b" in counted.stdout
    first = await s.run(at + "head -1 report.pdf; wc -c < report.pdf")
    assert first.stdout.split() == ["%PDF-1.3", str(len(PDF_BYTES))]
    dumped = await s.run(at + "xxd report.pdf | head -1")
    assert dumped.stdout.startswith("00000000")


async def test_a_bare_name_is_found_among_the_attachments(shell, monkeypatch):
    s = shell(vision=True)
    _pdf(monkeypatch, s.attachments / "report.pdf", ["the page"])
    _png(s.attachments / "photo.png")
    assert "the page" in (await s.run("doc report.pdf 1")).stdout
    assert len((await s.run("look photo.png")).images) == 1
    elsewhere = await s.run("doc /workspace/report.pdf")
    assert elsewhere.exit_code == 1
    assert "the one attached is /erudi/attachments/report.pdf" in elsewhere.stderr
    # A file of the folder comes first.
    assert "mine" in (await s.run("echo mine > report.pdf.txt; doc report.pdf.txt")).stdout
