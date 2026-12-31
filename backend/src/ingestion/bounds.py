"""What reading a document may take of the memory, whoever reads it: the
Knowledge Base, a question's attachments, the shell's ``doc``.

A few kilobytes of Word or Excel can ask for gigabytes: a zip of zeros,
millions of empty elements, a cell that spans a billion columns, a sheet that
declares sixteen thousand. So the package is measured before its parser opens
it (``check_package``: what the archive declares, which ``zipfile`` never
exceeds, and the elements the parser would hold at once), and the text is
counted as it is produced (``TextBudget``).
"""

from __future__ import annotations

import xml.parsers.expat
import zipfile
from pathlib import Path

from src.core.exceptions import DocumentTooLargeException

MAX_UNZIPPED_BYTES = 300 * 1024 * 1024
# The tags of the elements held at once: a whole Word document, a workbook's
# strings and styles, one row of a sheet (its rows are read one at a time). Two
# million empty paragraphs take python-docx 430 MB (measured).
MAX_TREE_TAGS = 2_000_000
# About ten thousand pages.
MAX_TEXT_CHARS = 20_000_000
# What a cell adds to its text in a Markdown table.
CELL_CHARS = 3
_CHUNK = 1 << 20
_SHEETS = "xl/worksheets/"


class TextBudget:
    """The characters one document may still produce."""

    def __init__(self) -> None:
        self._left = MAX_TEXT_CHARS

    def take(self, chars: int) -> None:
        self._left -= chars
        if self._left < 0:
            raise DocumentTooLargeException(f"more than {MAX_TEXT_CHARS} characters of text")


def check_package(path: Path) -> None:
    """Refuse a Word or Excel file its parser could not hold. One that is no
    zip is left to the parser, which says what it is."""
    try:
        with zipfile.ZipFile(path) as package:
            items = package.infolist()
            if sum(item.file_size for item in items) > MAX_UNZIPPED_BYTES:
                raise DocumentTooLargeException(f"more than {MAX_UNZIPPED_BYTES} bytes unzipped")
            held = 0
            for item in items:
                if not item.filename.lower().endswith((".xml", ".rels")):
                    continue
                tags = _tags(package, item)
                if not item.filename.lower().startswith(_SHEETS):
                    held += tags
                elif tags > MAX_TREE_TAGS:
                    _check_rows(package, item)
                if held > MAX_TREE_TAGS:
                    raise DocumentTooLargeException(f"more than {MAX_TREE_TAGS} XML elements")
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError):
        # Damaged, a compression zipfile does not know, or encrypted.
        return


def _tags(package: zipfile.ZipFile, item: zipfile.ZipInfo) -> int:
    """At least as many as the elements of a part, for the price of reading it."""
    count = 0
    with package.open(item) as part:
        while chunk := part.read(_CHUNK):
            count += chunk.count(b"<")
    return count


def _check_rows(package: zipfile.ZipFile, item: zipfile.ZipInfo) -> None:
    """A long sheet: the elements between the ends of two rows."""
    since = 0

    def start(_name, _attributes) -> None:
        nonlocal since
        since += 1
        if since > MAX_TREE_TAGS:
            raise DocumentTooLargeException(f"more than {MAX_TREE_TAGS} XML elements in a row")

    def end(name) -> None:
        nonlocal since
        if name.rpartition(":")[2] == "row":
            since = 0

    parser = xml.parsers.expat.ParserCreate()
    parser.StartElementHandler, parser.EndElementHandler = start, end
    try:
        with package.open(item) as part:
            while chunk := part.read(_CHUNK):
                parser.Parse(chunk)
    except xml.parsers.expat.ExpatError:
        return  # damaged: the parser of the document says so
