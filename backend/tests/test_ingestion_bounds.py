"""What a hostile document may take of the memory (#890): the declared sizes
are checked before, and the reading stops once it has produced too much.

The real extractors on files built here; bounds lowered where a test reaches one.
"""

import tracemalloc
import zipfile
from contextlib import contextmanager

import pytest

from src.core.exceptions import DocumentTooLargeException
from src.ingestion import bounds
from src.ingestion.markdown import rows_to_markdown_table
from src.ingestion.reader import DocumentReader

pytestmark = pytest.mark.unit


@contextmanager
def _under(megabytes):
    tracemalloc.start()
    try:
        yield
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < megabytes * 1024 * 1024


def _rewritten(source, target, part, change):
    with zipfile.ZipFile(source) as a, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as b:
        for item in a.infolist():
            data = a.read(item)
            b.writestr(item.filename, change(data) if item.filename == part else data)
    return target


@pytest.fixture
def book(tmp_path):
    import openpyxl

    path = tmp_path / "book.xlsx"
    made = openpyxl.Workbook()
    made.active["A1"], made.active["B1"] = "name", "amount"
    made.active["A2"], made.active["B2"] = "alice", 10
    made.save(path)

    def sheet(xml):
        head = b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        body = head + xml.encode() + b"</worksheet>"
        return _rewritten(path, tmp_path / "h.xlsx", "xl/worksheets/sheet1.xml", lambda _d: body)

    return sheet


@pytest.fixture
def word(tmp_path):
    import docx

    path = tmp_path / "word.docx"
    made = docx.Document()
    made.add_paragraph("x")
    made.add_table(1, 1).cell(0, 0).text = "cell"
    made.save(path)
    return lambda change: _rewritten(path, tmp_path / "h.docx", "word/document.xml", change)


def _row(number, cells="", column="A"):
    text = f'<c r="{column}{number}" t="inlineStr"><is><t>x{number}</t></is></c>'
    return f'<row r="{number}">{text}{cells}</row>'


def test_a_sheet_that_declares_every_column_costs_its_own_cells(book):
    rows = "".join(_row(n) for n in range(1, 401))
    path = book(f'<dimension ref="A1:XFD1048576"/><sheetData>{rows}</sheetData>')
    with _under(40):
        text = DocumentReader().read(path).markdown
    assert "| x400 |" in text


def test_a_sheet_of_far_cells_stops(book, monkeypatch):
    monkeypatch.setattr(bounds, "MAX_TEXT_CHARS", 1_000_000)
    rows = "".join(_row(n, column="XFD") for n in range(1, 2000))
    path = book(f"<sheetData>{rows}</sheetData>")
    with _under(60), pytest.raises(DocumentTooLargeException):
        DocumentReader().read(path)


def test_a_row_of_countless_cells_is_not_opened(book, monkeypatch):
    monkeypatch.setattr(bounds, "MAX_TREE_TAGS", 1000)
    path = book(f"<sheetData>{_row(1, '<c/>' * 3000)}</sheetData>")
    with pytest.raises(DocumentTooLargeException):
        DocumentReader().read(path)


def test_a_long_sheet_of_ordinary_rows_is_read(book, monkeypatch):
    monkeypatch.setattr(bounds, "MAX_TREE_TAGS", 1000)
    path = book(f"<sheetData>{''.join(_row(n) for n in range(1, 3001))}</sheetData>")
    assert "| x3000 |" in DocumentReader().read(path).markdown


def test_a_word_file_of_countless_tags_is_not_opened(word, monkeypatch):
    monkeypatch.setattr(bounds, "MAX_TREE_TAGS", 5000)
    path = word(lambda data: data.replace(b"<w:sectPr", b"<w:p/>" * 10_000 + b"<w:sectPr", 1))
    with pytest.raises(DocumentTooLargeException):
        DocumentReader().read(path)


def test_a_cell_that_spans_a_billion_columns_stops(word):
    span = b'<w:tcPr><w:gridSpan w:val="1000000000"/>'
    path = word(lambda data: data.replace(b"<w:tcPr>", span, 1))
    with _under(60), pytest.raises(DocumentTooLargeException):
        DocumentReader().read(path)


@pytest.mark.parametrize("name", ["word/media/image1.png", "xl/media/image1.png"])
def test_what_unzips_to_too_much_is_not_opened(tmp_path, monkeypatch, name):
    monkeypatch.setattr(bounds, "MAX_UNZIPPED_BYTES", 1000)
    path = tmp_path / ("a.docx" if name.startswith("word") else "a.xlsx")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as made:
        made.writestr(name, b"0" * 100_000)
    with pytest.raises(DocumentTooLargeException):
        DocumentReader().read(path)


def test_one_long_row_does_not_widen_every_other(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("," * 20_000 + "x\n" + "a,b\n" * 20_000)
    with _under(400), pytest.raises(DocumentTooLargeException):
        DocumentReader().read(path)


def test_a_table_is_measured_before_it_is_written(monkeypatch):
    monkeypatch.setattr(bounds, "MAX_TEXT_CHARS", 100)
    assert rows_to_markdown_table([["a", "b"]] * 5)
    with pytest.raises(DocumentTooLargeException):
        rows_to_markdown_table([["a" * 60, "b"]] * 2)


def test_a_pdf_stops_at_the_page_that_is_too_much(tmp_path, monkeypatch):
    from src.ingestion.extractors import pdf

    read: list = []

    class Pages:
        count = 1000

        def __init__(self, _path):
            pass

        def text(self, number):
            read.append(number)
            return "x" * 60

    monkeypatch.setattr(pdf, "PdfPages", Pages)
    monkeypatch.setattr(bounds, "MAX_TEXT_CHARS", 100)
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF")
    with pytest.raises(DocumentTooLargeException):
        DocumentReader().read(path)
    assert read == [1, 2]
