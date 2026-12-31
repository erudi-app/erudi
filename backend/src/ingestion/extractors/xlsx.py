"""XLSX extractor — openpyxl, every sheet, computed values.

Each worksheet becomes a ``## <sheet name>`` section holding one Markdown
table (first non-empty row = header). ``data_only=True`` reads cached
formula RESULTS, not formula strings.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from src.core.logging import logger
from src.ingestion.cleaning import clean_extracted_text
from src.ingestion.markdown import rows_to_markdown_table
from src.core.exceptions import DocumentTooLargeException, UnreadableDocumentException
from src.ingestion.bounds import CELL_CHARS, TextBudget, check_package
from src.ingestion.types import ExtractedDocument

# openpyxl 3.1's OSError for a zip package without a workbook part
# (openpyxl/reader/excel.py, ``_find_workbook_part``).
_NO_WORKBOOK_PART = "File contains no valid workbook part"


# The last row a sheet can have.
_MAX_ROWS = 1_048_576


def _rows(sheet, budget: TextBudget) -> list[list[str]]:
    """The rows that hold something, each up to its last filled cell. What the
    sheet declares of its size is ignored: every row would be that wide."""
    sheet.reset_dimensions()
    rows = []
    for number, values in enumerate(sheet.iter_rows(values_only=True), start=1):
        if number > _MAX_ROWS:
            raise DocumentTooLargeException(f"a row past {_MAX_ROWS}")
        row = ["" if value is None else str(value) for value in values]
        while row and not row[-1].strip():
            row.pop()
        if row:
            budget.take(CELL_CHARS * len(row) + sum(map(len, row)))
            rows.append(row)
    return rows


class XlsxExtractor:
    def extract(self, path: Path) -> ExtractedDocument:
        # Function scope: openpyxl stays out of the boot heap until the first XLSX (#621).
        import openpyxl
        from openpyxl.utils.exceptions import InvalidFileException

        check_package(path)
        try:
            workbook = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        except (InvalidFileException, zipfile.BadZipFile, KeyError) as e:
            # The user's file is not an Excel workbook: not a zip (BadZipFile,
            # a text renamed .xlsx), a zip without the workbook's parts
            # (KeyError from the archive lookup), or a format openpyxl refuses.
            # Only the opening is guarded, as in the DOCX extractor, with the
            # same compromise on a KeyError openpyxl itself would raise there.
            raise UnreadableDocumentException(
                f"not a valid Excel workbook ({type(e).__name__})"
            ) from e
        except OSError as e:
            # Another Office package renamed .xlsx (a Word document): openpyxl
            # finds no workbook part. Matched on openpyxl's own wording, so a
            # real I/O error (a file that vanished, a denied read) is not hidden.
            if _NO_WORKBOOK_PART not in str(e):
                raise
            raise UnreadableDocumentException(
                f"not an Excel workbook, another Office file ({type(e).__name__})"
            ) from e
        try:
            sections: list[str] = []
            budget, written = TextBudget(), TextBudget()
            for sheet in workbook.worksheets:
                rows = _rows(sheet, budget)
                if not rows:
                    continue
                table = rows_to_markdown_table(rows)
                written.take(len(table))
                sections.append(f"## {sheet.title}\n\n{table}")
        finally:
            workbook.close()

        markdown = clean_extracted_text("\n\n".join(sections))
        logger.debug(
            f"XLSX extracted: {path.name} ({len(sections)} non-empty sheets, "
            f"{len(markdown)} chars)"
        )
        return ExtractedDocument(
            markdown=markdown,
            status="active",
            metadata={"extractor": "xlsx", "sheet_count": len(sections)},
        )
