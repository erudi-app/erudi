"""PDF extractor — deterministic fast-path over the native text layer.

Difficulty routing happens HERE (second dimension of the reader's 2-D
routing): a PDF with a usable text layer is extracted page by page with
pypdf; a scanned PDF (no/negligible text layer) is accepted as
``pending_vision`` — zero chunks now, indexed by the OCR/VLM tiers of a
later release.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from src.core.logging import logger
from src.ingestion.cleaning import clean_extracted_text
from src.core.exceptions import UnreadableDocumentException
from src.ingestion.bounds import TextBudget
from src.ingestion.types import ExtractedDocument, ExtractedPage


@contextmanager
def _verdicts():
    """pypdf's verdict on the file itself, as what the readers report."""
    from pypdf.errors import FileNotDecryptedError, PdfReadError

    try:
        yield
    except FileNotDecryptedError as e:
        # Locked by a password the user did not give: nothing can be read.
        raise UnreadableDocumentException(
            f"PDF protected by a password ({type(e).__name__})"
        ) from e
    except PdfReadError as e:
        # pypdf's verdict on the file itself (PdfStreamError on a text
        # renamed .pdf, EmptyFileError, a damaged cross-reference table):
        # the user's file, not a defect. DependencyError (a package the
        # build lacks: AES needs cryptography, which every build has) is
        # not a PdfReadError: it stays a defect. Compromise: the guard spans the page extraction too, so
        # a PdfReadError pypdf raises there on a page it cannot parse
        # marks the whole file unreadable, even if pypdf were the one at
        # fault.
        raise UnreadableDocumentException(f"not a valid PDF ({type(e).__name__})") from e


class PdfPages:
    """A PDF read one page at a time, each only when it is asked for."""

    def __init__(self, path: Path):
        # Function scope: pypdf stays out of the boot heap until the first PDF (#621).
        from pypdf import PdfReader

        with _verdicts():
            self._pages = PdfReader(str(path)).pages
            self.count = len(self._pages)

    def text(self, number: int) -> str:
        """The cleaned text of the page ``number``, from 1."""
        with _verdicts():
            return clean_extracted_text(self._pages[number - 1].extract_text() or "")


class PdfExtractor:
    # Below this average per page the "text layer" is noise (page numbers,
    # stray watermark glyphs), not content — treat as scanned.
    MIN_AVG_CHARS_PER_PAGE = 25

    def extract(self, path: Path) -> ExtractedDocument:
        reader = PdfPages(path)
        budget = TextBudget()
        pages = []
        for number in range(1, reader.count + 1):
            text = reader.text(number)
            budget.take(len(text))
            pages.append(ExtractedPage(page_number=number, text=text))

        total_chars = sum(len(p.text) for p in pages)
        logger.debug(f"PDF extracted: {path.name} ({len(pages)} pages, {total_chars} chars)")
        if not pages or total_chars / len(pages) < self.MIN_AVG_CHARS_PER_PAGE:
            logger.warning(
                f"PDF {path.name}: no usable text layer "
                f"({len(pages)} pages, {total_chars} chars) - "
                f"routed to pending_vision (scanned?)"
            )
            return ExtractedDocument(
                markdown="",
                status="pending_vision",
                metadata={
                    "extractor": "pdf",
                    "page_count": len(pages),
                    "reason": "no usable text layer (scanned?)",
                },
            )

        markdown = "\n\n".join(p.text for p in pages if p.text)
        return ExtractedDocument(
            markdown=markdown,
            status="active",
            pages=pages,
            metadata={"extractor": "pdf", "page_count": len(pages)},
        )
