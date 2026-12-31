"""#492 - question attachments: files and folders resolved into model-visible text.

The resolver is the single place that turns the local filesystem paths a
question carries into delimited attachment blocks. It routes every file through
the Knowledge Base's ``DocumentReader`` (no second parser), walks a dropped
directory, caps the total text per question, and reports per-file problems
instead of failing the turn.

Fixtures are built at test time in ``tmp_path`` -- the convention already used
by ``test_ingestion_reader`` -- so no binary blobs are checked into the tree.
"""

import logging

import pytest

from tests.test_ingestion_reader import INVALID_DOCUMENTS

from src.ingestion import bounds
from src.ingestion.types import ExtractedDocument, ExtractedPage
from src.utils import attachment_utils
from src.utils.attachment_utils import (
    ATTACHMENT_TOKEN_BUDGET,
    MAX_ATTACHMENT_FILES,
    TRUNCATION_MARKER,
    resolve_attachments,
)

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Fixture builders - real files, real extractors, no mocks.
# ---------------------------------------------------------------------------


def _write_txt(directory, name="notes.txt", body="Quarterly notes for the team."):
    path = directory / name
    path.write_text(body, encoding="utf-8")
    return path


def _write_md(directory, name="readme.md"):
    path = directory / name
    path.write_text("# Title\n\nSome markdown body.\n", encoding="utf-8")
    return path


def _write_png(directory, name="scan.png"):
    path = directory / name
    path.write_bytes(bytes([137, 80, 78, 71, 13, 10, 26, 10]))
    return path


# ---------------------------------------------------------------------------
# Happy path. Every format goes through the same DocumentReader call, whose
# extractors test_ingestion_reader covers one by one.
# ---------------------------------------------------------------------------


class TestSupportedFiles:
    def test_a_supported_file_yields_a_delimited_block(self, tmp_path):
        path = _write_txt(tmp_path)

        resolved = resolve_attachments([str(path)])

        assert resolved.issues == []
        assert f"[Attached file: {path.name}]" in resolved.block
        assert "[End of attached file]" in resolved.block
        assert "Quarterly notes" in resolved.block
        assert TRUNCATION_MARKER not in resolved.block
        assert resolved.paths == [str(path)]
        assert resolved.truncated_names == []

    def test_no_attachments_yields_an_empty_result(self):
        for empty in (None, [], ["", "   "]):
            resolved = resolve_attachments(empty)
            assert resolved.block == ""
            assert resolved.paths == []
            assert resolved.issues == []

    def test_several_files_keep_the_order_they_were_attached_in(self, tmp_path):
        first = _write_txt(tmp_path, "first.txt", "First document body.")
        second = _write_txt(tmp_path, "second.txt", "Second document body.")

        resolved = resolve_attachments([str(first), str(second)])

        assert resolved.block.index("first.txt") < resolved.block.index("second.txt")
        assert resolved.paths == [str(first), str(second)]

    def test_the_same_file_attached_twice_is_read_once(self, tmp_path):
        path = _write_txt(tmp_path)

        resolved = resolve_attachments([str(path), str(path)])

        assert resolved.paths == [str(path)]
        assert resolved.block.count("[Attached file: notes.txt]") == 1


# ---------------------------------------------------------------------------
# Directory walk.
# ---------------------------------------------------------------------------


class TestDirectoryWalk:
    def test_a_directory_contributes_its_supported_files(self, tmp_path):
        folder = tmp_path / "dossier"
        folder.mkdir()
        _write_txt(folder, "a.txt", "Body of A.")
        _write_md(folder, "b.md")
        (folder / "ignored.odt").write_text("not supported", encoding="utf-8")

        resolved = resolve_attachments([str(folder)])

        assert "[Attached file: a.txt]" in resolved.block
        assert "[Attached file: b.md]" in resolved.block
        # An unsupported sibling inside a folder is skipped silently: the user
        # dropped a folder, not that file.
        assert "ignored.odt" not in resolved.block
        assert resolved.issues == []

    def test_the_walk_reaches_one_level_below_the_dropped_folder(self, tmp_path):
        folder = tmp_path / "dossier"
        (folder / "sub").mkdir(parents=True)
        _write_txt(folder, "top.txt", "Top level body.")
        _write_txt(folder / "sub", "nested.txt", "Nested body.")
        deeper = folder / "sub" / "deeper"
        deeper.mkdir()
        _write_txt(deeper, "too_deep.txt", "Too deep body.")

        resolved = resolve_attachments([str(folder)])

        assert "top.txt" in resolved.block
        assert "nested.txt" in resolved.block
        assert "too_deep.txt" not in resolved.block

    def test_hidden_entries_are_skipped(self, tmp_path):
        folder = tmp_path / "dossier"
        folder.mkdir()
        _write_txt(folder, ".secret.txt", "Hidden body.")
        _write_txt(folder, "visible.txt", "Visible body.")

        resolved = resolve_attachments([str(folder)])

        assert "visible.txt" in resolved.block
        assert ".secret.txt" not in resolved.block

    def test_an_empty_folder_is_reported_and_reads_nothing(self, tmp_path):
        folder = tmp_path / "vide"
        folder.mkdir()

        resolved = resolve_attachments([str(folder)])

        assert resolved.block == ""
        assert [issue.reason for issue in resolved.issues] == ["empty_folder"]

    def test_the_expanded_file_count_is_capped(self, tmp_path):
        folder = tmp_path / "dossier"
        folder.mkdir()
        for index in range(MAX_ATTACHMENT_FILES + 5):
            _write_txt(folder, f"file_{index:03d}.txt", f"Body {index}.")

        resolved = resolve_attachments([str(folder)])

        assert len(resolved.paths) == MAX_ATTACHMENT_FILES
        assert any(issue.reason == "too_many" for issue in resolved.issues)


# ---------------------------------------------------------------------------
# Per-file failures never fail the turn.
# ---------------------------------------------------------------------------


class TestPerFileFailures:
    def test_an_unsupported_extension_is_reported_not_raised(self, tmp_path):
        path = tmp_path / "archive.zip"
        path.write_bytes(b"PK\x03\x04")

        resolved = resolve_attachments([str(path)])

        assert [issue.reason for issue in resolved.issues] == ["unsupported"]
        assert resolved.paths == [str(path)]
        # The model is told the file exists and could not be read.
        assert "[Attached file: archive.zip]" in resolved.block
        assert "could not be read" in resolved.block

    def test_a_missing_file_is_reported(self, tmp_path):
        missing = tmp_path / "ghost.txt"

        resolved = resolve_attachments([str(missing)])

        assert [issue.reason for issue in resolved.issues] == ["missing"]
        assert "ghost.txt" in resolved.block

    def test_an_image_comes_back_as_pending_vision(self, tmp_path):
        path = _write_png(tmp_path)

        resolved = resolve_attachments([str(path)])

        assert [issue.reason for issue in resolved.issues] == ["pending_vision"]
        assert "scan.png" in resolved.block
        assert "could not be read" in resolved.block

    def test_an_empty_file_is_reported(self, tmp_path):
        path = tmp_path / "blank.txt"
        path.write_text("   \n\n", encoding="utf-8")

        resolved = resolve_attachments([str(path)])

        assert [issue.reason for issue in resolved.issues] == ["empty"]

    def test_an_extraction_error_is_reported_not_raised(self, tmp_path, monkeypatch, caplog):
        path = _write_txt(tmp_path)

        def _boom(self, _path):
            raise RuntimeError("extractor exploded")

        monkeypatch.setattr("src.ingestion.reader.DocumentReader.read", _boom)

        with caplog.at_level(logging.INFO, logger="erudi"):
            resolved = resolve_attachments([str(path)])

        assert [issue.reason for issue in resolved.issues] == ["failed"]
        assert "could not be read" in resolved.block
        # Our own extractor failing is a defect: ERROR, with the traceback.
        (error,) = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert error.exc_info

    # One row: the resolver maps every UnreadableDocumentException alike; the
    # reader's own test takes each format's failure.
    @pytest.mark.parametrize("name, build, library_error", INVALID_DOCUMENTS[:1])
    def test_an_invalid_document_attachment_is_a_warning(
        self, tmp_path, caplog, name, build, library_error
    ):
        """The user's file is not what its extension says (#752): reported as
        unreadable, one WARNING without a traceback, nothing at ERROR."""
        path = tmp_path / name
        build(path)

        with caplog.at_level(logging.INFO, logger="erudi"):
            resolved = resolve_attachments([str(path)])

        assert [issue.reason for issue in resolved.issues] == ["unreadable"]
        assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []
        (warning,) = [
            r
            for r in caplog.records
            if r.levelno == logging.WARNING and name in r.getMessage() and r.name == "erudi"
        ]
        assert library_error in warning.getMessage()
        assert not warning.exc_info

    def test_one_bad_file_does_not_stop_the_good_one(self, tmp_path):
        good = _write_txt(tmp_path, "good.txt", "Readable body here.")
        bad = tmp_path / "bad.zip"
        bad.write_bytes(b"PK\x03\x04")

        resolved = resolve_attachments([str(bad), str(good)])

        assert "Readable body here." in resolved.block
        assert [issue.reason for issue in resolved.issues] == ["unsupported"]


# ---------------------------------------------------------------------------
# Token budget.
# ---------------------------------------------------------------------------


def _counter_tokens(text: str) -> int:
    """``text`` in the compaction counter's tokens (digits one each, the 1.2
    floor), computed here from the public weight so the test does not lean on
    the helper it checks."""
    import math

    from langchain_core.messages import HumanMessage

    from src.agents.token_accounting import counter_weight

    return math.ceil(counter_weight(HumanMessage(text)) * len(text) / 4)


def _kept_text(block: str) -> str:
    """The file text a single-file block carries, without its frame."""
    body = block.split("\n", 1)[1].rsplit("\n", 1)[0]
    return body.replace(f"\n{TRUNCATION_MARKER}", "").replace(TRUNCATION_MARKER, "")


# 30 000+ characters of the #759 QA file: short French lines dense in digits.
_DIGIT_LINES = "\n".join(
    f"Ligne {n} : le camion {n} a parcouru {(n * 7919) % 99991} km." for n in range(1, 900)
)[:30_000]

_PROSE = (
    "The committee met on a grey morning and went through the proposals one by one, "
    "weighing what each would cost the town and what it would bring to its people. "
)


class TestBudget:
    def test_content_over_the_budget_is_truncated_with_an_explicit_marker(self, tmp_path):
        body = "A" * 30_000
        path = _write_txt(tmp_path, "huge.txt", body)

        resolved = resolve_attachments([str(path)])

        assert TRUNCATION_MARKER in resolved.block
        assert resolved.truncated_names == ["huge.txt"]
        assert len(resolved.block) < len(body)

    def test_the_budget_spans_the_whole_question_not_one_file(self, tmp_path):
        # About 5 700 of the 6 000 tokens, then a file that cannot fit whole.
        first = _write_txt(tmp_path, "first.txt", "B" * 19_000)
        second = _write_txt(tmp_path, "second.txt", "C" * 10_000)

        resolved = resolve_attachments([str(first), str(second)])

        assert resolved.truncated_names == ["second.txt"]
        assert resolved.block.count(TRUNCATION_MARKER) == 1

    def test_the_attachment_budget_is_in_tokens_so_digit_dense_text_is_cut_shorter(self, tmp_path):
        path = _write_txt(tmp_path, "big.txt", _DIGIT_LINES)

        resolved = resolve_attachments([str(path)])

        kept = _kept_text(resolved.block)
        assert resolved.truncated_names == ["big.txt"]
        assert _DIGIT_LINES.startswith(kept)
        assert _counter_tokens(kept) <= ATTACHMENT_TOKEN_BUDGET
        assert len(kept) < 24_000

    def test_latin_prose_keeps_about_the_same_budget(self, tmp_path):
        body = _PROSE * 300  # about 48 000 characters
        path = _write_txt(tmp_path, "essay.txt", body)

        resolved = resolve_attachments([str(path)])

        kept = _kept_text(resolved.block)
        assert resolved.truncated_names == ["essay.txt"]
        assert body.startswith(kept)
        assert _counter_tokens(kept) <= ATTACHMENT_TOKEN_BUDGET
        # 6 000 tokens at the 1.2 floor: 20 000 characters, the 24 000 of a
        # chars/4 budget less the floor's margin.
        assert 19_000 <= len(kept) <= 24_000

    def test_a_latin_head_ahead_of_a_dense_tail_keeps_nearly_the_whole_budget(self, tmp_path):
        """The cut is the longest head within the budget, whatever follows it:
        an English beginning keeps its tokens ahead of a Chinese tail."""
        body = _PROSE * 150 + "这是一个很长的中文句子" * 50_000
        path = _write_txt(tmp_path, "mixed.txt", body)

        resolved = resolve_attachments([str(path)])

        kept = _kept_text(resolved.block)
        assert body.startswith(kept)
        assert 0.9 * ATTACHMENT_TOKEN_BUDGET <= _counter_tokens(kept) <= ATTACHMENT_TOKEN_BUDGET

    def test_the_text_can_be_shortened_again_without_reading_the_files(self, tmp_path, monkeypatch):
        first = _write_txt(tmp_path, "first.txt", "one\n" * 300)
        second = _write_txt(tmp_path, "second.txt", "two\n" * 300)
        resolved = resolve_attachments([str(first), str(second)])
        assert resolved.truncated_names == []
        first.unlink()

        shorter = resolved.within(500)
        # The header of the second file included.
        assert 450 < _counter_tokens(_kept_text(shorter.block)) < 550
        assert "one" in shorter.block and shorter.truncated_names == ["second.txt"]
        assert shorter.paths == resolved.paths
        assert resolved.within(ATTACHMENT_TOKEN_BUDGET) == resolved
        nothing = resolved.within(0)
        assert "one" not in nothing.block and nothing.block.count(TRUNCATION_MARKER) == 2

    def test_reading_the_files_does_not_depend_on_the_loaded_model(self, tmp_path, monkeypatch):
        """Which model is loaded is known later: the turn then shortens the
        text to its window (``within``)."""
        from src.core import config
        from src.engines import memory_budget
        from src.engines.base_engine import BaseEngine

        path = _write_txt(tmp_path, "big.txt", _DIGIT_LINES)
        blocks = []
        for window, digits in ((4_096, 1.0), (131_072, 0.34)):
            engine = type(
                "_Engine",
                (BaseEngine,),
                {
                    "effective_context_tokens": classmethod(lambda cls, w=window: w),
                    "memory_bound_tokens": classmethod(lambda cls, w=window: w),
                },
            )
            monkeypatch.setattr(config, "LLM_Engine", engine)
            monkeypatch.setattr(memory_budget, "budget_digit_tokens", lambda e, d=digits: d)
            blocks.append(resolve_attachments([str(path)]).block)

        assert blocks[0] == blocks[1]
        assert _counter_tokens(_kept_text(blocks[0])) <= ATTACHMENT_TOKEN_BUDGET


class TestWhereTheRestIs:
    """What a turn that carries the shell reads after a text cut short (#890)."""

    @staticmethod
    def _resolved(path, monkeypatch, budget=60):
        monkeypatch.setattr(attachment_utils, "ATTACHMENT_TOKEN_BUDGET", budget)
        return resolve_attachments([str(path)], readable_in=path.parent)

    def test_a_cut_text_says_the_line_to_read_on_from(self, tmp_path, monkeypatch):
        path = tmp_path / "notes.txt"
        path.write_text("\n".join(f"line {i} of the notes" for i in range(1, 101)))
        resolved = self._resolved(path, monkeypatch)
        body = resolved.shell_block
        assert TRUNCATION_MARKER in body
        last = [line for line in body.splitlines() if line.startswith("line ")][-1]
        number = int(last.split()[1])
        assert (
            f'[100 lines in all. Read on with bash: doc "/erudi/attachments/notes.txt" {number}-]'
            in body
        )

    def test_a_pdf_says_the_page(self, tmp_path, monkeypatch):
        pages = [ExtractedPage(n, f"page {n} " + "word " * 20) for n in range(1, 6)]
        document = ExtractedDocument("\n\n".join(p.text for p in pages), "active", pages=pages)
        monkeypatch.setattr(attachment_utils.DocumentReader, "read", lambda _self, _path: document)
        path = tmp_path / "r.pdf"
        path.write_bytes(b"%PDF")
        resolved = self._resolved(path, monkeypatch, budget=70)
        assert (
            '[5 pages in all. Read on with bash: doc "/erudi/attachments/r.pdf" 3-]'
            in resolved.shell_block
        )

    def test_a_type_the_reader_does_not_know_says_where_the_file_is(self, tmp_path):
        path = tmp_path / "data.json"
        path.write_text("{}")
        resolved = resolve_attachments([str(path)], readable_in=tmp_path)
        assert '[The file itself: "/erudi/attachments/data.json"]' in resolved.shell_block
        assert "/erudi" not in resolved.block

    def test_without_the_shell_the_block_is_the_same_as_ever(self, tmp_path, monkeypatch):
        path = tmp_path / "notes.txt"
        path.write_text("word " * 500)
        with_folder = self._resolved(path, monkeypatch)
        plain = resolve_attachments([str(path)])
        assert with_folder.block == plain.block
        assert "/erudi" not in plain.shell_block

    def test_a_text_that_fits_adds_nothing(self, tmp_path):
        path = tmp_path / "notes.txt"
        path.write_text("short")
        resolved = resolve_attachments([str(path)], readable_in=tmp_path)
        assert resolved.shell_block == resolved.block

    def test_one_line_is_said_in_the_singular(self, tmp_path, monkeypatch):
        path = tmp_path / "notes.txt"
        path.write_text("word " * 500)
        assert "[1 line in all." in self._resolved(path, monkeypatch).shell_block

    def test_a_folder_of_cut_files_adds_a_bounded_number_of_lines(self, tmp_path, monkeypatch):
        monkeypatch.setattr(attachment_utils, "ATTACHMENT_TOKEN_BUDGET", 60)
        for i in range(attachment_utils.MAX_ATTACHMENT_FILES):
            (tmp_path / f"{i:02}.txt").write_text("word " * 100)
        resolved = resolve_attachments([str(tmp_path)], readable_in=tmp_path)
        added = len(resolved.shell_block) - len(resolved.block)
        assert 0 < added < 1000
        assert resolved.shell_block.endswith(attachment_utils.OTHERS_WHOLE)

    def test_a_document_too_large_to_read_says_so(self, tmp_path, monkeypatch):
        monkeypatch.setattr(bounds, "MAX_TEXT_CHARS", 10)
        path = tmp_path / "a.csv"
        path.write_text("a,b\n" * 50)
        resolved = resolve_attachments([str(path)])
        assert [issue.reason for issue in resolved.issues] == ["too_large"]
