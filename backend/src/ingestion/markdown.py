"""Markdown rendering helpers shared by the Tier-0 extractors."""

from __future__ import annotations

from src.ingestion.bounds import CELL_CHARS, TextBudget


def rows_to_markdown_table(rows: list[list[str]]) -> str:
    """Render rows as a GitHub-style Markdown table (first row = header).

    Cells are flattened (newlines → spaces) and pipes escaped so the table
    survives the Markdown-header chunking pass intact. Raises
    ``DocumentTooLargeException`` for a table past ``bounds.MAX_TEXT_CHARS``.
    """
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    # Every row is as wide as the widest: measured before any is written.
    budget = TextBudget()
    budget.take(CELL_CHARS * width * (len(rows) + 1))
    for row in rows:
        budget.take(sum(len(str(cell)) for cell in row))

    def fmt(row: list[str]) -> str:
        cells = [str(cell).replace("|", "\\|").replace("\n", " ").strip() for cell in row]
        cells += [""] * (width - len(cells))
        return "| " + " | ".join(cells) + " |"

    header, *body = rows
    lines = [fmt(header), "| " + " | ".join(["---"] * width) + " |"]
    lines += [fmt(row) for row in body]
    return "\n".join(lines)
