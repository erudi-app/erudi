"""Build-time catalog snapshot (#112).

The remote catalog — which engine-format quant exists for each foundation model —
is identical for every user on a given engine, yet the runtime resync re-derives it
by hammering the anonymous HF API on each boot (hundreds of calls, minutes). Instead
we resolve it ONCE at build/release time and ship it as JSON per engine format; the
boot loads it instantly with zero HF calls, and the published one replaces it in the
background (src.database.catalog_refresh).

  generate_snapshot(tag)      build (via Database_Seeder.build_fresh_catalog), rank
                              (src.database.catalog_ranking), guard, dump JSON
  load_catalog_snapshot(tag)  read the shipped JSON (first boot)
  rerank_snapshot(tag)        rank the snapshot on disk again, its rows unchanged
  dict_to_llm(entry)          rebuild a detached local=0 Llm row from a snapshot entry

CLI, once per engine format, either one on any OS (the build only calls the Hub):
  python -m src.database.catalog_snapshot --format mlx   # or gguf
  ... --ranking-only              rank the snapshot on disk again, without rebuilding it
  ... --accept-regression "mlx/ranked-lost: why"   lift one reason of the guard, once
  ... --summary FILE              append the run's summary to FILE, as markdown

The weekly workflow (.github/workflows/catalog-publish.yml) runs it for both formats
and publishes the result, signed (docs/dev/catalog-publication.md).
"""

import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Type

from src.core import config
from src.core.logging import logger
from src.database.catalog_guard import (
    FORMATS,
    GuardVerdict,
    Reason,
    emptied_rows,
    missing_rows,
    parse_acceptances,
)
from src.entities.Llm import Llm

if TYPE_CHECKING:
    from src.database.catalog_ranking import RankingRun
    from src.engines.base_engine import BaseEngine

# Fields persisted per entry. ``local`` is always 0 (a remote suggestion).
_SNAPSHOT_FIELDS = (
    "name",
    "link",
    "type",
    "quantized",
    "model_metadata",
    "param_size",
    "supports_tools",
    "is_base",
    "conversational",
    "category",
    "generation_hints",
    "artifact_size_bytes",
    "catalog_facts",
)


def snapshot_path(format_tag: str) -> Path:
    """Bundled path the loader resolves at runtime (ROOT_DIR/src/database/...)."""
    return config.ROOT_DIR / "src" / "database" / f"catalog_snapshot_{format_tag}.json"


def llm_to_dict(llm: Llm) -> Dict[str, Any]:
    return {field: getattr(llm, field, None) for field in _SNAPSHOT_FIELDS}


def dict_to_llm(entry: Dict[str, Any]) -> Llm:
    return Llm(
        local=0,
        name=entry["name"],
        link=entry["link"],
        type=entry.get("type"),
        quantized=entry.get("quantized", True),
        model_metadata=entry.get("model_metadata"),
        # param_size is nullable: an unmeasured size stays None (unknown), never a
        # laundered 7.0 (#201). The column allows None, so pass it through as-is.
        param_size=entry.get("param_size"),
        supports_tools=entry.get("supports_tools"),
        # Pre-#86 snapshots predate the flag → default to derived/community.
        is_base=entry.get("is_base", False),
        # Pre-#182 snapshots predate the flag → None (unknown), resolved on resync.
        conversational=entry.get("conversational"),
        # Pre-#122 snapshots carry no category (key absent or null). Keep None —
        # it is the "unclassified" sentinel the boot reconcile relies on to
        # PRESERVE the existing row's classification instead of collapsing every
        # category to "general" (#192, regression of #184). Fresh inserts still
        # land on the Llm column default / the reconcile's insert-time coalesce.
        category=entry.get("category"),
        # Pre-#388 snapshots carry no sampling facts (key absent or null). Keep
        # None -- the reconcile preserves an existing row's hints on None, the
        # same #192 rule as category -- so a stale snapshot never resets every
        # model to the fallback sampling.
        generation_hints=entry.get("generation_hints"),
        # Snapshots that predate the column carry no size (key absent or null).
        # None = unknown: the reconcile keeps an existing row's known size, and
        # the frontend keeps its estimate for a row that never had one.
        artifact_size_bytes=entry.get("artifact_size_bytes"),
        # Snapshots built before the catalog facts carry none (key absent or
        # null). None = no facts: the reconcile keeps a row's existing facts,
        # and a line no catalog row with facts lists reads the Update state
        # "none" on its installed models.
        catalog_facts=entry.get("catalog_facts"),
    )


def load_catalog_snapshot(format_tag: str) -> List[Dict[str, Any]]:
    """Read the shipped snapshot for an engine format. Returns [] if absent/broken
    (boot must never fail because the snapshot is missing)."""
    path = snapshot_path(format_tag)
    if not path.exists():
        logger.info(f"No catalog snapshot at {path}")
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(f"Loaded {len(data)} catalog entries from snapshot {path.name}")
        return data
    except Exception as e:
        logger.warning(f"Failed to read catalog snapshot {path}: {e}")
        return []


class CatalogGuardBlocked(RuntimeError):
    """The catalog regressed against the snapshot on disk: nothing is written."""


def _read_entries(path: Path) -> List[Dict[str, Any]]:
    """The entries of the snapshot on disk; raises ``ValueError`` when it is not one."""
    with open(path, "r", encoding="utf-8") as f:
        entries = json.load(f)
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError("not a list of catalog entries")
    return entries


def summary_markdown(tag: str, lines: Sequence[str]) -> str:
    """The run's summary as markdown. Its lines quote names read from third-party cards:
    they stay in a code block, whose fence is longer than any run of backticks in them."""
    longest = max((len(m) for line in lines for m in re.findall(r"`+", line)), default=0)
    fence = "`" * max(3, longest + 1)
    return "\n".join([f"### Catalog ranking ({tag})", "", fence, *lines, fence, ""])


def _base_facts(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [e["catalog_facts"] for e in entries if e.get("is_base") and e.get("catalog_facts")]


def _check_run(
    tag: str,
    entries: List[Dict[str, Any]],
    run: "RankingRun",
    accept: Optional[Mapping[str, str]],
    summary: Optional[Path],
) -> None:
    """Hold the run to the snapshot on disk, the previous run, then log its summary and
    append it to ``summary``. Raises ``CatalogGuardBlocked`` on a regression whose code
    ``accept`` does not name."""
    from src.database.catalog_ranking import guard

    path = snapshot_path(tag)
    try:
        previous = _read_entries(path) if path.exists() else []
    except (OSError, ValueError) as e:
        # Nothing to compare with is not "no previous ranking": the guard would be off.
        text = f"the previous snapshot {path.name} is unreadable: {e}"
        run.guard = GuardVerdict([Reason("unreadable-reference", text)])
    else:
        run.guard = guard(_base_facts(previous), _base_facts(entries))
        run.guard.reasons += missing_rows(previous, entries) + emptied_rows(previous, entries)
    run.guard.accept(accept or {})
    lines = run.summary_lines()
    for line in lines:
        logger.info(_ascii(line))
    if summary is not None:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(summary_markdown(tag, lines))
    if run.guard.blocked:
        raise CatalogGuardBlocked(
            f"The catalog regressed against {path.name}, which is left as it was: "
            + "; ".join(f"[{r.code}] {r.text}" for r in run.guard.blocking)
        )
    for code, why in run.guard.accepted.items():
        logger.warning(f"Catalog regression accepted: {code}: {_ascii(why)}")


def _ascii(text: str) -> str:
    return text.encode("ascii", "backslashreplace").decode("ascii")


def _write_entries(path: Path, entries: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=1)


def _engine_of(tag: str) -> Type["BaseEngine"]:
    """The engine class whose class attributes drive the build of a format's catalog (its
    tag, its search, its known broken quants). Named, never detected: both formats are
    built on any machine, and neither class loads its runtime at import."""
    if tag == "mlx":
        from src.engines.mlx_engine import MLX_Engine

        return MLX_Engine
    if tag == "gguf":
        from src.engines.cpu_engine import CPU_Engine

        return CPU_Engine
    raise ValueError(f"Unknown catalog format: {tag}")


def generate_snapshot(
    tag: str, accept: Optional[Mapping[str, str]] = None, summary: Optional[Path] = None
) -> Path:
    """Resolve the full remote catalog of a format (``mlx`` or ``gguf``) and write its
    snapshot JSON.

    The base rows of the retained families are ranked (``catalog_ranking``) and the
    result is compared with the snapshot on disk, the previous run: on a regression of the
    ranking (``catalog_ranking.guard``), of the rows or of their content (``catalog_guard``)
    ``CatalogGuardBlocked`` is raised and the snapshot on disk stays as it was. ``accept``
    lifts the reasons whose code it names, each with the maintainer's why. ``summary`` is a
    file the run's summary is appended to, blocked or not."""
    from src.database.catalog_ranking import HubCardSource, rank_catalog
    from src.database.seed import Database_Seeder, Model_Seeder

    config.LLM_Engine = _engine_of(tag)
    seeder = Database_Seeder()
    model_seeder = Model_Seeder(db=None, hf_api=config.get_hf_api(), offline_mode=False)
    base, derived = seeder.build_fresh_catalog(model_seeder)
    path = snapshot_path(tag)
    run = rank_catalog(base, HubCardSource(config.anonymous_hf_api()))
    entries = [llm_to_dict(m) for m in (base + derived)]
    _check_run(tag, entries, run, accept, summary)
    _write_entries(path, entries)
    logger.info(
        f"Wrote {len(entries)} catalog entries ({len(base)} base + {len(derived)} derived) to {path}"
    )
    return path


def rerank_snapshot(
    tag: str, accept: Optional[Mapping[str, str]] = None, summary: Optional[Path] = None
) -> Path:
    """Read the cards and play the league again over the snapshot on disk, and write it with
    the new ``benchmarks`` and ``ranking``: after a change of the reader, the vocabulary or
    the league, without rebuilding the catalog. Its rows stay as they are, so it runs for
    either format on any computer. The guard applies as in ``generate_snapshot``."""
    from src.database.catalog_ranking import HubCardSource, rank_catalog

    path = snapshot_path(tag)
    entries = _read_entries(path)
    rows = [
        SimpleNamespace(catalog_facts=e.get("catalog_facts")) for e in entries if e.get("is_base")
    ]
    run = rank_catalog(rows, HubCardSource(config.anonymous_hf_api()))
    ranked = iter(rows)
    for entry in entries:
        if entry.get("is_base"):
            entry["catalog_facts"] = next(ranked).catalog_facts
    _check_run(tag, entries, run, accept, summary)
    _write_entries(path, entries)
    logger.info(f"Ranked the {len(rows)} base rows of {path} again")
    return path


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build the bundled catalog snapshot.")
    parser.add_argument(
        "--format", choices=FORMATS, required=True, help="the engine format to build"
    )
    parser.add_argument(
        "--accept-regression",
        metavar="FORMAT/CODE: WHY",
        help="lift the guard's reason of that code, for that format and this run only; several "
        "are separated by ';'. The codes are in the run summary, where each why is written",
    )
    parser.add_argument(
        "--ranking-only",
        action="store_true",
        help="read the cards and rank again over the format's snapshot, without rebuilding "
        "the catalog",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        metavar="FILE",
        help="append the run's summary to FILE, as markdown",
    )
    args = parser.parse_args(argv)
    accept: Dict[str, Dict[str, str]] = {}
    if args.accept_regression is not None:
        try:
            accept = parse_acceptances(args.accept_regression)
        except ValueError as e:
            parser.error(f"--accept-regression: {e}")
    build = rerank_snapshot if args.ranking_only else generate_snapshot
    print(f"snapshot: {build(args.format, accept.get(args.format), args.summary)}")


if __name__ == "__main__":
    main()
