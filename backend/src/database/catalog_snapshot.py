"""Build-time catalog snapshot (#112).

The remote catalog — which engine-format quant exists for each foundation model —
is identical for every user on a given engine, yet the runtime resync re-derives it
by hammering the anonymous HF API on each boot (hundreds of calls, minutes). Instead
we resolve it ONCE at build/release time and ship it as JSON per engine format; first
boot loads it instantly with zero HF calls, and the runtime resync becomes an optional
background refresh.

  generate_snapshot()         build (via Database_Seeder.build_fresh_catalog), rank
                              (src.database.catalog_ranking), guard, dump JSON
  load_catalog_snapshot(tag)  read the shipped JSON (first boot)
  rerank_snapshot(tag)        rank the snapshot on disk again, its rows unchanged
  dict_to_llm(entry)          rebuild a detached local=0 Llm row from a snapshot entry

CLI (run at build time, once per engine format):
  python -m src.database.catalog_snapshot              # active engine (mlx on mac)
  ERUDI_FORCE_CPU=1 python -m src.database.catalog_snapshot   # gguf
  python -m src.database.catalog_snapshot --ranking-only mlx   # or gguf: rank again only
  ... --accept-regression "why"   publish a ranking its guard blocks, once
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

from src.core import config
from src.core.logging import logger
from src.entities.Llm import Llm

if TYPE_CHECKING:
    from src.database.catalog_ranking import RankingRun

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


class RankingGuardBlocked(RuntimeError):
    """The ranking regressed against the bundled snapshot: nothing is written."""


def _read_entries(path: Path) -> List[Dict[str, Any]]:
    """The entries of the snapshot on disk; raises ``ValueError`` when it is not one."""
    with open(path, "r", encoding="utf-8") as f:
        entries = json.load(f)
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError("not a list of catalog entries")
    return entries


def _check_ranking(
    path: Path, base_facts: List[Dict[str, Any]], run: "RankingRun", accept: Optional[str]
) -> None:
    """Hold the run to the snapshot on disk, the previous run, and log its summary. Raises
    ``RankingGuardBlocked`` on a regression no ``accept`` reason lifts."""
    from src.database.catalog_ranking import GuardVerdict, guard

    try:
        previous = _read_entries(path) if path.exists() else []
    except (OSError, ValueError) as e:
        # Nothing to compare with is not "no previous ranking": the guard would be off.
        run.guard = GuardVerdict(True, [f"the previous snapshot {path.name} is unreadable: {e}"])
    else:
        run.guard = guard(
            [e["catalog_facts"] for e in previous if e.get("is_base") and e.get("catalog_facts")],
            base_facts,
        )
    if accept is not None:
        run.guard.accept(accept)
    for line in run.summary_lines():
        logger.info(_ascii(line))
    if run.guard.blocked:
        raise RankingGuardBlocked(
            f"The ranking regressed against {path.name}, which is left as it was: "
            + "; ".join(run.guard.reasons)
        )
    if run.guard.accepted is not None:
        logger.warning(f"Ranking regression accepted: {_ascii(run.guard.accepted)}")


def _ascii(text: str) -> str:
    return text.encode("ascii", "backslashreplace").decode("ascii")


def _write_entries(path: Path, entries: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=1)


def generate_snapshot(accept_regression: Optional[str] = None) -> Path:
    """Resolve the full remote catalog for the ACTIVE engine and write its snapshot
    JSON. The engine's FORMAT_TAG drives both the resolution and the filename, so run
    this once per engine (mlx natively on mac, gguf via ERUDI_FORCE_CPU=1).

    The base rows of the retained families are ranked (``catalog_ranking``) and the
    ranking is compared with the snapshot on disk, the previous run: on a regression
    ``RankingGuardBlocked`` is raised and the snapshot on disk stays as it was, unless
    ``accept_regression`` gives the maintainer's reason to publish it."""
    from src.database.catalog_ranking import HubCardSource, rank_catalog
    from src.database.seed import Database_Seeder, Model_Seeder

    tag = getattr(config.LLM_Engine, "FORMAT_TAG", None)
    if not tag:
        raise RuntimeError("No engine FORMAT_TAG available — select an engine first")

    seeder = Database_Seeder()
    model_seeder = Model_Seeder(db=None, hf_api=config.get_hf_api(), offline_mode=False)
    base, derived = seeder.build_fresh_catalog(model_seeder)
    path = snapshot_path(tag)
    run = rank_catalog(base, HubCardSource(config.anonymous_hf_api()))
    base_facts = [m.catalog_facts for m in base if isinstance(m.catalog_facts, dict)]
    _check_ranking(path, base_facts, run, accept_regression)
    entries = [llm_to_dict(m) for m in (base + derived)]
    _write_entries(path, entries)
    logger.info(
        f"Wrote {len(entries)} catalog entries ({len(base)} base + {len(derived)} derived) to {path}"
    )
    return path


def rerank_snapshot(tag: str, accept_regression: Optional[str] = None) -> Path:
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
    _check_ranking(path, [r.catalog_facts for r in rows if r.catalog_facts], run, accept_regression)
    ranked = iter(rows)
    for entry in entries:
        if entry.get("is_base"):
            entry["catalog_facts"] = next(ranked).catalog_facts
    _write_entries(path, entries)
    logger.info(f"Ranked the {len(rows)} base rows of {path} again")
    return path


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Build the bundled catalog snapshot.")
    parser.add_argument(
        "--accept-regression",
        metavar="REASON",
        help="publish although the ranking guard blocks, for this run only; the reason is "
        "logged and written in the run summary",
    )
    parser.add_argument(
        "--ranking-only",
        choices=("mlx", "gguf"),
        help="read the cards and rank again over that format's snapshot, without rebuilding "
        "the catalog",
    )
    args = parser.parse_args(argv)
    if args.accept_regression is not None and not args.accept_regression.strip():
        parser.error("--accept-regression needs a reason")
    if args.ranking_only:
        print(f"snapshot: {rerank_snapshot(args.ranking_only, args.accept_regression)}")
        return
    if getattr(config, "LLM_Engine", None) is None:
        from src.engines.base_engine import BaseEngine

        config.LLM_Engine = BaseEngine.get_engine()
    path = generate_snapshot(args.accept_regression)
    print(f"snapshot: {path}")


if __name__ == "__main__":
    main()
