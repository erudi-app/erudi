"""The Update state of installed models (``GET /llms/local``).

The rule itself is ``src.database.catalog_facts.update_target``, pure. This
module feeds it from the database: the installed rows, the catalog base rows
of the active engine format (a release with no build in that format is no
catalog row, so it is never a target), the computer's recommended model-size
window, and the user's default reasoning effort for the tie-break.

An installed row is known by the repository its ``Model ID:`` metadata line
names: the base repository for a catalog download, the fetched repository for
a by-link download (so a community quant or fine-tune is outside the families).
Its architecture comes from its own ``catalog_facts`` (copied from the catalog
row at download), else from the catalog row of the same base repository, else
from what ``backfill_local_catalog_facts`` read in its weights at startup.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from sqlalchemy.orm import Session

from src.core.logging import logger
from src.database.catalog_facts import (
    STATE_AVAILABLE,
    STATE_NO_FIT,
    STATE_NONE,
    Candidate,
    candidate_from_facts,
    derive_lineage,
    fits_window,
    moe_from_config,
    prefer_thinking_for,
    update_target,
)
from src.entities.HardwareProfile import HardwareProfile
from src.entities.Llm import Llm
from src.entities.UserSettings import UserSettings
from src.utils.hf_model_metadata import published_at_from_metadata


def model_id_of(llm: Any) -> Optional[str]:
    """The repository the ``Model ID:`` line of a row's metadata names."""
    for line in (getattr(llm, "model_metadata", None) or "").split("\n"):
        key, sep, value = line.partition(":")
        if sep and key.strip().lower() == "model id" and value.strip():
            return value.strip()
    return None


def _catalog_base_rows(db: Session) -> List[Llm]:
    """The catalog base rows that carry facts. Filtered here rather than in
    SQL: a JSON column set to ``None`` holds a JSON ``null``, not SQL NULL."""
    rows = db.query(Llm).filter(Llm.local == 0, Llm.is_base.is_(True)).all()
    return [r for r in rows if isinstance(r.catalog_facts, dict) and r.catalog_facts]


def _catalog_candidates(rows: Iterable[Llm]) -> List[Candidate]:
    out = []
    for row in rows:
        c = candidate_from_facts(
            row.catalog_facts,
            llm_id=row.id,
            name=row.name,
            param_size=row.param_size,
            artifact_size_bytes=row.artifact_size_bytes,
        )
        if c is not None:
            out.append(c)
    return out


def _recommended_max(db: Session) -> Optional[float]:
    profile = db.query(HardwareProfile).first()
    if profile is None:
        return None
    from src.domains.hardware.services import recommended_param_range

    return recommended_param_range(profile)[1]


def _none() -> Dict[str, Any]:
    return {"state": STATE_NONE, "target": None}


def update_states(db: Session, installed: List[Llm]) -> Dict[int, Dict[str, Any]]:
    """``compute_updates``, degraded: the installed list is read by every page,
    so a failure of the Update rule reads ``none`` for every row (one WARNING)
    rather than failing the list."""
    try:
        return compute_updates(db, installed)
    except Exception as e:
        logger.warning(
            f"Update states unavailable, every installed model reads none: {e}", exc_info=True
        )
        return {row.id: _none() for row in installed}


def compute_updates(db: Session, installed: List[Llm]) -> Dict[int, Dict[str, Any]]:
    """``{installed row id: UpdateStatusResponse payload}`` for ``installed``."""
    catalog = _catalog_candidates(_catalog_base_rows(db))
    by_base = {c.base_repo: c for c in catalog}
    installed_by_base: Dict[str, int] = {}
    for row in installed:
        repo = model_id_of(row)
        if repo and not row.is_attached_to_kb:
            installed_by_base.setdefault(repo, row.id)

    recommended_max = _recommended_max(db)
    settings = db.query(UserSettings).first()
    prefer_thinking = prefer_thinking_for(getattr(settings, "default_reasoning_effort", None))

    def fits(c: Candidate) -> bool:
        return recommended_max is not None and fits_window(c, recommended_max)

    out: Dict[int, Dict[str, Any]] = {}
    for row in installed:
        repo = model_id_of(row)
        # A KB assistant runs its base's weights: the base carries the Update.
        if row.is_attached_to_kb or not repo or derive_lineage(repo).family is None:
            out[row.id] = _none()
            continue
        own = candidate_from_facts(
            row.catalog_facts if isinstance(row.catalog_facts, dict) else None,
            base_repo=repo,
            param_size=row.param_size,
            artifact_size_bytes=row.artifact_size_bytes,
        )
        catalog_twin = by_base.get(repo)
        moe = own.moe if own.moe is not None else getattr(catalog_twin, "moe", None)
        me = Candidate(
            base_repo=repo,
            moe=moe,
            params_total_b=own.params_total_b or getattr(catalog_twin, "params_total_b", None),
            param_size=row.param_size,
            artifact_size_bytes=row.artifact_size_bytes,
            release_date=own.release_date
            or getattr(catalog_twin, "release_date", None)
            or published_at_from_metadata(row.model_metadata),
        )
        verdict = update_target(me, catalog, fits, prefer_thinking)
        if verdict.state == STATE_NO_FIT and recommended_max is None:
            # Nothing was judged against this computer: say nothing.
            out[row.id] = _none()
            continue
        payload: Dict[str, Any] = {"state": verdict.state, "target": None}
        if verdict.state == STATE_AVAILABLE and verdict.target is not None:
            t = verdict.target
            payload["target"] = {
                "llm_id": t.llm_id,
                "name": t.name,
                "base_repo": t.base_repo,
                "release_date": t.release_date,
                "artifact_size_bytes": t.artifact_size_bytes,
                "params_b": t.compare_size(),
                "installed_llm_id": installed_by_base.get(t.base_repo),
            }
        out[row.id] = payload
    return out


# ============ Startup backfill ============


def moe_from_local_artifact(path: Path) -> Optional[bool]:
    """The architecture an installed model's weights declare: its
    ``config.json`` (an MLX folder), else the expert count in the header of its
    GGUF file. ``None`` when neither can be read."""
    path = Path(path)
    if not path.is_dir():
        return None
    config_path = path / "config.json"
    if config_path.is_file():
        try:
            return moe_from_config(json.loads(config_path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            # An unreadable config is an unknown architecture, which the
            # caller reports by leaving the row's architecture unknown.
            return None
    from src.domains.llms.services import pick_best_gguf
    from src.engines.gguf_header import read_header

    names = [p.name for p in path.iterdir() if p.suffix.lower() == ".gguf"]
    chosen = pick_best_gguf(names, log=False) if names else None
    if not chosen:
        return None
    try:
        fields = read_header(path / chosen).fields
    except (OSError, ValueError):
        # Same: a header this reader refuses leaves the architecture unknown.
        return None
    arch = fields.get("general.architecture")
    count = fields.get(f"{arch}.expert_count") if isinstance(arch, str) else None
    return isinstance(count, int) and not isinstance(count, bool) and count > 1


def _needs_backfill(row: Llm) -> bool:
    facts = row.catalog_facts
    return not isinstance(facts, dict) or not facts or facts.get("moe") is None


def backfill_local_catalog_facts(db: Session) -> int:
    """Complete the catalog facts of installed rows of a retained family that
    lack them or lack the architecture: a model downloaded before the facts
    existed or by link, or whose catalog row could not read its base's config
    (a gated base behind a GGUF quant). The catalog row of the same base
    repository lends its facts when it knows the architecture; else the
    weights on disk tell it, else a name that states experts (``-A3B``).
    Returns the rows written. Never raises: a row it cannot complete keeps
    what it had, and its Update state reads ``none`` while newer releases
    exist."""
    try:
        rows = [r for r in db.query(Llm).filter(Llm.local == 1).all() if _needs_backfill(r)]
        if not rows:
            return 0
        catalog = {
            c.catalog_facts.get("base_repo"): c.catalog_facts for c in _catalog_base_rows(db)
        }
    except Exception as e:
        logger.warning(f"Catalog facts backfill skipped (query failed): {e}")
        return 0
    written = 0
    for row in rows:
        try:
            repo = model_id_of(row)
            lineage = derive_lineage(repo) if repo else None
            if lineage is None or lineage.family is None:
                continue
            own = row.catalog_facts if isinstance(row.catalog_facts, dict) else {}
            facts = catalog.get(repo)
            if facts is not None and facts.get("moe") is not None:
                row.catalog_facts = {**own, **facts}
                written += 1
                continue
            moe = moe_from_local_artifact(Path(row.link)) if row.link else None
            if moe is None and lineage.moe_in_name:
                moe = True
            if moe is None:
                continue
            row.catalog_facts = {**own, **(facts or {}), "base_repo": repo, "moe": moe}
            written += 1
        except Exception as e:
            logger.warning(f"Catalog facts backfill skipped for LLM {getattr(row, 'id', '?')}: {e}")
    try:
        if written:
            db.commit()
    except Exception as e:
        db.rollback()
        logger.warning(f"Catalog facts backfill not saved: {e}")
        return 0
    logger.info(f"Catalog facts backfill: {written} installed model(s) completed")
    return written
