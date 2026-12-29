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
    return [r for r in rows if r.catalog_facts]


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
            row.catalog_facts,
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
        return None
    arch = fields.get("general.architecture")
    count = fields.get(f"{arch}.expert_count") if isinstance(arch, str) else None
    return isinstance(count, int) and not isinstance(count, bool) and count > 1


def backfill_local_catalog_facts(db: Session) -> int:
    """Give catalog facts to installed rows that have none: a model downloaded
    before the facts existed, or by link. The catalog row of the same base
    repository lends its facts; else, for a model of a retained family, the
    architecture is read from the weights on disk. Returns the rows written.
    Never raises: a row it cannot complete keeps no facts (its Update state
    then reads ``none`` until a catalog row of its base repository exists)."""
    try:
        rows = [r for r in db.query(Llm).filter(Llm.local == 1).all() if not r.catalog_facts]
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
            if not repo or derive_lineage(repo).family is None:
                continue
            facts = catalog.get(repo)
            if facts is None:
                moe = moe_from_local_artifact(Path(row.link)) if row.link else None
                if moe is None:
                    continue
                facts = {"base_repo": repo, "moe": moe}
            row.catalog_facts = dict(facts)
            written += 1
        except Exception as e:
            logger.warning(f"Catalog facts backfill skipped for LLM {getattr(row, 'id', '?')}: {e}")
    if written:
        db.commit()
    logger.info(f"Catalog facts backfill: {written} installed model(s) completed")
    return written
