"""The Update state of installed models (``GET /llms/local``).

The rule itself is ``src.database.catalog_facts.update_target``, pure. This
module feeds it from the database: the installed rows, the catalog base rows
of the active engine format (a release with no build in that format is no
catalog row, so it is never a target), the computer's recommended model-size
window, and the user's default reasoning effort for the tie-break.

An installed row is known by the base repository of its own ``catalog_facts``
(copied from the catalog row at download, by id or by link to a catalog
row's repository), else by the repository its ``Model ID:`` metadata line
names: the base repository for a catalog download, the fetched repository for
a by-link download (so a community quant or fine-tune is outside the
families). Its architecture and image input come from its own facts, else
from the catalog row of the same base repository, else, for the architecture,
from what ``backfill_local_catalog_facts`` read in its weights at startup, and
for image input from its files (``detect_supports_vision``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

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
from src.domains.llms.repository import detect_supports_vision
from src.entities.HardwareProfile import HardwareProfile
from src.entities.Llm import Llm
from src.entities.UserSettings import UserSettings
from src.utils.hf_model_metadata import published_at_from_metadata

# The version of the weights reader (``moe_from_local_artifact``). A row whose
# architecture the reader could not tell records the version that tried, and
# the startup backfill tries it again only with a newer reader.
ARCHITECTURE_READER_VERSION = 1


def model_id_of(llm: Any) -> Optional[str]:
    """The repository the ``Model ID:`` line of a row's metadata names."""
    for line in (getattr(llm, "model_metadata", None) or "").split("\n"):
        key, sep, value = line.partition(":")
        if sep and key.strip().lower() == "model id" and value.strip():
            return value.strip()
    return None


def _facts(llm: Any) -> Dict[str, Any]:
    facts = getattr(llm, "catalog_facts", None)
    return facts if isinstance(facts, dict) else {}


def identity_of(llm: Any) -> Optional[str]:
    """The base repository an installed row stands for (see the module docstring)."""
    return _facts(llm).get("base_repo") or model_id_of(llm)


def _catalog_candidates(db: Session) -> List[Candidate]:
    """The catalog base rows that carry facts, read column by column (the
    rule needs five). Filtered here rather than in SQL: a JSON column set to
    ``None`` holds a JSON ``null``, not SQL NULL."""
    rows = (
        db.query(Llm.id, Llm.name, Llm.param_size, Llm.artifact_size_bytes, Llm.catalog_facts)
        .filter(Llm.local == 0, Llm.is_base.is_(True))
        .all()
    )
    out = []
    for llm_id, name, param_size, artifact_size_bytes, facts in rows:
        if not isinstance(facts, dict) or not facts:
            continue
        c = candidate_from_facts(
            facts,
            llm_id=llm_id,
            name=name,
            param_size=param_size,
            artifact_size_bytes=artifact_size_bytes,
        )
        if c is not None:
            out.append(c)
    return out


def catalog_facts_for_link(db: Session, link: str) -> Optional[Dict[str, Any]]:
    """The facts of the catalog base row whose repository is ``link`` (a
    by-link download of a catalog row's quant), or None."""
    row = (
        db.query(Llm.catalog_facts)
        .filter(Llm.local == 0, Llm.is_base.is_(True), Llm.link == link)
        .first()
    )
    facts = row[0] if row else None
    return dict(facts) if isinstance(facts, dict) and facts else None


def _recommended_max(db: Session) -> Optional[float]:
    profile = db.query(HardwareProfile).first()
    if profile is None:
        return None
    from src.domains.hardware.services import recommended_param_range

    return recommended_param_range(profile)[1]


def _none() -> Dict[str, Any]:
    return {"state": STATE_NONE, "target": None}


_degradation_logged = False


def update_states(db: Session, installed: List[Llm]) -> Dict[int, Dict[str, Any]]:
    """``compute_updates``, degraded: the installed list is read by every page,
    so a failure of the Update rule reads ``none`` for every row rather than
    failing the list. Logged once per process (WARNING), not per request."""
    global _degradation_logged
    try:
        return compute_updates(db, installed)
    except Exception as e:
        if not _degradation_logged:
            _degradation_logged = True
            logger.warning(
                f"Update states unavailable, every installed model reads none: {e}",
                exc_info=True,
            )
        return {row.id: _none() for row in installed}


def compute_updates(db: Session, installed: List[Llm]) -> Dict[int, Dict[str, Any]]:
    """``{installed row id: UpdateStatusResponse payload}`` for ``installed``."""
    catalog = _catalog_candidates(db)
    by_base = {c.base_repo: c for c in catalog}
    installed_links: Dict[Optional[str], List[Optional[str]]] = {}
    for row in installed:
        if not row.is_attached_to_kb:
            installed_links.setdefault(identity_of(row), []).append(row.link)

    recommended_max = _recommended_max(db)
    settings = db.query(UserSettings).first()
    prefer_thinking = prefer_thinking_for(getattr(settings, "default_reasoning_effort", None))

    def fits(c: Candidate) -> bool:
        return recommended_max is not None and fits_window(c, recommended_max)

    out: Dict[int, Dict[str, Any]] = {}
    for row in installed:
        repo = identity_of(row)
        # A KB assistant runs its base's weights: the base carries the Update.
        if row.is_attached_to_kb or not repo or derive_lineage(repo).family is None:
            out[row.id] = _none()
            continue
        own = _facts(row)
        twin = by_base.get(repo)

        def known(key: str, twin_value: Any) -> Any:
            return own.get(key) if own.get(key) is not None else twin_value

        multimodal = known("multimodal", getattr(twin, "multimodal", None))
        if multimodal is None:
            # Neither catalog row says: the files do, so an update never
            # takes image input away from a model that has it.
            multimodal = detect_supports_vision(row.link)

        me = Candidate(
            base_repo=repo,
            moe=known("moe", getattr(twin, "moe", None)),
            params_total_b=known("params_total_b", getattr(twin, "params_total_b", None)),
            param_size=row.param_size,
            artifact_size_bytes=row.artifact_size_bytes,
            multimodal=multimodal,
            release_date=known("release_date", getattr(twin, "release_date", None))
            or published_at_from_metadata(row.model_metadata),
        )
        verdict = update_target(me, catalog, fits, prefer_thinking)
        if verdict.state == STATE_NO_FIT and recommended_max is None:
            # Nothing was judged against this computer: say nothing.
            out[row.id] = _none()
            continue
        t = verdict.target
        if t is not None and any(
            link and Path(link).exists() for link in installed_links.get(t.base_repo, ())
        ):
            # The user already has the newer release, weights included: nothing to offer.
            out[row.id] = _none()
            continue
        payload: Dict[str, Any] = {"state": verdict.state, "target": None}
        if verdict.state == STATE_AVAILABLE and t is not None:
            payload["target"] = {
                "llm_id": t.llm_id,
                "name": t.name,
                "base_repo": t.base_repo,
                "release_date": t.release_date,
                "artifact_size_bytes": t.artifact_size_bytes,
                "params_b": t.compare_size(),
            }
        out[row.id] = payload
    return out


# ============ Startup backfill ============


def moe_from_local_artifact(path: Path) -> Optional[bool]:
    """The architecture an installed model's weights declare: its
    ``config.json`` (an MLX folder), else the expert count in the header of the
    GGUF file the engine loads (``pick_model_gguf``: the first part of a
    split, whose header carries the model's keys). ``None`` when neither can be
    read, including a header that names no architecture."""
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
    from src.engines.gguf_files import pick_model_gguf
    from src.engines.gguf_header import read_header

    chosen = pick_model_gguf(g.relative_to(path).as_posix() for g in path.rglob("*.gguf"))
    if not chosen:
        return None
    try:
        fields = read_header(path / chosen).fields
    except (OSError, ValueError):
        # Same: a header this reader refuses leaves the architecture unknown.
        return None
    arch = fields.get("general.architecture")
    if not isinstance(arch, str):
        return None
    count = fields.get(f"{arch}.expert_count")
    return isinstance(count, int) and not isinstance(count, bool) and count > 1


def _needs_backfill(row: Llm) -> bool:
    """A row of a retained family whose architecture is unknown, and that no
    reader of this version has tried yet."""
    facts = _facts(row)
    repo = identity_of(row)
    if not repo or derive_lineage(repo).family is None or facts.get("moe") is not None:
        return False
    return (facts.get("architecture_read_by") or 0) < ARCHITECTURE_READER_VERSION


def backfill_local_catalog_facts(db: Session) -> int:
    """Complete the catalog facts of installed rows of a retained family whose
    architecture is unknown: a model downloaded before the facts existed, or
    whose catalog row could not read its base's config (a gated base behind a
    GGUF quant). The catalog row of the same base repository lends its facts
    when it knows the architecture; else the weights on disk tell it; else a
    name that states experts (``-A3B``) does. A row none of them can tell
    records the reader version that tried, so the next starts do not read its
    weights again. A weights reading that contradicts the name (dense weights,
    a name that states experts) stays unknown.

    Returns the rows written. Never raises: a failed query or save is rolled
    back so the startup steps after it keep a usable session (one WARNING)."""
    try:
        rows = [r for r in db.query(Llm).filter(Llm.local == 1).all() if _needs_backfill(r)]
        if not rows:
            return 0
        catalog = {c.base_repo: c for c in _catalog_candidates(db)}
    except Exception as e:
        db.rollback()
        logger.warning(f"Catalog facts backfill skipped (query failed): {e}")
        return 0
    completed = 0
    for row in rows:
        try:
            repo = identity_of(row)
            lineage = derive_lineage(repo)
            own = _facts(row)
            twin = catalog.get(repo)
            if twin is not None and twin.moe is not None:
                lent = {
                    "base_repo": repo,
                    "moe": twin.moe,
                    "params_total_b": twin.params_total_b,
                    "multimodal": twin.multimodal,
                    "release_date": twin.release_date,
                }
                row.catalog_facts = {**own, **{k: v for k, v in lent.items() if v is not None}}
                completed += 1
                continue
            moe = moe_from_local_artifact(Path(row.link)) if row.link else None
            if moe is False and lineage.moe_in_name:
                moe = None  # the weights and the name disagree: unknown
            elif moe is None and lineage.moe_in_name:
                moe = True
            if moe is None:
                row.catalog_facts = {
                    **own,
                    "base_repo": repo,
                    "architecture_read_by": ARCHITECTURE_READER_VERSION,
                }
                continue
            row.catalog_facts = {**own, "base_repo": repo, "moe": moe}
            completed += 1
        except Exception as e:
            logger.warning(f"Catalog facts backfill skipped for LLM {getattr(row, 'id', '?')}: {e}")
    try:
        db.commit()
    except Exception as e:
        db.rollback()
        logger.warning(f"Catalog facts backfill not saved: {e}")
        return 0
    if completed:
        logger.info(f"Catalog facts backfill: {completed} installed model(s) completed")
    return completed
