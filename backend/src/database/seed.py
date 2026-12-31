"""Database initialization and seeding for application startup.

This module provides a clean, type-safe API for database initialization:
- Table creation via SQLAlchemy ORM
- Model seeding from HuggingFace Hub
- Job cleanup and recovery
- Hardware profiling
- Startup state initialization

Architecture:
    ┌─────────────────────────────────────────────────────────┐
    │ Database_Seeder (Facade)                                │
    │  ├─> create_tables()                                    │
    │  ├─> populate_startup_data()                            │
    │  └─> delete_all_data() [DEV ONLY]                       │
    └─────────────────────────────────────────────────────────┘
                            ↓
    ┌─────────────────────────────────────────────────────────┐
    │ Specialized Seeders                                     │
    │  ├─> Model_Seeder: Foundation publishers' models      │
    │  ├─> Job_Cleanup_Service: Jobs + orphaned models       │
    │  ├─> Hardware_Initializer: System profiling            │
    │  └─> Startup_Initializer: First-run flags              │
    └─────────────────────────────────────────────────────────┘

Example:
    Automatic startup (production)::

        from src.database.seed import Database_Seeder

        seeder = Database_Seeder()
        await seeder.create_tables()
        await seeder.populate_startup_data()

    Manual reset (development only)::

        seeder = Database_Seeder()
        await seeder.delete_all_data()  # Requires confirmation

Design Principles:
    - Single Responsibility: Each class handles one seeding concern
    - Type Safety: Full type hints, Pydantic for validation
    - Error Handling: Custom exceptions with structured logging
    - Testability: Dependency injection for all external services
    - Idempotency: Safe to run multiple times
    - Separation of Concerns: Business logic separated from I/O

Note:
    This module uses a facade pattern to provide a simple API while
    maintaining clean separation of concerns internally.
"""

import os
import re
import shutil
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional
from dataclasses import dataclass

from sqlalchemy.orm import Session

from src.core.logging import logger
from src.database.catalog_facts import (
    MIN_GB_PER_BILLION_PARAMS,
    build_catalog_facts,
    names_a_chat_model,
)
from src.database.generation_hints import (
    capture_generation_hints,
    capture_model_config,
)
from src.core import config
from src.database import core
from src.database.core import Base, SessionLocal
from src.core.exceptions import (
    DatabaseException,
    HuggingFaceAPIException,
    FileSystemException,
)

from src.utils.hf_model_metadata import (
    get_disk_size_after_quant,
    format_model_info_metadata,
    humanize_model_name,
    measure_dir_size_bytes,
    measure_dir_size_gb,
    rewrite_size_in_metadata,
)
from src.domains.hardware.repository import Hardware_Repository
from src.domains.llms.repository import dir_size_bytes, remove_tree_reporting
from src.domains.llms.update_steps import finish_updates_at_start
from src.domains.llms.updates import backfill_local_catalog_facts
from src.domains.hardware.services import Hardware_Service
from src.engines.model_resolver import resolve_quant, base_key, without_format
from src.engines.vision_capability import config_declares_vision
from src.database.catalog_classify import (
    categorize,
    is_conversational,
    is_derivative,
    is_nonchat_task,
    generates_text,
    param_size_billions,
    relation_targets,
    ships_chat_format,
    without_chat_markers,
)

from src.entities.Conversation import Conversation
from src.entities.Llm import Llm
from src.entities.Message import Message
from src.entities.DownloadJob import DownloadJobModel
from src.entities.HardwareProfile import HardwareProfile
from src.entities.KnowledgeDocument import KnowledgeDocument
from src.entities.KnowledgeBase import KnowledgeBase
from src.entities.KBJob import KBJobModel
from src.entities.StartupVariables import StartupVariables

if TYPE_CHECKING:
    from src.database.catalog_store import Catalog


def load_base_models_fallback() -> List[Dict[str, Any]]:
    """Load base models from embedded JSON fallback file.

    Used when offline or HuggingFace API is unavailable. Provides minimal
    model metadata to allow app functionality without internet.

    Returns:
        List[Dict]: List of base model configurations from JSON file.

    Raises:
        FileSystemException: If fallback JSON file is missing or corrupted.

    Note:
        JSON file located at: src/database/base_models_fallback.json
        Contains 7 curated base models with essential metadata.

    Example:
        >>> models = load_base_models_fallback()
        >>> first = models[0]
        >>> print(first.get("name"))  # Gemma-1B
    """
    fallback_path = config.ROOT_DIR / "src" / "database" / "base_models_fallback.json"

    try:
        with open(fallback_path, "r") as f:
            models = json.load(f)

        logger.info(f"Loaded {len(models)} base models from offline fallback")
        return models

    except FileNotFoundError:
        raise FileSystemException(
            f"Base models fallback file not found: {fallback_path}", trace="FileNotFoundError"
        )
    except json.JSONDecodeError as e:
        raise FileSystemException(f"Failed to parse base models fallback JSON: {e}", trace=str(e))


def _safetensors_total(model_info) -> Optional[int]:
    """Extract the total parameter count from a ModelInfo's safetensors field.

    HF returns it either as an object with a ``.total`` attribute or a plain dict
    ``{"total": N}`` depending on version; tolerate both and return None otherwise.
    """
    st = getattr(model_info, "safetensors", None)
    if st is None:
        return None
    total = getattr(st, "total", None)
    if total is None and isinstance(st, dict):
        total = st.get("total")
    return int(total) if total else None


def catalog_model_name(base_id: str) -> str:
    """The displayed name of a catalog row: its model's, never ending with a format
    (``Nemotron-3-Nano-4B-BF16`` reads "Nemotron 3 Nano 4B"). The catalog holds one row per
    model, so the name stays unique; a by-link download keeps the format in its own, which
    tells two quants of one model apart in the model pickers."""
    return humanize_model_name(without_format(base_id))


# ============ Configuration Data Classes ============


@dataclass(frozen=True)
class Model_Config:
    """Configuration for a base model to seed.

    The optional fields carry the signals captured at discovery time (one
    ``list_models(expand=[...])`` call) so classification doesn't need extra HF
    round-trips: ``safetensors_total`` → real param size, ``category`` → capability
    bucket (#122).
    """

    name: str
    link: str
    model_type: str
    safetensors_total: Optional[int] = None
    category: str = "general"
    pipeline_tag: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate model configuration."""
        if not self.name or not self.link or not self.model_type:
            raise ValueError(f"Invalid model config: {self}")


# Freshness pass tuning (#305). A downloads-only ranking structurally favors old
# checkpoints (established models accumulate CI-driven downloads a recent release
# cannot match for months), so org discovery runs a second, creation-date-sorted
# pass with its own small quota and a higher downloads floor to filter noise.
FRESH_TOP_N: int = 5
FRESH_MIN_DOWNLOADS: int = 50_000
# Places of the downloads pass over the releases the pipeline listings miss: more than the
# listed passes have, because one publisher alone, Mistral, states no pipeline at all. It fills
# 15 text and 12 vision of them (2026-12-30), so a new release of its has room.
MISSED_TOP_N: int = 16
MISSED_VISION_TOP_N: int = 16
# Depth of the one listing of all an org's repositories: one page of the Hub API, past the
# 2,000-download floor of every foundation org (NVIDIA, the largest, has 336 repositories
# above it).
ALL_LISTING: int = 500


class CatalogListingError(RuntimeError):
    """A publisher's repositories could not be listed: a catalog built without them would
    lack its releases, so none is built."""


# ============ Model Seeding Service ============


class Model_Seeder:
    """Handles seeding of the foundation publishers' models from HuggingFace.

    Supports both online and offline modes:
    - Online: Fetches fresh metadata from HuggingFace API
    - Offline: Uses embedded JSON fallback with minimal metadata
    """

    def __init__(
        self,
        db: Session,
        hf_api=None,
        offline_mode: bool = False,
    ):
        """Initialize model seeder.

        Args:
            db: Active database session.
            hf_api: HuggingFace API client (None if offline).
            offline_mode: If True, skip API calls and use fallback data.
        """
        self.db = db
        self.hf_api = hf_api
        self.offline_mode = offline_mode

    @staticmethod
    def _format_tag() -> Optional[str]:
        """The active engine's artifact format (``mlx`` / ``gguf``). A seeded row
        is derived per format, so this is also the engine side every row built in
        this pass belongs to."""
        return getattr(config.LLM_Engine, "FORMAT_TAG", None)

    # Slug tokens marking a non-final / intermediate / non-LLM artifact, excluded
    # from org discovery (token-matched, so 'pt' won't hit 'gpt'). '-assistant'
    # distillates and '-qat-…-unquantized' intermediates are the #122 offenders.
    ARTIFACT_TOKENS: frozenset = frozenset(
        {
            "gguf",
            "mlx",
            "4bit",
            "8bit",
            "6bit",
            "gptq",
            "awq",
            "bnb",
            "lora",
            "adapter",
            "onnx",
            "pt",
            "pretrain",
            "draft",
            "mtp",
            "qat",
            "unquantized",
            "embedding",
            "reranker",
            "reward",
            "rm",
            "prm",
            "assistant",
            "fp8",
            "nvfp4",
            "dspark",
            "dflash",
            "dflash2",
            "dspine",
            "dspine2",
            # Not "eagle2": NVIDIA's vision models carry it.
            "eagle",
        }
    )
    # Non-chat task filtering by name (is_nonchat_task, catalog_classify) comes on
    # top of the pipeline_tag the listings ask for (#242).
    # Pipelines we draw the Base catalog from: plain text chat + (per #122) the
    # multimodal VLMs whose primary pipeline is image-text-to-text / any-to-any.
    TEXT_PIPELINES: tuple = ("text-generation",)
    VISION_PIPELINES: tuple = ("image-text-to-text", "any-to-any")
    # Those, or none stated: where an unlabelled chat release is looked for.
    CHAT_PIPELINES: tuple = (None, *TEXT_PIPELINES, *VISION_PIPELINES)

    def discover_instruct_models(
        self,
        org: str,
        model_type: str,
        top_n: int = 14,
        vision_top_n: int = 8,
        min_downloads: int = 2000,
        fresh_top_n: int = FRESH_TOP_N,
        fresh_min_downloads: int = FRESH_MIN_DOWNLOADS,
        missed_top_n: int = MISSED_TOP_N,
        missed_vision_top_n: int = MISSED_VISION_TOP_N,
    ) -> List[Model_Config]:
        """Discover an org's chat-capable models (text + multimodal) as base candidates.

        Text and vision get SEPARATE quotas (``top_n`` / ``vision_top_n``) so a busy
        text family never starves the multimodal pass — the real VLMs must reach Base
        (#122). For each relevant ``pipeline_tag`` (drops the org's CLIP / Whisper /
        BERT, and keeps VLMs out of the text bucket) it runs TWO ranked passes with
        ``expand`` so safetensors/tags/pipeline come back in ONE call each:

        - the classic top-repos-by-downloads pass (quota ``top_n``/``vision_top_n``);
        - a FRESHNESS pass sorted by creation date, newest first (#305): cumulative
          downloads structurally hide recent releases, so the newest repos get their
          own small quota (``fresh_top_n``) behind a higher downloads floor
          (``fresh_min_downloads``). Fresh candidates ADD to the downloads-ranked
          set — they never displace it.

        Then the same two passes over the releases those listings miss, with quotas of
        their own (``missed_top_n``/``missed_vision_top_n``, then ``fresh_top_n``), so they
        displace nothing: those that state no pipeline (Mistral states
        none on its open releases), and those the Hub does not tag as conversational
        (``_is_unlabelled_chat``). ONE listing of all the org's repositories, deep enough
        to reach the downloads floor, serves both passes, and carries what decides. The
        ``config.json`` of a release kept without a pipeline says whether it is text or
        vision (the build reads that file anyway).

        Every pass shares the same rejection rules — quant/merge/adapter derivatives
        (``base_model`` relation tags), intermediate artifacts, raw pretrains — and one
        dedup by normalized slug: of two repositories of one model, the row is the one
        whose name states no format, whatever the downloads. Anything without an
        engine-format quant self-corrects later (the resolver returns None).

        Raises:
            CatalogListingError: a listing failed (the client has already retried it).
        """
        rows: Dict[str, Model_Config] = {}

        def fetch(pipeline: Optional[str], sort: str, limit: int = 80, also=()) -> list:
            asked = {"pipeline_tag": pipeline} if pipeline else {}
            try:
                return list(
                    self.hf_api.list_models(
                        author=org,
                        sort=sort,
                        limit=limit,
                        expand=[
                            "safetensors",
                            "cardData",
                            "tags",
                            "pipeline_tag",
                            "gated",
                            "downloads",
                            "createdAt",
                            *also,
                        ],
                        **asked,
                    )
                )
            except Exception as e:
                raise CatalogListingError(
                    f"Could not list the models of {org} (pipeline {pipeline}, by {sort}): {e}"
                ) from e

        def take(
            repos: Iterable, floor: int, room: Dict[bool, int], pipeline: Optional[str]
        ) -> None:
            """The chat releases of a listing into ``rows`` while ``room`` (places left, by
            "is vision") has a place. ``pipeline`` is the listing's."""
            for m in repos:
                key = base_key(m.id)
                held = rows.get(key)
                if held is not None:
                    if without_format(held.link) != held.link and without_format(m.id) == m.id:
                        rows[key] = self._model_config(m, model_type, pipeline)
                    continue
                if (getattr(m, "downloads", 0) or 0) < floor or not any(room.values()):
                    continue
                found = self._model_config(m, model_type, pipeline)
                vision = found.pipeline_tag in self.VISION_PIPELINES
                if room[vision]:
                    room[vision] -= 1
                    rows[key] = found

        room = {False: top_n, True: vision_top_n}
        fresh_room = {False: fresh_top_n, True: fresh_top_n}
        for pipeline in (*self.TEXT_PIPELINES, *self.VISION_PIPELINES):
            vision = pipeline in self.VISION_PIPELINES
            if room[vision]:
                repos = filter(self._is_chat_release, fetch(pipeline, "downloads"))
                take(repos, min_downloads, room, pipeline)
            # Freshness pass (#305): newest repos first (`created_at` on the
            # installed huggingface_hub maps to the raw API's `createdAt`,
            # descending). Own quota, higher floor, same filters and dedup.
            if fresh_room[vision]:
                repos = filter(self._is_chat_release, fetch(pipeline, "created_at"))
                take(repos, fresh_min_downloads, fresh_room, pipeline)

        listed = fetch(None, "downloads", ALL_LISTING, also=("config", "siblings"))
        pretrains = {
            stem for m in listed if (stem := without_chat_markers(key := base_key(m.id))) != key
        }
        missed = [
            m
            for m in listed
            if (self._is_chat_release(m) and getattr(m, "pipeline_tag", None) is None)
            or self._is_unlabelled_chat(m, pretrains)
        ]
        take(missed, min_downloads, {False: missed_top_n, True: missed_vision_top_n}, None)
        oldest = datetime.min.replace(tzinfo=timezone.utc)
        missed.sort(key=lambda m: m.created_at or oldest, reverse=True)
        take(missed, fresh_min_downloads, {False: fresh_top_n, True: fresh_top_n}, None)
        return list(rows.values())

    def _is_release(self, m) -> bool:
        """Whether a listed repository is a model of its own: no quant, draft, task model
        or build of another one."""
        name = m.id.split("/")[-1]
        if set(re.split(r"[-_.]", name.lower())) & self.ARTIFACT_TOKENS:
            return False
        return not is_nonchat_task(name) and not is_derivative(m.id, getattr(m, "tags", None))

    def _is_chat_release(self, m) -> bool:
        """Whether a listed repository is a release the Hub, or its name, says is a chat
        model (#182). Raw pretrains (Llama-3.2-1B) are reachable only via HF search."""
        return self._is_release(m) and is_conversational(
            getattr(m, "tags", None), m.id.split("/")[-1]
        )

    def _is_unlabelled_chat(self, m, pretrains: set) -> bool:
        """Whether a release neither the Hub nor its name calls a chat model is one
        (DeepSeek V3.2, Mistral Small 4). Nothing may say it is a pretrain: its name, or a
        chat sibling (``pretrains``: the org's normalized names, less a chat marker). It is
        named as a chat model and no prover, finetunes no other publisher's model, generates
        text, and ships the format of a conversation."""
        if getattr(m, "pipeline_tag", None) not in self.CHAT_PIPELINES or not self._is_release(m):
            return False
        name, model_config = m.id.split("/")[-1], getattr(m, "config", None)
        if is_conversational(getattr(m, "tags", None), name):
            return False
        org = m.id.partition("/")[0].lower()
        finetuned = relation_targets(getattr(m, "tags", None)).get("finetune", [])
        if any(parent.partition("/")[0].lower() != org for parent in finetuned):
            return False
        if "prover" in re.split(r"[-_.]", name.lower()):
            return False
        files = [f.rfilename for f in getattr(m, "siblings", None) or []]
        return (
            base_key(m.id) not in pretrains
            and names_a_chat_model(m.id)
            and generates_text(model_config)
            and ships_chat_format(model_config, files)
        )

    def _model_config(self, m, model_type: str, pipeline: Optional[str]) -> Model_Config:
        """The candidate of a listed repository. ``pipeline`` is the listing's, else the
        repository's own; without one, its ``config.json`` tells text from vision, and an
        unreadable one leaves it unknown."""
        pipeline = pipeline or getattr(m, "pipeline_tag", None)
        if pipeline is None:
            model_config = capture_model_config(m.id, self.hf_api)
            if model_config is not None:
                vision = config_declares_vision(model_config)
                pipeline = (self.VISION_PIPELINES if vision else self.TEXT_PIPELINES)[0]
        name = m.id.split("/")[-1]
        return Model_Config(
            name,
            m.id,
            model_type,
            safetensors_total=_safetensors_total(m),
            category=categorize(name, list(getattr(m, "tags", None) or []), pipeline),
            pipeline_tag=pipeline,
        )

    # Suffix tokens that mark a chat-tuned release (vs its raw pretrain sibling).
    _INSTRUCT_SUFFIX: frozenset = frozenset({"it", "instruct", "chat"})

    def _prefer_instruct_siblings(self, candidates: List[Model_Config]) -> List[Model_Config]:
        """Drop a bare pretrain when its instruct sibling is also present (#122).

        Groups by family slug (normalized, minus trailing it/instruct/chat). If any
        member of a family carries an instruct suffix, the non-suffixed bare pretrains
        in that family are dropped — keeping ``gemma-2-9b-it`` over ``gemma-2-9b``,
        while a suffix-less lone release (``DeepSeek-V3``) is untouched.
        """

        def family(mc: Model_Config) -> str:
            toks = base_key(mc.link).split("-")
            while toks and toks[-1] in self._INSTRUCT_SUFFIX:
                toks.pop()
            return "-".join(toks)

        def has_instruct(mc: Model_Config) -> bool:
            return any(t in self._INSTRUCT_SUFFIX for t in base_key(mc.link).split("-"))

        groups: Dict[str, List[Model_Config]] = {}
        for mc in candidates:
            groups.setdefault(family(mc), []).append(mc)
        out: List[Model_Config] = []
        for members in groups.values():
            instruct = [m for m in members if has_instruct(m)]
            out.extend(instruct if instruct else members)
        return out

    def build_base_models(self, orgs) -> List[Llm]:
        """Discover each foundation org's chat models and build (don't persist) the
        base catalog rows, each resolved to its engine-format quant.

        Per candidate: discover → prefer-instruct → resolve_quant → build. A base
        with no quant for the active engine is skipped. Resolved quants are deduped
        (same repo never seeded twice — #122). HF metadata failure falls back to
        default metadata so one bad model never drops the rest. `orgs` is the
        FOUNDATION_ORGS list of (org, family_type).
        """
        out: List[Llm] = []
        seen_quant: set = set()
        tag = self._format_tag()
        for org, model_type in orgs:
            candidates = self._prefer_instruct_siblings(
                self.discover_instruct_models(org, model_type)
            )
            for model_config in candidates:
                try:
                    quant_link = resolve_quant(model_config.link, tag, self.hf_api)
                except Exception as e:
                    logger.warning(f"resolve_quant failed for {model_config.link}: {e}")
                    quant_link = None
                if not quant_link or quant_link in seen_quant:
                    continue
                try:
                    out.append(self._create_base_llm(model_config, quant_link))
                    seen_quant.add(quant_link)
                except HuggingFaceAPIException as e:
                    logger.warning(f"HF metadata failed for {model_config.link}, fallback: {e}")
                    try:
                        out.append(self._create_base_llm_fallback(model_config, quant_link))
                        seen_quant.add(quant_link)
                    except Exception as fe:
                        # The model is skipped; the catalog goes on without it.
                        logger.warning(
                            f"Fallback build failed for {model_config.link}, skipping it: {fe}",
                            exc_info=True,
                        )
                except Exception as e:
                    logger.warning(
                        f"Failed to build base model {model_config.link}, skipping it: {e}",
                        exc_info=True,
                    )
        return out

    def seed_from_snapshot(self) -> int:
        """Seed the remote catalog (local=0) from the bundled build-time snapshot
        for the active engine format (#112). Instant, zero HF calls — this is the
        first-boot catalog. Returns the number of rows added (0 if no snapshot)."""
        from src.database.catalog_snapshot import load_catalog_snapshot, dict_to_llm

        tag = self._format_tag()
        if not tag:
            return 0
        entries = load_catalog_snapshot(tag)
        if not entries:
            return 0
        self.db.add_all([dict_to_llm(e) for e in entries])
        self.db.commit()
        logger.info(f"Seeded {len(entries)} catalog entries from the {tag} snapshot")
        return len(entries)

    def seed_initial_catalog(self) -> int:
        """First-boot catalog: the bundled build-time snapshot if present (instant,
        full, zero HF calls — #112), else the minimal offline fallback JSON.
        Best-effort: returns 0 rather than raising if neither is available, so boot
        never crashes on a missing artifact."""
        try:
            count = self.seed_from_snapshot()
            if count:
                return count
        except Exception as e:
            logger.warning(f"Snapshot seed skipped: {e}")
        try:
            return self.seed_base_models_offline()
        except Exception as e:
            logger.warning(f"Offline fallback seed skipped (catalog stays empty): {e}")
            return 0

    def seed_base_models_offline(self) -> int:
        """Seed base models from embedded JSON fallback (offline mode).

        Used when internet is unavailable or HuggingFace API fails. Loads
        models from static JSON file with minimal but sufficient metadata.

        Returns:
            Number of models successfully added from fallback.

        Raises:
            FileSystemException: If fallback JSON is missing or corrupted.
            DatabaseException: If database operations fail.

        Note:
            The minimal catalog of a tree that carries no snapshot.

        Example:
            >>> seeder = Model_Seeder(db, offline_mode=True)
            >>> count = seeder.seed_base_models_offline()
            >>> print(f"Seeded {count} base models in offline mode")
        """
        logger.warning("Seeding in OFFLINE mode using fallback data")

        fallback_models = load_base_models_fallback()
        added_count = 0

        for model_data in fallback_models:
            # Offline: there is no HF to resolve a quant, so seed the bundled link
            # as-is (the offline JSON should already carry resolved quant links).
            actual_link = model_data["link"]
            if self._link_exists(actual_link):
                logger.debug(f"Skipping existing model: {actual_link}")
                continue

            try:
                # Create model config from JSON data
                model_config = Model_Config(
                    name=model_data["name"], link=model_data["link"], model_type=model_data["type"]
                )

                # Create LLM entity with fallback metadata
                llm = self._create_base_llm_from_json(model_data)
                self.db.add(llm)
                self.db.flush()
                added_count += 1
                logger.info(f"Added base model (offline): {model_data['name']}")

            except Exception as e:
                logger.warning(
                    f"Failed to add offline model {model_data['name']}, skipping it: {e}",
                    exc_info=True,
                )
                continue

        self.db.commit()
        logger.info(f"Offline seeding complete: {added_count} base models added")
        return added_count

    def _create_base_llm_from_json(self, model_data: Dict[str, Any]) -> Llm:
        """Create LLM entity from JSON fallback data.

        Args:
            model_data: Dictionary from fallback JSON with keys:
                name, link, type, param_size, model_metadata

        Returns:
            Llm: Entity ready to be added to database.
        """
        # Offline: use the bundled link + flag as-is (no HF resolution available).
        actual_link = model_data["link"]
        is_quantized = bool(model_data.get("quantized", False))

        # Use embedded metadata and param_size from JSON
        return Llm(
            name=catalog_model_name(model_data["link"]),
            local=0,
            link=actual_link,
            type=model_data["type"],
            quantized=is_quantized,
            model_metadata=model_data["model_metadata"],
            param_size=model_data["param_size"],
            # Base models are chat-ready (#182); honor the snapshot flag if present.
            conversational=bool(model_data.get("conversational", True)),
        )

    def _link_exists(self, link: str) -> bool:
        """Check if model already exists by link."""
        return self.db.query(Llm).filter(Llm.link == link).first() is not None

    def _catalog_facts(
        self, model_config: Model_Config, quant_link: str, model_info=None
    ) -> Dict[str, Any]:
        """The base row's structured facts (``src.database.catalog_facts``):
        name facts from the base id, total parameters from its
        ``safetensors.total``, the architecture from its ``config.json`` (the
        quant's when the base is gated; memoized with the hints capture), and
        the release date, downloads and likes of its ``model_info`` (None when
        that call failed)."""
        created = getattr(model_info, "created_at", None)
        return build_catalog_facts(
            model_config.link,
            params_total=model_config.safetensors_total,
            config=capture_model_config(model_config.link, self.hf_api, quant_repo=quant_link),
            pipeline_tag=getattr(model_info, "pipeline_tag", None) or model_config.pipeline_tag,
            release_date=created.isoformat() if hasattr(created, "isoformat") else created,
            downloads=getattr(model_info, "downloads", None),
            likes=getattr(model_info, "likes", None),
        )

    def _create_base_llm(self, model_config: Model_Config, quant_link: str) -> Llm:
        """Create a base LLM entity (full metadata) for a resolved engine-format quant.

        `quant_link` is the public quant the resolver found for `model_config.link`;
        the display name stays derived from the clean base id.
        """
        model_info = self.hf_api.model_info(model_config.link)
        # One repo_info(files_metadata=True) on the QUANT repo (the one actually
        # downloaded) feeds both the Size line and the exact byte count below.
        size_estimate = get_disk_size_after_quant(quant_link, hf_api=self.hf_api)
        # Real param count from the base's safetensors.total (captured at discovery),
        # slug as sanity-checked fallback — no more blanket 7.0 (#122).
        param_size = param_size_billions(
            model_config.safetensors_total, model_config.link.split("/")[-1]
        )
        metadata = format_model_info_metadata(model_info, size_estimate, True)

        return Llm(
            name=catalog_model_name(model_config.link),
            local=0,
            link=quant_link,
            type=model_config.model_type,
            quantized=True,
            model_metadata=metadata,
            param_size=param_size,
            # Real download size: the chosen artifact's bytes when HF answered,
            # None when the Size line is an estimate (never laundered into bytes).
            artifact_size_bytes=size_estimate.size_bytes,
            # Base discovery keeps only conversational releases (#182), so every base
            # row is chat-ready by construction.
            conversational=True,
            category=model_config.category,
            # Pre-download tool detection is intentionally NOT done here: it required
            # downloading a tokenizer per catalog model, which is not viable at catalog
            # scale (#113). supports_tools stays null and is computed post-download
            # (where the tokenizer is already on disk). What the chat template
            # the hints capture reads anyway says of tools is
            # generation_hints["supports_tools"], for display only.
            supports_tools=None,
            # Sampling facts (#388): model_config.link is the BASE id (the
            # resolver only rewrote the quant link). Cascade base
            # generation_config > quant generation_config > base model card,
            # tiny file fetches memoized per repo, best-effort (None on failure).
            # The engine format tag tells the capture which side this row is for:
            # a GGUF row takes its context window from the .gguf file's own
            # metadata rather than the base repo's config.json.
            generation_hints=capture_generation_hints(
                model_config.link,
                self.hf_api,
                quant_repo=quant_link,
                quant_format=self._format_tag(),
            ),
            catalog_facts=self._catalog_facts(model_config, quant_link, model_info),
        )

    def _create_base_llm_fallback(self, model_config: Model_Config, quant_link: str) -> Llm:
        """Create a base LLM with fallback metadata when base HF metadata is missing."""
        size_estimate = get_disk_size_after_quant(quant_link, hf_api=self.hf_api)
        param_size = param_size_billions(
            model_config.safetensors_total, model_config.link.split("/")[-1]
        )

        fallback_metadata = (
            f"Size: {size_estimate.to_string()}\n"
            f"Model ID: {model_config.link}\n"
            f"Quantized: True\n"
            f"Author: Unknown\n"
            f"Library: Unknown"
        )

        return Llm(
            name=catalog_model_name(model_config.link),
            local=0,
            link=quant_link,
            type=model_config.model_type,
            quantized=True,
            model_metadata=fallback_metadata,
            param_size=param_size,
            # Real download size -- see _create_base_llm.
            artifact_size_bytes=size_estimate.size_bytes,
            # Chat-ready by construction — see _create_base_llm (#182).
            conversational=True,
            category=model_config.category,
            # Deferred to post-download (see _create_base_llm / #113).
            supports_tools=None,
            # Sampling facts cascade -- see _create_base_llm (#388).
            generation_hints=capture_generation_hints(
                model_config.link,
                self.hf_api,
                quant_repo=quant_link,
                quant_format=self._format_tag(),
            ),
            catalog_facts=self._catalog_facts(model_config, quant_link),
        )


# ============ Job Cleanup Service ============


class Job_Cleanup_Service:
    """Handles cleanup of interrupted jobs and orphaned resources.

    Responsibilities:
    - Mark interrupted jobs (download, KB) as failed
    - Remove incomplete model files and temp directories
    - Cleanup orphaned model directories without database entries
    """

    def __init__(self, db: Session):
        """Initialize job cleanup service.

        Args:
            db: Active database session.
        """
        self.db = db

    def cleanup_all_unfinished_jobs(self) -> Dict[str, int]:
        """Mark all interrupted jobs as failed and cleanup resources.

        Returns:
            Dictionary with counts: {"download": N, "kb": N, "orphaned": N}
        """
        counts = {
            "download": self._cleanup_download_jobs(),
            "kb": self._cleanup_kb_jobs(),
            "orphaned": self._cleanup_orphaned_models(),
        }

        total = sum(counts.values())
        if total > 0:
            logger.info(
                f"Cleaned up {total} unfinished jobs: "
                f"download={counts['download']}, "
                f"kb={counts['kb']}, "
                f"orphaned={counts['orphaned']}"
            )

        return counts

    def _artifact_is_complete(self, job: DownloadJobModel, llm: Llm) -> bool:
        """Whether the model on disk is a usable artifact worth preserving (#314).

        A job row left in ``running``/``pending`` means "we do not know how this
        ended", NOT "the files are garbage": #291 strands the row at ``running``
        AFTER the transfer fully succeeded, so deleting on the strength of the
        status alone throws away a complete multi-GB download.

        Two independent signals, either one is enough:

        1. The active engine's own integrity gate (``validate_local_artifact``,
           #88) -- the same validator the download-completion path uses, so
           cleanup and finalization can never disagree on what "complete" means.
           It is metadata-only (GGUF magic + non-empty weights file), so it is
           cheap enough to run inside the boot sequence.
        2. The on-disk footprint covers the job's recorded ``total_bytes``. Used
           when no engine is bound, so a full artifact is never deleted merely
           because the engine could not be consulted. Compared in BYTES on both
           sides (#316): reading the footprint through a GB helper and scaling it
           back would silently change this threshold the day that helper's
           divisor changes, and a threshold that drifts upward marks a truncated
           download "complete" -- worse than the deletion this guards against,
           since a kept-but-broken artifact is never cleaned up again.

        Defensive: any failure answers False, i.e. falls back to the historical
        delete-and-retry behavior.
        """
        link = getattr(llm, "link", None)
        if not link or not os.path.exists(link):
            return False

        validator = getattr(config.LLM_Engine, "validate_local_artifact", None)
        if validator is not None:
            try:
                validator(str(link))
                return True
            except Exception as e:
                # Engine says the artifact is incomplete/corrupt: it is genuine
                # download debris, fall through and let it be removed.
                if (getattr(job, "progress", None) or 0.0) >= 100.0:
                    # The transfer finished, yet the files fail the gate: a
                    # genuinely invalid download. Said out loud, because what
                    # follows deletes gigabytes.
                    logger.warning(
                        f"Artifact at {link} failed the integrity check and will be removed: {e}"
                    )
                # Otherwise the job was interrupted (by the shutdown, or the
                # transfer never finished): the validator's message is written
                # for the load path and blames the model, so it is not quoted.
                # The caller says what happened, once, at INFO (#751).
                return False

        total_bytes = getattr(job, "total_bytes", None) or 0
        if total_bytes > 0:
            try:
                measured_bytes = measure_dir_size_bytes(link)
            except Exception as e:
                logger.warning(f"Could not measure {link}; treating it as debris: {e}")
                return False
            return measured_bytes >= total_bytes
        return False

    def _cleanup_download_jobs(self) -> int:
        """Resolve interrupted download jobs, preserving complete artifacts (#314).

        Historically this deleted the model directory for every job left in
        ``running``/``pending``, purely on the strength of the status. That is
        data loss whenever a download finished but its row was never finalized
        (#291): the user downloaded 9 GB, the transfer worked, and the next boot
        silently rmtree'd it.

        Now every unfinished job is triaged first. A complete artifact is
        RESCUED (job finalized ``completed``, model flipped to ``local=1``);
        only genuine debris is removed, and every deletion is logged with its
        path and reclaimed size so a multi-GB delete is never silent again.

        Capability columns are deliberately left NULL on a rescued row: the
        post-ready ``backfill_wire_tools`` and the boot-time
        ``backfill_local_model_sizes`` fill them in exactly as they do for any
        other legacy local model, so no capability probe runs inside boot.
        """
        unfinished = (
            self.db.query(DownloadJobModel)
            .filter(DownloadJobModel.status.in_(["running", "pending"]))
            .all()
        )

        count = 0
        rescued = 0
        for job in unfinished:
            try:
                llm = self.db.query(Llm).filter(Llm.id == job.local_model_id).first()

                if llm and self._artifact_is_complete(job, llm):
                    # The download actually succeeded; only the bookkeeping was
                    # lost. Finalize it instead of destroying the artifact.
                    llm.local = 1
                    job.status = "completed"
                    job.progress = 100.0
                    job.error_message = None
                    job.error_code = None
                    rescued += 1
                    logger.info(
                        f"Download job {job.id}: artifact at {llm.link} is "
                        f"complete; finalizing as completed instead of deleting "
                        f"(model {llm.id} kept)"
                    )
                elif llm and os.path.exists(llm.link):
                    # Genuine debris: log what is destroyed BEFORE destroying it.
                    reclaimed_gb = 0.0
                    try:
                        reclaimed_gb = measure_dir_size_gb(llm.link)
                    except Exception:
                        pass
                    cause = (
                        "failed its integrity check"
                        if (job.progress or 0.0) >= 100.0
                        else "was interrupted before it finished"
                    )
                    logger.info(
                        f"Download job {job.id} {cause}: removing incomplete model "
                        f"{llm.id} at {llm.link} and its partial files "
                        f"(reclaiming ~{reclaimed_gb:.2f} GB)"
                    )
                    shutil.rmtree(llm.link, ignore_errors=True)
                    self.db.delete(llm)
                    job.status = "failed"
                    job.error_message = "Download interrupted due to application shutdown"
                    job.error_code = "interrupted"
                else:
                    job.status = "failed"
                    job.error_message = "Download interrupted due to application shutdown"
                    job.error_code = "interrupted"

                # Delete temp files. The staging dir is scratch space in every
                # case: on a rescue its contents were already moved into place.
                #
                # On a TRUNCATED download this is where nearly all the bytes are:
                # killing the app at 26% of a 4.7 GB model left an empty final
                # dir and 1.28 GB of staging, so the line above announced
                # "reclaiming ~0.00 GB" and this deleted the real 1.28 GB without
                # a word. Measure and name it too -- the comment above already
                # asks for exactly that.
                if job.temp_local_model_link and os.path.exists(job.temp_local_model_link):
                    staged = dir_size_bytes(job.temp_local_model_link)
                    logger.info(
                        f"Download job {job.id}: removing staging directory "
                        f"{job.temp_local_model_link} (reclaiming {staged} bytes)"
                    )
                    left = remove_tree_reporting(job.temp_local_model_link)
                    if left:
                        logger.warning(
                            f"Download job {job.id}: staging directory "
                            f"{job.temp_local_model_link} not fully removed "
                            f"({left} bytes still on disk)"
                        )

                # The temp Llm delete above nulls local_model_id server-side
                # (FK SET NULL); updated_at is stamped by onupdate=func.now().
                job.temp_local_model_link = ""

                count += 1
            except Exception as e:
                # One job's cleanup must not sink the boot: log it with the
                # traceback and move on to the next.
                logger.error(f"Failed to clean up download job {job.id}: {e}", exc_info=True)
                continue

        if count > 0:
            self.db.commit()
        if rescued > 0:
            logger.info(
                f"Preserved {rescued} fully-downloaded model(s) whose job row "
                f"was left unfinished"
            )

        return count

    def _cleanup_kb_jobs(self) -> int:
        """Cleanup interrupted knowledge base jobs.

        Creation jobs are rolled back: the specialized LLM and the KB are
        deleted (KnowledgeDocument rows follow through ON DELETE CASCADE, the
        job's refs are nulled server-side by the FKs). Update jobs
        (new_model_id == base_model_id) leave the existing KB and assistant
        untouched — the corpus indexed before the interruption is still valid.
        """
        unfinished = (
            self.db.query(KBJobModel).filter(KBJobModel.status.in_(["running", "pending"])).all()
        )

        count = 0
        for job in unfinished:
            try:
                is_update = job.new_model_id == job.base_model_id

                if not is_update:
                    new_llm = self.db.query(Llm).filter(Llm.id == job.new_model_id).first()
                    if new_llm:
                        self.db.delete(new_llm)

                    kb = self.db.query(KnowledgeBase).filter(KnowledgeBase.id == job.kb_id).first()
                    if kb:
                        self.db.delete(kb)

                job.status = "failed"
                job.error_message = (
                    "KB update interrupted due to application shutdown"
                    if is_update
                    else "KB creation interrupted due to application shutdown"
                )

                count += 1
            except Exception as e:
                logger.error(f"Error cleaning KB job {job.id}: {e}")
                continue

        # A quit mid-file leaves its document `indexing`, without chunks. Make it
        # `failed`, which is what happened to that file: it is named as such, and
        # the dedup (which skips only an `active` row) lets it be added again.
        stranded = (
            self.db.query(KnowledgeDocument).filter(KnowledgeDocument.status == "indexing").all()
        )
        for document in stranded:
            document.status = "failed"
        if stranded:
            logger.info(f"Marked {len(stranded)} interrupted document(s) as failed")

        if count > 0 or stranded:
            self.db.commit()

        return count

    def _cleanup_orphaned_models(self) -> int:
        """Cleanup orphaned model files without corresponding database entries.

        This handles cases where:
        - The app is reinstalled but Application Support data persists
        - Temp directories from interrupted downloads remain

        Returns:
            Total count of orphaned models and temp directories removed.

        Raises:
            FileSystemException: If critical filesystem operations fail.
        """
        models_dir = config.LLM_DIR

        # Return early if models directory doesn't exist
        if not models_dir.exists():
            logger.debug("Models directory doesn't exist, nothing to clean up")
            return 0

        # Get all valid model IDs from database
        try:
            local_models = self.db.query(Llm).filter(Llm.local == 1).all()
            valid_model_ids = {str(model.id) for model in local_models}
        except DatabaseException as e:
            logger.error(f"Database error fetching local models: {e}")
            return 0

        # Scan and cleanup orphaned directories
        cleaned_count = 0
        temp_cleaned_count = 0
        reclaimed_bytes = 0

        def _sweep(item, kind: str) -> bool:
            """Remove one directory, reporting its path and the bytes it freed.

            Deleting a user's multi-gigabyte artifacts must never be silent: the
            log has to name the path and the size so a surprised user can see
            what went and how much came back.
            """
            nonlocal reclaimed_bytes
            size = dir_size_bytes(item)
            logger.info(f"Removing {kind}: {item} ({size} bytes)")
            try:
                left = remove_tree_reporting(item)
            except Exception as e:
                logger.error(f"Failed to remove {kind} {item.name}: {e}")
                return False
            if left:
                logger.error(f"Failed to remove {kind} {item.name}: {left} bytes still on disk")
                return False
            reclaimed_bytes += size
            return True

        try:
            for item in models_dir.iterdir():
                if not item.is_dir():
                    continue

                dir_name = item.name

                # Cleanup temp directories (they start with "temp_")
                if dir_name.startswith("temp_"):
                    if _sweep(item, "temporary model directory"):
                        temp_cleaned_count += 1
                    continue

                # Cleanup orphaned model directories
                if dir_name not in valid_model_ids:
                    if _sweep(item, "orphaned model directory"):
                        cleaned_count += 1

            total_cleaned = cleaned_count + temp_cleaned_count
            if total_cleaned > 0:
                logger.info(
                    f"Cleaned up {cleaned_count} orphaned model(s) and "
                    f"{temp_cleaned_count} temp directory(ies), "
                    f"reclaiming {reclaimed_bytes} bytes"
                )
            else:
                logger.debug("No orphaned models or temp directories found")

            return total_cleaned

        except FileSystemException as e:
            logger.error(f"Filesystem error during orphaned model cleanup: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error during orphaned model cleanup: {e}")
            return cleaned_count + temp_cleaned_count


# ============ Hardware Initialization Service ============


class Hardware_Initializer:
    """Handles system hardware profiling and persistence."""

    def __init__(self, db: Session):
        """Initialize hardware initializer.

        Args:
            db: Active database session.
        """
        self.db = db
        self.service = Hardware_Service(Hardware_Repository(db))

    def initialize_if_needed(self) -> bool:
        """Initialize hardware info if not already present.

        Uses service layer to get or create hardware profile.

        Returns:
            True if initialization was performed, False if already existed.
        """
        try:
            # Deliberately no "a row exists, skip" short-circuit here. That is
            # what stranded every existing install on the numbers its FIRST boot
            # produced: #365 fixed a 448 GB/s card being profiled at 13 GB/s, and
            # the corrected build still served the stored 13 because this method
            # returned before the service could look at it. The only way out was
            # Clear All Data, which also destroys models and conversations.
            #
            # get_or_create_profile owns validity (backend match AND profiling
            # version) and returns the cached row untouched when it is still
            # good, so the common boot stays as cheap as it was.
            previous = self.db.query(HardwareProfile).first()
            previous_id = previous.id if previous else None

            profile = self.service.get_or_create_profile()
            self.db.commit()

            if previous_id is None:
                logger.info(f"Hardware info initialized: backend={profile.backend_type}")
                return True
            if profile.id != previous_id:
                logger.info(f"Hardware info re-profiled: backend={profile.backend_type}")
                return True

            logger.debug("Hardware info already initialized, skipping")
            return False

        except Exception as e:
            logger.exception(f"Hardware initialization failed: {e}")
            self.db.rollback()
            # Create fallback profile on error
            self._create_fallback_profile()
            return True

    def _create_fallback_profile(self) -> None:
        """Create fallback hardware profile on initialization failure."""
        try:
            fallback_data = {
                "backend_type": "cpu",
                "cpu_model": "Unknown CPU",
                "total_memory_gb": 8.0,
                "available_memory_gb": 4.0,
                "disk_total_gb": 100.0,
                "disk_available_gb": 50.0,
                "global_inference_score": 20.0,
                "global_inference_label": "Poor",
                "cpu_score": 30.0,
                "memory_score": 25.0,
                "system_platform": "Unknown",
            }

            profile = HardwareProfile(**fallback_data)
            self.db.add(profile)
            self.db.commit()
            logger.warning("Fallback hardware profile created")

        except Exception as e:
            logger.exception(f"Failed to create fallback profile: {e}")
            self.db.rollback()


# ============ Startup Variables Initialization ============


class Startup_Initializer:
    """Handles initialization of startup state variables."""

    def __init__(self, db: Session):
        """Initialize startup initializer.

        Args:
            db: Active database session.
        """
        self.db = db

    def initialize_if_needed(self) -> bool:
        """Initialize startup variables if not already present.

        Returns:
            True if initialization was performed, False if already existed.
        """
        existing = self.db.query(StartupVariables).first()
        if existing:
            logger.debug("Startup variables already initialized, skipping")
            return False

        variables = StartupVariables(welcome_popup_has_already_displayed=False)
        self.db.add(variables)
        self.db.commit()
        logger.info("Startup variables initialized successfully")
        return True


def _drop_implausible_downloads(rows: List[Llm]) -> List[Llm]:
    """``rows`` without those whose download weighs under
    ``MIN_GB_PER_BILLION_PARAMS`` per billion parameters (the total the base
    states, else the row's count): no quant the engines load is that light, so
    the selection measured an adapter, a draft or a patch, never the model.
    The rows left out are logged, one INFO line for the build."""
    kept, dropped = [], []
    for row in rows:
        facts = row.catalog_facts if isinstance(row.catalog_facts, dict) else {}
        params = facts.get("params_total_b") or row.param_size
        size = row.artifact_size_bytes
        if size and params and size / 1e9 < MIN_GB_PER_BILLION_PARAMS * params:
            dropped.append(f"{row.link} ({size / 1e9:.2f} GB for {params:g}B)")
        else:
            kept.append(row)
    if dropped:
        logger.info(
            f"Catalog build: {len(dropped)} row(s) left out, their download is too light "
            f"for their parameter count: {', '.join(dropped)}"
        )
    return kept


def _keep_known_architecture(old: Any, new: Dict[str, Any]) -> Dict[str, Any]:
    """``new`` facts, with ``old``'s architecture when ``new`` could not read it
    for the same base repository."""
    if (
        isinstance(old, dict)
        and new.get("moe") is None
        and old.get("moe") is not None
        and old.get("base_repo") == new.get("base_repo")
    ):
        return {**new, "moe": old["moe"]}
    return new


# ============ Main Database Seeder (Facade) ============


class Database_Seeder:
    """Facade for all database seeding operations.

    Provides a simple, high-level API for database initialization
    while maintaining clean separation of concerns internally.

    Example:
        ::

            seeder = Database_Seeder()
            await seeder.create_tables()
            await seeder.populate_startup_data()
    """

    # Foundation publishers we watch: (HF org, family type).
    # The catalog auto-discovers each org's instruct/chat models (no hand list
    # of model ids); the resolver maps each to its engine-format quant. A new model
    # from a known org appears automatically; a new publisher is just one line here.
    FOUNDATION_ORGS = [
        ("meta-llama", "llama"),
        ("Qwen", "qwen"),
        ("mistralai", "mistral"),
        ("google", "gemma"),
        ("deepseek-ai", "deepseek"),
        ("microsoft", "phi"),
        ("openai", "gpt-oss"),
        ("ibm-granite", "granite"),
        ("zai-org", "glm"),
        ("CohereLabs", "cohere"),
        ("nvidia", "nemotron"),
        ("01-ai", "yi"),
        ("internlm", "internlm"),
        ("tiiuae", "falcon"),
        ("allenai", "olmo"),
        ("HuggingFaceTB", "smollm"),
        ("openbmb", "minicpm"),
        ("NousResearch", "hermes"),
        ("OpenLLM-France", "lucie"),
        ("moonshotai", "kimi"),
        ("MiniMaxAI", "minimax"),
        ("Amazon-FMR", "ergo"),
        ("meta-models", "muse"),
        ("tencent", "hy"),
        ("XiaomiMiMo", "mimo"),
    ]

    async def create_tables(self) -> None:
        """Create all database tables from SQLAlchemy models.

        Idempotent operation - safe to call multiple times. Requires
        init_database() to have run first. Anti-B1: reads the LIVE engine via
        attribute access — an imported-by-value `db_engine` would stay frozen
        at None forever.
        """
        if core.db_engine is None:
            raise RuntimeError(
                "Database not initialized: call init_database() before create_tables()"
            )
        try:
            # Create MISSING tables from the models. Schema EVOLUTION of an
            # existing (persisted) database is handled by Alembic at startup
            # (src.database.migrations.run_migrations), not here — this primitive
            # is the from-scratch creation used by tests and first boot.
            Base.metadata.create_all(bind=core.db_engine)
            logger.info("Database tables created successfully")
        except Exception as e:
            logger.error(f"Failed to create tables: {e}", exc_info=True)
            raise

    def build_fresh_catalog(self, model_seeder: "Model_Seeder") -> List[Llm]:
        """Fetch + build the fresh remote catalog (the foundation publishers' models)
        from HF for the active engine format. NO DB writes — returns detached Llm
        objects, for the build-time snapshot generator
        (src/database/catalog_snapshot.py).
        """
        return _drop_implausible_downloads(model_seeder.build_base_models(self.FOUNDATION_ORGS))

    # Mutable catalog fields refreshed in place on a resync. supports_tools is
    # excluded on purpose: it is detected post-download and must not be clobbered.
    _RESYNC_FIELDS = (
        "name",
        "type",
        "param_size",
        "model_metadata",
        "quantized",
        "conversational",
        "category",
        "description",
        "generation_hints",
        "artifact_size_bytes",
        "catalog_facts",
    )
    # Fields where a None in the fresh set means "unknown", never "clear": the
    # existing value is preserved (#192 for category; #388 for the sampling
    # facts, which an old snapshot simply does not carry; likewise the real
    # artifact size, absent from snapshots that predate it or estimate-backed;
    # likewise the catalog facts, which a snapshot built before them lacks).
    _PRESERVE_ON_NONE = ("category", "generation_hints", "artifact_size_bytes", "catalog_facts")

    def reconcile_remote_catalog(
        self,
        db: Session,
        fresh_rows: List[Llm],
        before_commit: Callable[[], None] = lambda: None,
    ) -> Dict[str, Any]:
        """Reconcile the remote catalog (local=0) with a fresh model set IN PLACE (#123).

        Matches existing rows by ``link`` (the HF repo id): existing models are
        updated in place, genuinely new ones inserted, and models that vanished from
        the fresh set deleted. Rows are no longer dropped-and-reinserted, so catalog
        IDs stay stable across restarts (the frontend's fetched IDs never go stale).
        Downloaded (local=1) and in-progress (local=2) models are NEVER touched. The
        fresh set is fully loaded BEFORE any write, so a missing/broken source leaves
        the existing catalog intact. ``before_commit`` runs once the database took
        every row: what it raises leaves the catalog as it was.
        """
        # Locked: a row another request turns into an installed model while this runs
        # waits for the end, and is never deleted as one.
        rows = db.query(Llm).filter(Llm.local == 0).with_for_update().all()
        existing = {row.link: row for row in rows}
        added = updated = 0
        seen_links: set = set()
        for fresh in fresh_rows:
            if fresh.link in seen_links:  # guard against dup links in the fresh set
                continue
            seen_links.add(fresh.link)
            current = existing.get(fresh.link)
            if current is None:
                # category is NOT NULL: an unclassified fresh row (pre-#122
                # snapshot / bare fixture) lands on the default bucket — the
                # None -> "general" coalesce applies ONLY at insert (#192).
                if fresh.category is None:
                    fresh.category = "general"
                db.add(fresh)  # genuinely new → insert (new id)
                added += 1
            else:
                for field in self._RESYNC_FIELDS:  # refresh in place → id preserved
                    value = getattr(fresh, field)
                    # An unclassified fresh row (category=None: pre-#122 snapshot
                    # or bare test fixture) must NEVER clobber a classified one —
                    # KEEP the existing category (#192, regression of #184: stale
                    # snapshots collapsed the whole catalog to "general" at every
                    # boot). Fresh rows carrying a REAL category still propagate.
                    if field in self._PRESERVE_ON_NONE and value is None:
                        continue
                    # A build that could not read a config this time (a
                    # transient Hub error) does not erase a known architecture.
                    if field == "catalog_facts":
                        value = _keep_known_architecture(current.catalog_facts, value)
                    setattr(current, field, value)
                updated += 1

        removed = 0
        for link, row in existing.items():
            if link not in seen_links:  # gone from HF → drop the suggestion
                db.delete(row)
                removed += 1
        db.flush()
        before_commit()
        db.commit()
        logger.info(
            f"Remote catalog reconciled in place: {added} added, {updated} updated, "
            f"{removed} removed (downloaded/in-progress untouched)"
        )
        return {
            "models_added": added,
            "models_updated": updated,
            "models_removed": removed,
            "resynced": True,
        }

    def reconcile_catalog_from_snapshot(self, db: Session) -> Dict[str, Any]:
        """Reconcile the remote catalog (local=0) with the newest catalog on this computer.

        Runs at every boot, fully offline: the last published catalog the background
        refresh saved when it is newer than the one the app ships with
        (``src.database.catalog_store``), else the bundled snapshot (#131, #163). A saved
        one the database refuses is deleted and the bundled one applied, so no catalog
        can keep the app from starting. The existing catalog is left untouched when no
        snapshot is available.
        """
        from src.database import catalog_snapshot, catalog_store

        tag = getattr(config.LLM_Engine, "FORMAT_TAG", None)
        startup_vars = db.query(StartupVariables).first()
        floor = startup_vars.catalog_sequence if startup_vars else 0
        cached = catalog_store.cached_catalog(tag, floor) if tag else None
        if cached is not None:
            try:
                return self.apply_catalog(db, cached)
            except Exception as e:
                db.rollback()
                logger.warning(
                    f"The saved model catalog could not be applied and is deleted, "
                    f"using the bundled one: {e}",
                    exc_info=True,
                )
                catalog_store.discard()
        entries = catalog_snapshot.load_catalog_snapshot(tag) if tag else []
        if not entries:
            logger.info("No bundled catalog snapshot - keeping the existing catalog")
            return {"resynced": False}
        return self.apply_catalog(
            db, catalog_store.Catalog(entries, catalog_store.bundled_sequence())
        )

    def apply_catalog(
        self,
        db: Session,
        catalog: "Catalog",
        before_commit: Callable[[], None] = lambda: None,
    ) -> Dict[str, Any]:
        """Reconcile the remote catalog with ``catalog`` and stamp ``StartupVariables``
        (models_seeded / last_seeded_at / offline_mode / the highest sequence applied), in
        one transaction."""
        from src.database.catalog_snapshot import dict_to_llm

        def stamp() -> None:
            # First: writing files takes the time the disk takes, and the row
            # below is one the interface writes too.
            before_commit()
            startup_vars = db.query(StartupVariables).first()
            if startup_vars:
                startup_vars.models_seeded = True
                startup_vars.last_seeded_at = datetime.now()
                # A full catalog is NOT the degraded JSON fallback: clear the
                # offline flag a fallback-only first boot may have left behind.
                startup_vars.offline_mode = False
                startup_vars.catalog_sequence = max(startup_vars.catalog_sequence, catalog.sequence)

        return self.reconcile_remote_catalog(
            db, [dict_to_llm(e) for e in catalog.rows], before_commit=stamp
        )

    def backfill_local_model_sizes(self, db: Session) -> int:
        """One-shot: correct already-downloaded models' displayed size from disk (#220).

        Legacy local rows carry a catalog-time size guess (whole-repo sum or an
        FP16-ish estimate) that was NEVER measured. For every local (local==1)
        model whose weights still exist, measure the real on-disk footprint and
        rewrite ``metadata.size`` / ``disk_size_gb`` only when it diverges from the
        stored value. A handful of local dirs -> a cheap filesystem walk, so boot
        is not slowed measurably. Defensive: missing dirs are skipped silently
        (orphans are legitimate since #225/#208) and any per-row error is
        swallowed so the backfill never blocks boot.

        Returns:
            Number of rows whose metadata was corrected.
        """
        corrected = 0
        measured_cache: Dict[str, float] = {}
        try:
            local_models = db.query(Llm).filter(Llm.local == 1).all()
        except Exception as e:
            logger.warning(f"Model-size backfill skipped (query failed): {e}")
            return 0

        for llm in local_models:
            try:
                link = llm.link
                if not link or not Path(link).is_dir():
                    continue
                measured = measured_cache.get(link)
                if measured is None:
                    measured = measure_dir_size_gb(link)
                    measured_cache[link] = measured
                if measured <= 0:
                    continue
                new_meta = rewrite_size_in_metadata(llm.model_metadata, measured)
                if new_meta != llm.model_metadata:
                    llm.model_metadata = new_meta
                    corrected += 1
            except Exception as e:
                logger.warning(
                    f"Model-size backfill skipped for LLM {getattr(llm, 'id', '?')}: {e}"
                )
                continue

        if corrected:
            db.commit()
        logger.info(f"Model-size backfill: {corrected} local model(s) corrected from disk")
        return corrected

    def backfill_wire_tools(self, db: Session) -> int:
        """One-shot per model: verify the tool-call wire capability (#298).

        Models downloaded before the ``supports_tools_wire`` column existed
        carry NULL (unverified) and therefore route every KB turn systematic.
        For every local (local==1) row still NULL whose artifact exists,
        compute the verdict via the active engine (tokenizer-level, no model
        load) and persist it. A None verdict (engine unavailable, unreadable
        artifact) leaves the row NULL so a transient failure is retried on the
        next boot instead of being pinned to False. Shared links (a KB
        assistant and its base) are computed once. A row whose template was
        never read either (``supports_tools`` NULL: a download the start
        completed) gets that too. Defensive like
        ``backfill_local_model_sizes``: any per-row error is swallowed so the
        backfill never takes the app down.

        Returns:
            Number of rows whose wire capability was persisted.
        """
        from src.domains.llms.repository import detect_supports_tools, detect_wire_tools

        updated = 0
        verdict_cache: Dict[str, Optional[bool]] = {}
        try:
            pending = db.query(Llm).filter(Llm.local == 1, Llm.supports_tools_wire.is_(None)).all()
        except Exception as e:
            logger.warning(f"Wire-capability backfill skipped (query failed): {e}")
            return 0

        for llm in pending:
            try:
                link = llm.link
                if not link or not Path(link).exists():
                    continue
                if link in verdict_cache:
                    verdict = verdict_cache[link]
                else:
                    verdict = detect_wire_tools(link)
                    verdict_cache[link] = verdict
                if llm.supports_tools is None:
                    llm.supports_tools = detect_supports_tools(link)
                if verdict is None:
                    continue
                llm.supports_tools_wire = verdict
                updated += 1
            except Exception as e:
                logger.warning(
                    f"Wire-capability backfill skipped for LLM {getattr(llm, 'id', '?')}: {e}"
                )
                continue

        db.commit()
        logger.info(f"Wire-capability backfill: {updated} local model(s) verified")
        return updated

    async def populate_startup_data(self, db: Optional[Session] = None) -> Dict[str, Any]:
        """Populate database with startup data.

        Args:
            db: Optional database session. If None, creates new session.

        Returns:
            Dictionary with operation results and counts.

        Raises:
            Exception: If any critical seeding step fails.
        """
        should_close = db is None
        if db is None:
            db = SessionLocal()

        try:
            results = {
                "models_added": 0,
                "models_updated": 0,
                "jobs_cleaned": {},
                "hardware_initialized": False,
                "startup_vars_initialized": False,
                "offline_mode": False,
                "models_seeded": False,
            }

            # Initialize startup variables first
            logger.info("Initializing startup variables...")
            startup_init = Startup_Initializer(db)
            results["startup_vars_initialized"] = startup_init.initialize_if_needed()

            # Get or create startup variables singleton
            startup_vars = db.query(StartupVariables).first()
            if not startup_vars:
                startup_vars = StartupVariables()
                db.add(startup_vars)
                db.commit()
                db.refresh(startup_vars)

            # Reconcile the catalog with the newest one on this computer (the
            # bundled snapshot, or the last one published that the refresh
            # saved) at EVERY boot (#131, #163): zero network. A newer one is
            # looked for later, in the background (catalog_refresh.py, #403).
            reconcile = self.reconcile_catalog_from_snapshot(db)
            if reconcile.get("resynced"):
                results["models_added"] = reconcile.get("models_added", 0)
                results["models_updated"] = reconcile.get("models_updated", 0)
                results["models_seeded"] = True
            elif db.query(Llm).filter(Llm.local == 0).count() == 0:
                # No snapshot bundled (e.g. bare dev tree) and the catalog is
                # still empty → minimal offline fallback so the app has models.
                results["models_added"] = Model_Seeder(db, offline_mode=True).seed_initial_catalog()
            results["offline_mode"] = False

            # Cleanup jobs (always run)
            logger.info("Cleaning up unfinished jobs...")
            job_cleanup = Job_Cleanup_Service(db)
            results["jobs_cleaned"] = job_cleanup.cleanup_all_unfinished_jobs()

            # Correct already-downloaded models' displayed size from disk (#220):
            # the catalog value was a guess, never measured. Runs after orphan
            # cleanup so a to-be-removed dir is never measured; cheap and defensive.
            self.backfill_local_model_sizes(db)

            # A model update whose download completed but whose move, or whose
            # deletion of the old model, the last run did not reach (#560).
            # After the cleanup, which completes a download it finds whole, and
            # the size measure, which the assistants copy.
            finish_updates_at_start(db)

            # Installed models downloaded before the catalog facts existed (or
            # by link) get them from the catalog row of their base repository,
            # else their architecture from the weights on disk: the Update
            # state of GET /llms/local reads them. After the reconcile, which
            # refreshed the catalog rows' facts.
            backfill_local_catalog_facts(db)

            # Initialize hardware
            logger.info("Initializing hardware info...")
            hw_init = Hardware_Initializer(db)
            results["hardware_initialized"] = hw_init.initialize_if_needed()

            logger.info(
                f"Startup population completed: "
                f"added={results['models_added']}, "
                f"updated={results['models_updated']}, "
                f"jobs_cleaned={sum(results['jobs_cleaned'].values())}, "
                f"offline_mode={results['offline_mode']}, "
                f"models_seeded={results['models_seeded']}"
            )

            return results

        except Exception as e:
            logger.error(f"Error during startup population: {e}", exc_info=True)
            db.rollback()
            raise
        finally:
            if should_close:
                db.close()

    async def delete_all_data(self) -> None:
        """Delete all data from database and file storage.

        **DESTRUCTIVE OPERATION - DEVELOPMENT ONLY**

        Requires interactive confirmation before proceeding.

        Warning:
            Never expose this in production. No undo available.
        """
        logger.warning("Preparing to delete all data from the database")
        response = input("Are you sure you want to delete ALL data? (yes/no): ")

        if response.lower() not in ("yes", "y"):
            logger.info("Database deletion cancelled")
            return

        db = SessionLocal()
        try:
            logger.warning("Deleting all data...")

            # Delete file storage
            self._delete_storage_directories()

            # Delete database records
            db.query(StartupVariables).delete()
            db.query(KBJobModel).delete()
            db.query(KnowledgeDocument).delete()
            db.query(KnowledgeBase).delete()
            db.query(HardwareProfile).delete()
            db.query(DownloadJobModel).delete()
            db.query(Message).delete()
            db.query(Conversation).delete()
            db.query(Llm).delete()

            db.commit()
            logger.warning("All data deleted successfully")

        except Exception as e:
            logger.error(f"Error deleting data: {e}", exc_info=True)
            db.rollback()
            raise
        finally:
            db.close()

    def _delete_storage_directories(self) -> None:
        """Delete and recreate storage directories."""
        directories = [str(config.LLM_DIR)]

        for directory in directories:
            if os.path.exists(directory):
                shutil.rmtree(directory)
            os.makedirs(directory, exist_ok=True)
            logger.debug(f"Recreated directory: {directory}")


# ============ Legacy API Compatibility ============


async def create_tables() -> None:
    """Legacy API: Create database tables.

    Deprecated: Use Database_Seeder().create_tables() instead.
    """
    seeder = Database_Seeder()
    await seeder.create_tables()


async def startup_populate_database() -> Dict[str, Any]:
    """Populate startup data and return the result dict.

    The catalog is reconciled from the bundled snapshot inside (zero network,
    #131/#163) — there is nothing left for the caller to schedule.
    """
    seeder = Database_Seeder()
    return await seeder.populate_startup_data()


def backfill_wire_tools_startup() -> int:
    """Threadpool entrypoint for the post-ready wire-capability backfill (#298).

    Verifying the wire capability loads a tokenizer per unverified model
    (seconds each, GGUF especially), so it must NOT run inside the awaited
    boot sequence — the lifespan schedules this AFTER the app is ready, in a
    threadpool (same rationale as the post-ready catalog resync of #109).
    Opens and closes its own session; swallows everything: NULL rows simply
    keep routing systematic until a later boot verifies them.
    """
    db = None
    try:
        db = SessionLocal()
        return Database_Seeder().backfill_wire_tools(db)
    except Exception as e:
        # Runs after ready in a task nobody awaits: this is its only record.
        logger.warning(f"Wire-capability backfill failed: {e}", exc_info=True)
        return 0
    finally:
        if db is not None:
            db.close()


async def delete_all_data() -> None:
    """Legacy API: Delete all data.

    Deprecated: Use Database_Seeder().delete_all_data() instead.
    """
    seeder = Database_Seeder()
    await seeder.delete_all_data()
