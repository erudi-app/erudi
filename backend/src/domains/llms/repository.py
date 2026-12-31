"""Data access layer for LLM and DownloadJob entities.

This module provides repository classes following the Repository pattern for database
operations on LLMs and download jobs. Repositories encapsulate all SQLAlchemy queries
and database interactions, keeping the service and endpoint layers clean.

Architecture:
    - Llm_Repository: CRUD operations for LLM catalog entries.
    - Download_Job_Repository: CRUD operations for download job tracking.
    - update_db_with_progress: Background thread function for polling download progress.

Repository Pattern Benefits:
    - Single source of truth for data access logic.
    - Easy to mock for testing.
    - Clear separation between business logic (services) and data access.
    - Consistent error handling and logging.

Example:
    from src.domains.llms.repository import Llm_Repository, Download_Job_Repository

    # In endpoint or service
    llm_repo = Llm_Repository(db)
    llm = llm_repo.get_by_id(42)
"""

import os
import shutil
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import or_
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from src.database.core import SessionLocal
from src.entities.Llm import CLOUD, Llm, is_cloud
from src.entities.DownloadJob import UPDATE_MOVED, UPDATE_PENDING, DownloadJobModel
from src.entities.ModelDefaults import ModelDefaults
from src.core.logging import logger
from src.core import config
from src.domains.llms.download_errors import recorded_download_error_code


def dir_size_bytes(path) -> int:
    """Total size of everything under `path`, or 0 if it does not exist."""
    total = 0
    for root, _dirs, files in os.walk(str(path)):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass  # vanished mid-walk, or unreadable: not our bytes to count
    return total


def remove_tree_reporting(path, attempts: int = 5, delay: float = 0.4) -> int:
    """Delete a directory tree; return how many bytes are still there after.

    `shutil.rmtree(..., ignore_errors=True)` is the wrong tool for download
    artifacts on Windows. POSIX lets you unlink a file another thread still has
    open, so a cancel that races the downloader cleans up fine there. Windows
    refuses, rmtree fails, and ignore_errors throws the failure away -- which is
    how a cancelled 1B download left 230 MB of temp_651 behind while the log
    said "deleted temp LLM 651".

    The cancel endpoint deletes only once the transfer has stopped
    (``DownloadTracker.hand_over_cleanup``), but another process (an
    antivirus scan, an indexer) can still hold a handle for a moment. Retry
    briefly to let it let go, then report what survived instead of pretending
    it is gone.
    """
    path = str(path)
    for attempt in range(attempts):
        if not os.path.exists(path):
            return 0
        shutil.rmtree(path, ignore_errors=True)
        if not os.path.exists(path):
            return 0
        if attempt < attempts - 1:
            time.sleep(delay)
    return dir_size_bytes(path)


# Every model but a provider's; an assistant made from one of those is the user's.
_KEPT_HERE = or_(Llm.local != CLOUD, Llm.is_attached_to_kb.is_(True))


class Llm_Repository:
    """Repository for LLM entity database operations.

    Handles all CRUD operations and queries for the LLM catalog, including filtering
    by download state (local/remote) and search functionality.

    Attributes:
        db: SQLAlchemy database session (injected by FastAPI).

    Example:
        >>> llm_repo = Llm_Repository(db)
        >>> local_llms = llm_repo.get_all_local()
        >>> llm = llm_repo.create(name="Llama-3-8B", link="meta-llama/...", local=0)
    """

    def __init__(self, db: Session):
        """Initialize repository with database session.

        Args:
            db: SQLAlchemy session for database operations.
        """
        self.db = db
        logger.debug("Initializing Llm_Repository")

    def get_all(self) -> List[Llm]:
        """Retrieve all LLMs (local and remote; a provider's are read by
        ``src.domains.providers``).

        Returns:
            List[Llm]: All LLM records ordered by ID.
        """
        logger.debug("Retrieving all LLMs")
        return self.db.query(Llm).filter(_KEPT_HERE).order_by(Llm.id).all()

    def get_all_local(self) -> List[Llm]:
        """Retrieve only what is installed: the downloaded LLMs and the KB
        assistants, whose documents are on this computer wherever their model
        runs.

        Returns:
            List[Llm]: those LLMs, ordered by ID.
        """
        logger.debug("Retrieving local LLMs")
        return (
            self.db.query(Llm).filter(_KEPT_HERE, Llm.local.in_((1, CLOUD))).order_by(Llm.id).all()
        )

    def get_all_remote(self) -> List[Llm]:
        """Retrieve only remote (HuggingFace) LLMs available for download.

        Returns:
            List[Llm]: LLMs with local=0, ordered by ID.
        """
        logger.debug("Retrieving remote LLMs")
        return self.db.query(Llm).filter(Llm.local == 0).order_by(Llm.id).all()

    def get_by_id(self, llm_id: int) -> Optional[Llm]:
        """Retrieve LLM by primary key.

        Args:
            llm_id: ID of the LLM to retrieve.

        Returns:
            Llm if found, None otherwise.
        """
        logger.debug(f"Retrieving LLM by ID: {llm_id}")
        return self.db.query(Llm).filter(Llm.id == llm_id).first()

    def search_by_name(self, name: str) -> List[Llm]:
        """Search LLMs by name (case-insensitive partial match).

        Args:
            name: Search query string.

        Returns:
            List[Llm]: Matching LLMs ordered by relevance.
        """
        logger.debug(f"Searching LLMs by name: {name}")
        return (
            self.db.query(Llm)
            .filter(Llm.name.ilike(f"%{name}%"), _KEPT_HERE)
            .order_by(Llm.id)
            .all()
        )

    def create(
        self,
        name: str,
        local: int,
        type: str,
        description: Optional[str] = None,
        model_metadata: Optional[str] = None,
        quantized: bool = False,
        param_size: Optional[float] = None,
        link: Optional[str] = None,
        category: str = "general",
        generation_hints: Optional[dict] = None,
        artifact_size_bytes: Optional[int] = None,
        catalog_facts: Optional[dict] = None,
    ) -> Llm:
        """Create a new LLM catalog entry.

        Args:
            name: Human-readable model name.
            local: Download state (0=remote, 1=local, 2=downloading).
            type: Model family (e.g., "llama", "qwen").
            description: Optional model description.
            model_metadata: Optional JSON metadata string.
            quantized: Quantization state (False=not quantized, True=pre-quantized).
            param_size: Model size in billions of parameters, or None if unmeasured (#201).
            link: HuggingFace repo ID or local path.
            artifact_size_bytes: Real download size in bytes, or None if unknown.
            catalog_facts: The catalog row's structured facts, or None.

        Returns:
            Llm: Created LLM entity (not yet committed, use flush()).
        """
        logger.info(f"Creating LLM: {name} (local={local})")
        llm = Llm(
            name=name,
            local=local,
            type=type,
            description=description,
            model_metadata=model_metadata,
            quantized=quantized,
            param_size=param_size,
            link=link,
            category=category,
            generation_hints=generation_hints,
            artifact_size_bytes=artifact_size_bytes,
            catalog_facts=catalog_facts,
        )
        self.db.add(llm)
        self.db.flush()
        self.db.refresh(llm)
        logger.info(f"Created LLM {llm.id}: {llm.name}")
        return llm

    def get_dependent_assistants(self, base_llm: Llm) -> List[Llm]:
        """KB assistants that share this model's weights (COPIED link, #209).

        Dependents = local rows with is_attached_to_kb truthy and the SAME
        ``link``, excluding the model itself. Deleting the base leaves their
        link dangling, so callers surface them first. Empty when the model has
        no link (nothing to share).

        Args:
            base_llm: The base model whose dependents to find.

        Returns:
            List[Llm]: Dependent assistants ordered by id (possibly empty).
        """
        if not base_llm.link:
            return []
        return (
            self.db.query(Llm)
            .filter(
                Llm.id != base_llm.id,
                Llm.is_attached_to_kb.is_(True),
                Llm.link == base_llm.link,
            )
            .order_by(Llm.id)
            .all()
        )

    def get_weight_siblings(self, llm: Llm) -> List[Llm]:
        """The other local rows that share this model's weights folder
        (COPIED ``link``, #209), the base model first.

        The rows a shared inference child can be re-keyed to when ``llm`` is
        deleted while the weights survive (#755). Empty when the model has no
        link, or when nothing else points at it (an orphaned assistant).

        Args:
            llm: The model whose weight siblings to find.

        Returns:
            List[Llm]: Siblings ordered base first, then by id (possibly empty).
        """
        if not llm.link:
            return []
        return (
            self.db.query(Llm)
            .filter(Llm.id != llm.id, Llm.local == 1, Llm.link == llm.link)
            .order_by(Llm.is_attached_to_kb.asc(), Llm.id)
            .all()
        )

    def count_conversations(self, llm_id: int) -> int:
        """Number of conversations currently bound to this model, the
        ephemeral ones (#428) left out: the user never finds them again.

        Args:
            llm_id: The model id to count conversations for.

        Returns:
            int: Count of conversations with this llm_id.
        """
        from src.entities.Conversation import Conversation

        return (
            self.db.query(Conversation)
            .filter(Conversation.llm_id == llm_id, Conversation.ephemeral.is_(False))
            .count()
        )

    def update(self, llm: Llm, **kwargs) -> Llm:
        """Update LLM fields (partial update).

        Args:
            llm: LLM entity to update.
            **kwargs: Fields to update (e.g., name="New Name", local=1).

        Returns:
            Llm: Updated LLM entity (not yet committed, use flush()).
        """
        logger.info(f"Updating LLM {llm.id}: {kwargs}")
        for key, value in kwargs.items():
            if hasattr(llm, key):
                setattr(llm, key, value)
        self.db.flush()
        self.db.refresh(llm)
        return llm

    def delete(self, llm: Llm) -> None:
        """Delete LLM entity and optionally clean up local files.

        Args:
            llm: LLM entity to delete.

        Note:
            Does not commit. Caller must handle db.commit() and file cleanup.
        """
        logger.info(f"Deleting LLM {llm.id}: {llm.name}")

        self.db.delete(llm)
        self.db.flush()


class Model_Defaults_Repository:
    """Data access for the conversation defaults saved per model (#609).

    Mutations are flushed, not committed: the caller owns the transaction.
    """

    def __init__(self, db: Session):
        self.db = db

    def get(self, llm_id: int) -> Optional[ModelDefaults]:
        """The row saved for ``llm_id``, or None when nothing was ever saved."""
        return self.db.get(ModelDefaults, llm_id)

    def save(self, llm_id: int, values: dict) -> ModelDefaults:
        """Write ``values`` (field -> value, None clears) into the row of
        ``llm_id``, creating it first when it does not exist.

        The row is created with ``INSERT ... ON CONFLICT DO NOTHING``, so two
        concurrent first saves for the same model both land on one row.
        Values are validated by the entity (``ValueError`` on a value off its
        scale).
        """
        self.db.execute(pg_insert(ModelDefaults).values(llm_id=llm_id).on_conflict_do_nothing())
        row = self.db.get(ModelDefaults, llm_id, populate_existing=True)
        for field, value in values.items():
            setattr(row, field, value)
        self.db.flush()
        return row


class Download_Job_Repository:
    """Repository for DownloadJob entity database operations.

    Handles all CRUD operations and queries for download job tracking, including
    status updates, progress monitoring, and cleanup operations.

    Attributes:
        db: SQLAlchemy database session (injected by FastAPI).

    Example:
        >>> job_repo = Download_Job_Repository(db)
        >>> job = job_repo.create(remote_model_id="meta-llama/...", status="pending")
    """

    def __init__(self, db: Session):
        """Initialize repository with database session.

        Args:
            db: SQLAlchemy session for database operations.
        """
        self.db = db
        logger.debug("Initializing Download_Job_Repository")

    def get_by_id(self, job_id: int) -> Optional[DownloadJobModel]:
        """Retrieve download job by primary key.

        Args:
            job_id: ID of the download job.

        Returns:
            DownloadJobModel if found, None otherwise.
        """
        logger.debug(f"Retrieving download job by ID: {job_id}")
        return self.db.query(DownloadJobModel).filter(DownloadJobModel.id == job_id).first()

    def get_most_recent_active(self, max_age_seconds: int = 60) -> Optional[DownloadJobModel]:
        """Retrieve most recent active download job (for single-download UI polling).

        Finds the most recently updated job with status "running" or "pending" within
        the specified time window.

        Args:
            max_age_seconds: Maximum age in seconds (default 60).

        Returns:
            DownloadJobModel if found, None otherwise.
        """
        logger.debug(f"Retrieving most recent active job (max age: {max_age_seconds}s)")
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=max_age_seconds)

        return (
            self.db.query(DownloadJobModel)
            .filter(DownloadJobModel.status.in_(["running", "pending"]))
            .filter(DownloadJobModel.updated_at >= cutoff)
            .order_by(DownloadJobModel.updated_at.desc())
            .first()
        )

    def has_unfinished(self) -> bool:
        """Whether a download is pending or running, whatever its last
        progress write (the start of the app ends the ones it finds)."""
        return self.db.query(
            self.db.query(DownloadJobModel)
            .filter(DownloadJobModel.status.in_(["running", "pending"]))
            .exists()
        ).scalar()

    def update_under_way(self, llm_id: int) -> Optional[DownloadJobModel]:
        """The update that still needs the model ``llm_id``, as the one it
        replaces or as the one it installs: its download runs, its move is
        about to, or its deletion of the old model waits. An update that gave
        up (``update_error_code``) needs neither."""
        return (
            self.db.query(DownloadJobModel)
            .filter(
                DownloadJobModel.update_of_llm_id.is_not(None),
                or_(
                    DownloadJobModel.update_of_llm_id == llm_id,
                    DownloadJobModel.local_model_id == llm_id,
                ),
                DownloadJobModel.update_state.in_([UPDATE_PENDING, UPDATE_MOVED]),
                DownloadJobModel.update_error_code.is_(None),
                DownloadJobModel.status.in_(["pending", "running", "completed"]),
            )
            .first()
        )

    def create(
        self,
        remote_model_id: str,
        local_model_id: int,
        remote_model_link: str,
        temp_local_model_link: str,
        final_local_model_link: str,
        status: str = "pending",
        update_of_llm_id: Optional[int] = None,
        update_keep_old: bool = False,
    ) -> DownloadJobModel:
        """Create a new download job record.

        Args:
            remote_model_id: HuggingFace repo ID.
            local_model_id: Database ID of temp LLM entry.
            remote_model_link: HuggingFace URL.
            temp_local_model_link: Temp directory path.
            final_local_model_link: Final directory path.
            status: Initial job status (default "pending").
            update_of_llm_id: The installed model this download updates.
            update_keep_old: Keep that model once the update succeeded.

        Returns:
            DownloadJobModel: Created job entity (not yet committed, use flush()).
        """
        logger.info(f"Creating download job for model: {remote_model_id}")
        job = DownloadJobModel(
            remote_model_id=remote_model_id,
            local_model_id=local_model_id,
            remote_model_link=remote_model_link,
            temp_local_model_link=temp_local_model_link,
            final_local_model_link=final_local_model_link,
            status=status,
            total_bytes=0.0,
            progress=0.0,
            update_of_llm_id=update_of_llm_id,
            update_keep_old=update_keep_old,
            update_state=UPDATE_PENDING if update_of_llm_id is not None else None,
        )
        self.db.add(job)
        self.db.flush()
        self.db.refresh(job)
        logger.info(f"Created download job {job.id}")
        return job

    def mark_cancelled_if_active(
        self, job_id: int, statuses: tuple = ("pending", "running")
    ) -> int:
        """Set the job ``cancelled`` if its status is still one of ``statuses``.

        One conditional UPDATE, so a job that ended meanwhile (completed,
        failed, cancelled by someone else) is never turned into a cancel; a
        cancel that found no transfer passes ``("pending",)`` only, so a job
        whose task claimed it meanwhile is not cancelled behind its transfer's
        back. Returns the rows written (0 or 1). Does not commit.
        """
        return (
            self.db.query(DownloadJobModel)
            .filter(
                DownloadJobModel.id == job_id,
                DownloadJobModel.status.in_(list(statuses)),
            )
            .update({"status": "cancelled"}, synchronize_session=False)
        )

    def cleanup_job_files(self, job: DownloadJobModel) -> None:
        """Clean up temporary and final model files for failed/cancelled job.

        Args:
            job: Download job with file paths to clean up.

        Note:
            Removes files from disk but does not modify database records.
        """
        logger.info(f"Cleaning up files for job {job.id}")

        def _remove(kind: str, path) -> None:
            if not path or not os.path.exists(str(path)):
                return
            left = remove_tree_reporting(path)
            if left:
                # Say so. Startup's orphan sweep reclaims temp_* directories on
                # the next launch, so the bytes are not lost forever -- but a
                # session that cancels several large downloads holds on to all
                # of them, and claiming success hid that entirely.
                logger.warning(
                    f"Could not remove {kind} for job {job.id}: {path} "
                    f"({left} bytes still on disk; startup cleanup will reclaim it)"
                )
            else:
                logger.debug(f"Removed {kind}: {path}")

        # Clean temp directory
        if job.temp_local_model_link and job.temp_local_model_link != "":
            _remove("temp directory", job.temp_local_model_link)

            # Also check for temp_{id} pattern if not already in path
            if "temp" not in job.temp_local_model_link and job.local_model_id:
                _remove("temp fallback", config.LLM_DIR / f"temp_{job.local_model_id}")

        # Clean final directory
        if job.final_local_model_link and job.final_local_model_link != "":
            _remove("final directory", job.final_local_model_link)


def detect_supports_tools(local_path: Optional[str]) -> Optional[bool]:
    """Static tool-calling capability for a freshly downloaded model (#84).

    Reads the model's chat template via the active engine. Returns None (the
    column stays unset) when the engine or path is unavailable, or on any
    failure, so a detection problem never blocks download finalization and the
    model simply routes through the systematic KB path until recomputed.
    """
    engine = config.LLM_Engine
    if engine is None or not local_path:
        return None
    try:
        return engine.compute_supports_tools(local_path)
    except Exception:
        logger.warning(f"tool-calling detection failed for {local_path}")
        return None


def detect_wire_tools(local_path: Optional[str]) -> Optional[bool]:
    """Verified tool-call wire capability via the active engine (#298).

    Whether the engine's local server actually parses this model's tool-call
    output into a structured call (per-model wire property, #273 matrix) —
    not just whether the template declares tools (``detect_supports_tools``).
    Tokenizer-level, no model load. Returns None (column stays unset -> the KB
    routing stays systematic) when the engine or path is unavailable, or on
    any failure, so detection never blocks download finalization or startup.
    """
    engine = config.LLM_Engine
    if engine is None or not local_path:
        return None
    try:
        return engine.compute_wire_tools(local_path)
    except Exception:
        logger.warning(f"wire tool-calling detection failed for {local_path}")
        return None


def detect_supports_vision(local_path: Optional[str]) -> Optional[bool]:
    """Static vision (image-input) capability via the active engine (#133).

    Deterministic, no model load (mmproj presence for llama.cpp, ``config.json``
    for MLX). Returns None when the engine/path is unavailable or detection
    fails; the runtime treats None as not vision-capable (#212): images are
    stripped and the user is notified unless the capability is an explicit True.
    """
    engine = config.LLM_Engine
    if engine is None or not local_path:
        return None
    try:
        return engine.model_supports_vision(local_path)
    except Exception:
        logger.warning(f"vision detection failed for {local_path}")
        return None


def sees_images(llm: Llm) -> Optional[bool]:
    """Whether ``llm`` reads images: a cloud model unless its provider said no
    (``CloudModel.sees_images``), a local one by its files."""
    if is_cloud(llm):
        return (llm.generation_hints or {}).get("images") is not False
    return detect_supports_vision(llm.link)


def detect_reads_one_image(local_path: Optional[str]) -> bool:
    """Whether the active engine sends this model one image per request
    (``BaseEngine.model_reads_one_image``)."""
    probe = getattr(config.LLM_Engine, "model_reads_one_image", None)
    return callable(probe) and bool(local_path) and probe(local_path) is True


# How long the capabilities of an installed model may take to read. A tokenizer
# loads in seconds; past this the read is stuck (#291, #313), and what waits
# for it goes on without.
CAPABILITY_READ_TIMEOUT_S = 120.0


def read_capabilities(local_path: Optional[str]) -> Dict[str, Optional[bool]]:
    """The three capabilities of the model on disk, each None when it could
    not be read. Blocking, at most ``CAPABILITY_READ_TIMEOUT_S``: a read that
    is stuck is left behind on its daemon thread, which holds nothing."""
    read: Dict[str, Any] = {}

    def probe() -> None:
        try:
            read["supports_tools"] = detect_supports_tools(local_path)
            # Verified wire capability (#298): does the engine's server
            # actually parse this model's tool calls? Gates agentic KB.
            read["supports_tools_wire"] = detect_wire_tools(local_path)
            read["supports_vision"] = detect_supports_vision(local_path)
        except Exception as e:
            read["failure"] = e

    thread = threading.Thread(target=probe, name="capability-read", daemon=True)
    thread.start()
    thread.join(CAPABILITY_READ_TIMEOUT_S)
    if thread.is_alive():
        logger.warning(
            f"Reading the capabilities of {local_path} took more than "
            f"{CAPABILITY_READ_TIMEOUT_S:g} s; going on without what it had not read"
        )
    found = dict(read)
    if "failure" in found:
        raise found["failure"]
    return {
        name: found.get(name)
        for name in ("supports_tools", "supports_tools_wire", "supports_vision")
    }


def update_db_with_progress(job_tracker, job_id: int, model_id: int) -> None:
    """Background thread function that polls DownloadTracker and persists progress to database.

    Runs in daemon thread (started by download_llm service). Loops at 1Hz polling job.percent,
    updates DownloadJobModel row with progress/ETA/elapsed time. On completion, sets
    status="completed" and llm.local=1. On exception, marks status="failed" and cleans
    up temp files and LLM entry.

    This function is repository-level because its only job is database interaction. It runs
    in a separate thread with its own SessionLocal() instance to avoid SQLAlchemy threading
    conflicts with the main request thread.

    Args:
        job_tracker: DownloadTracker instance to poll for progress state (from services.py).
        job_id: Database primary key of DownloadJobModel to update.
        model_id: LLM ID to mark local=1 on successful completion.

    Warning:
        Runs in separate thread - uses separate SessionLocal() instance to avoid
        SQLAlchemy threading conflicts. This is the ONLY place in the codebase where
        we create a session outside the FastAPI request lifecycle.

    Example:
        >>> import threading
        >>> from src.domains.llms.services import DownloadTracker
        >>> tracker = DownloadTracker()
        >>> threading.Thread(
        ...     target=update_db_with_progress,
        ...     args=(tracker, 42, 15),
        ...     daemon=True
        ... ).start()
    """
    session = SessionLocal()
    try:
        dbj = session.query(DownloadJobModel).get(job_id)
        llm = session.query(Llm).get(model_id)
        if not dbj or not llm:
            logger.error(f"DB row for job {job_id} or model {model_id} not found")
            return

        start_time = datetime.now(timezone.utc)
        # Loop until download completes or is cancelled
        while job_tracker.percent < 100.0:
            time.sleep(1)
            # Exit cleanly once the job was stopped: the user's cancel (the
            # cancel endpoint handles DB cleanup) or the backend's shutdown
            # (the download joins this thread before the database stops).
            if not job_tracker.should_continue():
                logger.info(f"Job {job_id} stopped, ending progress tracking")
                return
            dbj.total_bytes = job_tracker.total_bytes
            dbj.progress = job_tracker.percent
            dbj.total_time_elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()
            dbj.time_left = job_tracker.eta_seconds or 0.0
            # Checked again right before the write: a stop that landed while
            # it was prepared must not reach a database being stopped.
            if not job_tracker.should_continue():
                session.rollback()
                logger.info(f"Job {job_id} stopped, ending progress tracking")
                return
            session.commit()
            logger.debug(f"Job {job_id}: {dbj.progress:.2f}% complete")

        # Finalization (status=completed, local=1, supports_tools) is handled by
        # _run_download_task in its own session after download_llm returns. That
        # guarantees completion is recorded even if this thread's session hangs.
        logger.info(f"Job {job_id} progress tracking finished")

    except Exception as e:
        try:
            stopped = not job_tracker.should_continue()
        except Exception:
            stopped = False  # the tracker itself is what failed: a real failure
        if stopped:
            # The job was stopped while a write was in flight: the shutdown
            # stopped the database under it, or the cancel removed the row.
            # Not a failed download; whoever stopped the job owns its row.
            logger.info(f"Job {job_id} stopped during a progress write ({type(e).__name__})")
            return
        logger.exception(f"Job {job_id} failed during progress tracking")
        try:
            dbj.status = "failed"
            dbj.error_message = str(e)
            dbj.error_code = recorded_download_error_code(e)

            # Clean up temp files
            if dbj.temp_local_model_link:
                if os.path.exists(dbj.temp_local_model_link):
                    shutil.rmtree(dbj.temp_local_model_link, ignore_errors=True)
                if "temp" not in dbj.temp_local_model_link:
                    temp_fallback = config.LLM_DIR / f"temp_{model_id}"
                    if temp_fallback.exists():
                        shutil.rmtree(temp_fallback, ignore_errors=True)

            if dbj.final_local_model_link and os.path.exists(dbj.final_local_model_link):
                shutil.rmtree(dbj.final_local_model_link, ignore_errors=True)

            # Delete the temp LLM entry
            session.delete(llm)
            session.commit()

        except Exception as cleanup_error:
            logger.exception(f"Failed to cleanup after job {job_id} failure: {cleanup_error}")

    finally:
        session.close()
