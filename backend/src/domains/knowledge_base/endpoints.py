"""REST API endpoints for Knowledge Base creation and RAG attachment to LLMs.

Atomic endpoints following REST principles. Each endpoint delegates business
logic to services.

Architecture:
    Endpoints -> Services -> Repository -> Database

Endpoints:
    GET  /knowledge_base/embedding-model - Embedding model state, size and use
    DELETE /knowledge_base/embedding-model - Delete the downloaded model
    GET  /knowledge_base/{llm_id}/status - Poll KB job status
    POST /knowledge_base/create - Create new KB assistant or update existing
"""

from typing import List
from fastapi import BackgroundTasks, Depends, APIRouter
from sqlalchemy.orm import Session

from src.database.core import get_db, SessionLocal
from src.domains.knowledge_base.services import KB_Service
from src.domains.knowledge_base.schemas import (
    EmbeddingModelDetails,
    KnowledgeBaseCreate,
    KnowledgeBaseResponse,
)
from src.core.logging import logger
from src.ingestion.embeddings import embedding_artifact_status, start_embedding_artifact_download
from src.core.exceptions import (
    AppBaseException,
    KnowledgeBaseNotFoundException,
    DatabaseException,
    InvalidInputException,
    NothingIndexedException,
    StateConflictException,
)
from fastapi import status as http_status


router = APIRouter(prefix="/knowledge_base", tags=["knowledge_base"])


# Declared BEFORE the parametric /{llm_id}/status so "embedding-model" is not
# captured as an llm_id (which would 422). The KB needs the e5 embedding
# artifact of the platform's backend (#146, #594): the snapshot downloaded on
# demand on macOS, the GGUF bundled in the Windows/Linux installers — the
# status reflects whichever the selected backend needs, so a fresh install
# whose artifact ships in the app is never gated on a pointless download.
@router.get("/embedding-model/status")
def get_embedding_model_status():
    """On-disk presence of the KB embedding artifact + any in-flight download."""
    return embedding_artifact_status()


@router.post("/embedding-model/download")
def post_embedding_model_download():
    """Kick off the embedding-model download in the background (idempotent).
    A no-op where the artifact ships with the installation."""
    return start_embedding_artifact_download()


@router.get("/embedding-model", response_model=EmbeddingModelDetails)
def get_embedding_model(db: Session = Depends(get_db)):
    """What the Settings show about the embedding model."""
    return KB_Service().embedding_model_details(db)


@router.delete("/embedding-model", response_model=EmbeddingModelDetails)
def delete_embedding_model(db: Session = Depends(get_db)):
    """Delete the downloaded embedding model (409 while it is in use by an
    indexing job or a download, and where it ships with the app)."""
    return KB_Service().delete_embedding_model(db)


@router.get("/{llm_id}/status")
def get_kb_job_status(llm_id: int, db: Session = Depends(get_db)):
    """Poll Knowledge Base job status with automatic cleanup for failed jobs.

    Args:
        llm_id: Specialized LLM ID created during KB creation.
        db: Database session.

    Returns:
        dict: status, status_updated_at, error_message, error_code,
        failed_files, files_by_reason (see ``KB_Service.get_kb_job_status``)

    Raises:
        KnowledgeBaseNotFoundException: If KB job not found.
        DatabaseException: If error fetching status.
    """
    service = KB_Service()

    try:
        status_data = service.get_kb_job_status(db, llm_id)
        return status_data

    except ValueError:
        # Polled by the UI: an absent job is a 404 the handler logs at INFO.
        raise KnowledgeBaseNotFoundException(llm_id)

    except Exception as e:
        raise DatabaseException("Error fetching KB job status", trace=str(e))


@router.post("/create", response_model=KnowledgeBaseResponse)
def create_knowledge_base(
    payload: KnowledgeBaseCreate, background_tasks: BackgroundTasks, db: Session = Depends(get_db)
):
    """Create new Knowledge Base assistant or update existing one.

    Decision tree:
    - If base LLM has NO KB attached: Create new specialized LLM + KB
    - If base LLM HAS KB attached: Update existing KB with new documents

    A background task then ingests the documents asynchronously (extraction →
    chunking → embeddings → vector store); the polled status endpoint reports
    progress and errors.

    Args:
        payload: Request body with selectedModel, modelName, description, paths.
        background_tasks: FastAPI background task queue.
        db: Database session.

    Returns:
        KnowledgeBaseResponse: msg and model_id

    Raises:
        InvalidInputException: If validation fails.
        KnowledgeBaseNotFoundException: If base LLM not found.
        DatabaseException: If KB creation fails.
    """
    # Validate payload
    if not payload.paths or not isinstance(payload.paths, list):
        raise InvalidInputException("paths (must be non-empty list)")

    if not payload.selectedModel:
        raise InvalidInputException("selectedModel")

    if not payload.modelName:
        raise InvalidInputException("modelName")

    logger.info(
        f"KB creation request: base_llm={payload.selectedModel}, "
        f"name={payload.modelName}, files={len(payload.paths)}"
    )

    service = KB_Service()

    try:
        # Check if base LLM has existing KB
        from src.domains.knowledge_base.repository import KB_Repository

        repo = KB_Repository()
        base_llm = repo.get_local_llm_by_id(db, payload.selectedModel)

        if not base_llm:
            raise KnowledgeBaseNotFoundException(payload.selectedModel)

        if base_llm.is_attached_to_kb:
            # Update existing KB
            logger.info(f"Updating existing KB for LLM {base_llm.id}")

            llm_id, kb_job_id = service.update_existing_kb(
                db=db, base_llm_id=base_llm.id, file_paths=payload.paths
            )

            # Queue background task for update
            background_tasks.add_task(
                _run_kb_update_task, kb_job_id=kb_job_id, file_paths=payload.paths
            )

            return KnowledgeBaseResponse(
                msg="Knowledge Base is being updated with new documents.", model_id=llm_id
            )

        else:
            # Create new KB assistant. Refuse a name already carried by any
            # installed model (#317): two identical names are indistinguishable
            # in every picker. The update path above never reads the name, so
            # updating an assistant with its own (existing) name stays valid.
            duplicate = repo.get_local_llm_by_name(db, payload.modelName)
            if duplicate:
                raise StateConflictException(
                    f"A local model named '{payload.modelName.strip()}' already "
                    "exists. Choose a different assistant name.",
                    status_code=http_status.HTTP_409_CONFLICT,
                )

            logger.info(f"Creating new KB assistant from base LLM {base_llm.id}")

            llm_id, kb_job_id = service.create_kb_assistant(
                db=db,
                base_llm_id=base_llm.id,
                model_name=payload.modelName,
                description=payload.description or "",
                file_paths=payload.paths,
            )

            # Queue background task for creation
            background_tasks.add_task(
                _run_kb_creation_task, kb_job_id=kb_job_id, file_paths=payload.paths
            )

            return KnowledgeBaseResponse(
                msg="Knowledge Base Assistant is being created.", model_id=llm_id
            )

    except AppBaseException:
        raise

    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise KnowledgeBaseNotFoundException(payload.selectedModel)

    except Exception as e:
        raise DatabaseException("Error creating Knowledge Base Assistant", trace=str(e))


def _log_task_failure(kind: str, kb_job_id: int, error: Exception) -> None:
    """The task boundary's record of a job that ended in an exception.

    Nobody awaits a BackgroundTask, so this record is the only trace of the
    failure in the log; the job row already says "failed" to the polling UI.
    A job that indexed nothing only because of the user's files (scans, empty
    or invalid files, each already named at its own level) is an expected
    outcome: one INFO line. When a file failed for an internal cause, that
    file's own ERROR carries the traceback that matters; the job's outcome is
    an ERROR without one (it would only point at the raise). Anything else is
    an ERROR with the traceback.
    """
    if isinstance(error, NothingIndexedException):
        if error.has_internal_failures:
            logger.error(f"KB {kind} task failed for job {kb_job_id}: {error}")
        else:
            logger.info(f"KB {kind} job {kb_job_id} indexed nothing: {error}")
        return
    logger.error(f"KB {kind} task failed for job {kb_job_id}: {error}", exc_info=error)


def _run_kb_creation_task(kb_job_id: int, file_paths: List[str]) -> None:
    """Background task: ingest documents and index them into the vector store.

    Args:
        kb_job_id: KBJob ID to track progress.
        file_paths: List of file paths to process.
    """
    db = SessionLocal()
    service = KB_Service()

    try:
        service.process_and_index_documents(
            db=db, kb_job_id=kb_job_id, file_paths=file_paths, is_update=False
        )
    except Exception as e:
        _log_task_failure("creation", kb_job_id, e)
    finally:
        db.close()


def _run_kb_update_task(kb_job_id: int, file_paths: List[str]) -> None:
    """Background task: ingest new documents into the existing KB.

    Args:
        kb_job_id: KBJob ID to track progress.
        file_paths: List of new file paths to add.
    """
    db = SessionLocal()
    service = KB_Service()

    try:
        service.process_and_index_documents(
            db=db, kb_job_id=kb_job_id, file_paths=file_paths, is_update=True
        )
    except Exception as e:
        _log_task_failure("update", kb_job_id, e)
    finally:
        db.close()
