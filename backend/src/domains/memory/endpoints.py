"""Routes of the memories, for the user (#578), under ``/erudi/memory``.

Without ``conversation_id`` they are about the global memory; with it, about
that conversation's notes. The files are the only store (``src.memory.files``),
so what is read here is what the user's editor saved a moment ago, and an id
only ever names a file of the folder. The switches (``src.memory.access``) are
the agent's: the user reads and forgets their memories whatever they say.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from src.core.exceptions import (
    InvalidInputException,
    MemoryNotFoundException,
    StateConflictException,
)
from src.core.logging import logger
from src.database.core import get_db
from src.domains.conversations.repository import ConversationRepository
from src.domains.memory.schemas import (
    MemoriesForgotten,
    MemoryDetail,
    MemoryFolder,
    MemoryItem,
    MemoryPage,
    MemoryUpdate,
)
from src.launcher.runtime_paths import ensure_home_dir
from src.memory import files
from src.memory.access import global_folder, notes_folder

router = APIRouter(prefix="/memory", tags=["memory"])

PAGE_SIZE = 5


def memory_folder(
    conversation_id: Annotated[Optional[int], Query()] = None, db: Session = Depends(get_db)
) -> Path:
    """The folder a request is about; 404 for an unknown conversation, 409
    for an ephemeral one: a folder ``notes`` there is the agent's own work."""
    if conversation_id is None:
        return global_folder()
    conversation = ConversationRepository(db).get_conversation_by_id(conversation_id)
    if conversation.ephemeral:
        raise _refused("An ephemeral conversation has no memory.", "ephemeral")
    return notes_folder(conversation.workdir_id)


def _when(mtime_ns: int) -> datetime:
    return datetime.fromtimestamp(max(mtime_ns, 0) / 1e9, tz=timezone.utc)


def _detail(memory: files.Memory) -> MemoryDetail:
    return MemoryDetail(
        id=memory.id,
        title=memory.title,
        updated_at=_when(memory.mtime_ns),
        detail=memory.detail,
        editable=memory.editable,
        revision=memory.revision,
    )


def _refused(message: str, reason: str) -> StateConflictException:
    return StateConflictException(message, status_code=409, detail={"reason": reason})


async def _on_files(work, *args):
    """``work`` on the files, in a thread, its failures as the API's: 404,
    422, or a 409 whose ``detail.reason`` is ``changed`` (saved elsewhere
    since it was read), ``not_editable`` (the app could not write it back as it is),
    ``no_trash`` or ``in_use`` (the system refused: open in another program,
    read-only)."""
    try:
        return await run_in_threadpool(work, *args)
    except files.UnknownMemory as exc:
        raise MemoryNotFoundException() from exc
    except files.InvalidMemory as exc:
        raise InvalidInputException(f"Memory not saved: {exc}") from exc
    except files.ChangedMeanwhile as exc:
        raise _refused("The memory changed since it was read.", "changed") from exc
    except files.NotEditable as exc:
        raise _refused("This file cannot be edited in the app.", "not_editable") from exc
    except files.NoTrash as exc:
        raise _refused("The Trash of this disk keeps nothing.", "no_trash") from exc
    except OSError as exc:
        # The error's own text names the file, which is the user's.
        logger.warning(f"A memory's file could not be changed: {type(exc).__name__}")
        raise _refused("The file could not be changed.", "in_use") from exc


def _page(folder: Path, search: str, page: int, page_size: int) -> MemoryPage:
    everything = files.entries(folder)
    found = files.entries(folder, search) if search.strip() else everything
    page = min(page, max(1, -(-len(found) // page_size)))
    start = (page - 1) * page_size
    return MemoryPage(
        items=[
            MemoryItem(id=e.id, title=files.title_of(e), updated_at=_when(e.mtime_ns))
            for e in found[start : start + page_size]
        ],
        total=len(found),
        everything=len(everything),
        page=page,
        page_size=page_size,
    )


@router.get("/", response_model=MemoryPage)
async def list_memories(
    folder: Path = Depends(memory_folder),
    search: Annotated[str, Query(max_length=200)] = "",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=50)] = PAGE_SIZE,
):
    """A page of the memories, the last changed first. ``search`` keeps those
    whose title or detail holds it, whatever the case and the accents.

    Example:
        GET /erudi/memory/?search=report
        -> {"items": [{"id": "k3f9qz", "title": "Reports are quarterly",
            "updated_at": "2026-12-27T09:12:00Z"}], "total": 1, "everything": 9, "page": 1,
            "page_size": 5}
    """
    return await _on_files(_page, folder, search, page, page_size)


@router.delete("/", response_model=MemoriesForgotten)
async def forget_memories(folder: Path = Depends(memory_folder)):
    """ "Forget everything": every memory of the folder goes to the Trash."""
    forgotten, left = await _on_files(files.forget_all, folder)
    logger.info(f"Memories forgotten by the user: {forgotten}, left={left}")
    return MemoriesForgotten(forgotten=forgotten, left=left)


@router.post("/folder", response_model=MemoryFolder)
async def the_folder(folder: Path = Depends(memory_folder)):
    """The memories' folder, for "Open the folder". The global one is made if
    it does not exist yet, since a file the user puts there is a memory; a
    conversation's notes only exist once it has some (404)."""

    def make() -> Path:
        if folder == global_folder():
            ensure_home_dir()
            folder.mkdir(exist_ok=True)
        elif not folder.is_dir():
            raise files.UnknownMemory(folder.name)
        return folder

    return MemoryFolder(path=str(await _on_files(make)))


@router.get("/{memory_id}", response_model=MemoryDetail)
async def get_memory(memory_id: str, folder: Path = Depends(memory_folder)):
    """A memory whole, for the editor."""
    return _detail(await _on_files(files.read, folder, memory_id))


@router.put("/{memory_id}", response_model=MemoryDetail)
async def update_memory(
    memory_id: str, payload: MemoryUpdate, folder: Path = Depends(memory_folder)
):
    """Save the user's edit of the version ``revision`` names; a file saved
    elsewhere since is left as it is (409, ``changed``)."""
    memory = await _on_files(
        files.replace, folder, memory_id, payload.title, payload.detail, payload.revision
    )
    logger.info(f"Memory edited by the user: id={files.loggable_id(memory.id)}")
    return _detail(memory)


@router.delete("/{memory_id}", status_code=204)
async def forget_memory(memory_id: str, folder: Path = Depends(memory_folder)):
    """Send a memory to the Trash."""
    await _on_files(files.forget, folder, memory_id)
    logger.info(f"Memory forgotten by the user: id={files.loggable_id(memory_id)}")
