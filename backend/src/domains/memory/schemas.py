"""Schemas of the memory routes (#578)."""

from datetime import datetime
from typing import Annotated, List

from pydantic import BaseModel, Field


class MemoryItem(BaseModel):
    """A memory as a list shows it: its id (its file's name), its title and
    when its file last changed (UTC)."""

    id: str
    title: str
    updated_at: datetime


class MemoryPage(BaseModel):
    """A page of a memory's list, the last changed first. ``total`` counts
    what the search found, over every page; ``page`` is the one returned (the
    last one when the page asked for is past it)."""

    items: List[MemoryItem]
    total: int
    page: int
    page_size: int


class MemoryDetail(MemoryItem):
    """A memory whole, and the ``revision`` an edit of it must carry."""

    detail: str
    revision: str


class MemoryUpdate(BaseModel):
    """The user's edit. ``revision``: the version it started from."""

    title: Annotated[str, Field(max_length=2000)]
    detail: Annotated[str, Field(max_length=200_000)]
    revision: Annotated[str, Field(max_length=64)]


class MemoriesForgotten(BaseModel):
    """What "Forget everything" sent to the Trash, and what could not go."""

    forgotten: int
    left: int


class MemoryFolder(BaseModel):
    path: str
