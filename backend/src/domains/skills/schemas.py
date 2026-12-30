"""Schemas of the skills routes (#542)."""

from typing import Annotated, List, Literal, Optional

from pydantic import BaseModel, Field


class SkillItem(BaseModel):
    """A skill as the Settings list it. ``problem``: why the folder is no skill
    the agent can use (a code, ``src.skills``), or None. ``files`` counts all
    of them, ``scripts`` those among them that are scripts."""

    name: str
    description: str
    origin: Literal["built_in", "imported", "conversation", "added"]
    enabled: bool
    problem: Optional[str] = None
    files: int
    scripts: int


class SkillList(BaseModel):
    items: List[SkillItem]


class SkillUpdate(BaseModel):
    enabled: bool


class SkillImport(BaseModel):
    """A skill to install from this computer: a folder or a zip. ``replace``:
    the installed skill of that name goes to the Trash, or the built-in one gives way."""

    path: Annotated[str, Field(min_length=1, max_length=4096)]
    replace: bool = False


class SkillsFolder(BaseModel):
    path: str
