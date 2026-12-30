"""A ``SKILL.md``: its frontmatter (``name``, ``description``) and its body.

People write these files by hand and for other tools, so reading never fails:
a frontmatter that is no YAML (a colon in a description, mostly) is read line
by line, and a skill without a description takes the first line of its body
that is no heading.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import yaml  # langchain-core requires it: the locks pin it

from src.memory.files import visible

# Past this a frontmatter is not parsed, only read line by line.
_MAX_FRONTMATTER_CHARS = 16 * 1024
_FRONTMATTER = re.compile(r"\s*---[ \t]*\n(.*?)(?:^|\n)---[ \t]*(?:\n|$)", re.DOTALL)
# A field with the indented lines that go on with it.
_FIELD = re.compile(r"^(name|description):[ \t]*(.*(?:\n[ \t]+.*|\n(?=\n))*)", re.MULTILINE)
_BLOCK = re.compile(r"[>|][-+\d]*[ \t]*(?:\n|$)")


@dataclass(frozen=True)
class Manifest:
    """``described``: the description is the frontmatter's own. The
    description is one line, without what does not show."""

    name: str
    description: str
    body: str
    described: bool = True


def _fields(text: str) -> dict:
    if len(text) <= _MAX_FRONTMATTER_CHARS:
        try:
            read = yaml.load(text, Loader=yaml.BaseLoader)  # every value stays a text
        except (yaml.YAMLError, RecursionError, ValueError):
            read = None  # read line by line below
        if isinstance(read, dict):
            return {k: v for k, v in read.items() if isinstance(k, str) and isinstance(v, str)}
    return {k: _BLOCK.sub("", v, count=1).strip().strip("\"'") for k, v in _FIELD.findall(text)}


def _shown(text: str) -> str:
    return " ".join(visible(text).split())


def _first_line(body: str) -> str:
    lines = (line.strip() for line in body.split("\n"))
    return next((line for line in lines if line and not line.startswith(("#", "---"))), "")


def read_manifest(text: str) -> Manifest:
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    head = _FRONTMATTER.match(text)
    fields = _fields(head.group(1)) if head else {}
    body = text[head.end() :].strip() if head else text.strip()
    description = _shown(fields.get("description", ""))
    return Manifest(
        name=" ".join(fields.get("name", "").split()),
        description=description or _shown(_first_line(body)),
        body=body,
        described=bool(description),
    )
