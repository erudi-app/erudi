"""What Erudi keeps of what a server says of itself and of its tools (#543).

Read once per listing, before anything is stored: the turns, ``/context`` and the screens then
take it as it is. **A server's words are untrusted**, and so is the size of what it sends:

* a text is cut before it is cleaned (``plain_text.one_line``);
* a schema keeps what describes the arguments: their names, types, choices, descriptions, and
  the formats the engines have a grammar for (``FORMATS``; ``json-schema-to-grammar``). The
  other limits are said in words at the end of the description (``LIMITS``), since a grammar
  the engine cannot build refuses the whole request. Patterns are dropped: the server checks;
* a ``$ref`` is replaced by what it names, once on a path, and the whole reading has a budget
  (``MAX_NODES``, ``MAX_CHARS``): what is past it can be anything;
* names and choices cannot be rewritten without breaking the call: a tool with one that could
  pass for a marker of a chat template is left out (:class:`UnreadableTool`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

from src.agents.plain_text import is_plain, one_line
from src.core.logging import logger

MAX_TOOLS = 200
MAX_SCHEMA_CHARS = 64 * 1024
MAX_NAME_CHARS = 128
INSTRUCTIONS_CHARS = 600
DESCRIPTION_CHARS = 1024
ARGUMENT_DESCRIPTION_CHARS = 300
LIMITS_CHARS = 200

MAX_NODES = 400
MAX_CHARS = 32_000
MAX_DEPTH = 6

TYPES = frozenset({"string", "number", "integer", "boolean", "array", "object", "null"})
FORMATS = frozenset({"date", "time", "date-time", "uuid"})
LIMITS = (
    "format",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "default",
)
#: An argument nothing is said of. Not ``{}``, which the grammars read as an object.
ANYTHING = {"description": "any value"}


class UnreadableTool(ValueError):
    """A tool the model cannot be given."""


@dataclass(frozen=True)
class ListedTool:
    """A tool as it is stored and given to the model."""

    name: str
    description: str
    input_schema: dict
    read_only: Optional[bool]
    destructive: Optional[bool]


def short_line(text: str, limit: int) -> str:
    """``one_line`` of a text of any length: cut first, since cleaning reads it all."""
    return one_line(text[: 4 * limit], limit)


def readable_tools(tools: Iterable[Any]) -> list[ListedTool]:
    """The tools of a listing (the library's ``Tool``) as Erudi keeps them. Blocking."""
    kept, left_out = [], 0
    for tool in tools:
        try:
            kept.append(_readable(tool))
        except UnreadableTool:
            left_out += 1
    if left_out:
        logger.warning(f"{left_out} tool(s) of an MCP server left out: past the limits")
    return kept


def _readable(tool: Any) -> ListedTool:
    if not tool.name or len(tool.name) > MAX_NAME_CHARS or not is_plain(tool.name):
        raise UnreadableTool("name")
    if len(json.dumps(tool.inputSchema)) > MAX_SCHEMA_CHARS:
        raise UnreadableTool("schema")
    hints = tool.annotations
    return ListedTool(
        name=tool.name,
        description=short_line(tool.description or "", DESCRIPTION_CHARS),
        input_schema=plain_schema(tool.inputSchema),
        read_only=hints.readOnlyHint if hints else None,
        destructive=hints.destructiveHint if hints else None,
    )


def plain_schema(schema: Mapping[str, Any]) -> dict:
    """The schema of a tool's arguments as the module docstring says."""
    found = _Reading(schema).node(schema, 0, frozenset())
    # A choice between whole sets of arguments goes too: the cloud services refuse
    # the request over one, and the server checks it.
    return {
        **{key: value for key, value in found.items() if key not in ("description", "anyOf")},
        "type": "object",
        "properties": found.get("properties", {}),
    }


class _Reading:
    def __init__(self, root: Mapping):
        self._root = root
        self._nodes = MAX_NODES
        self._chars = MAX_CHARS

    def node(self, node: Any, depth: int, open_references: frozenset) -> dict:
        while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
            reference = node["$ref"]
            if reference in open_references:
                return ANYTHING
            open_references |= {reference}
            beside = {key: value for key, value in node.items() if key != "$ref"}
            node = {**self._named(reference), **beside}
        if not isinstance(node, Mapping) or depth > MAX_DEPTH:
            return ANYTHING
        if self._nodes <= 0 or self._chars <= 0:
            return ANYTHING
        self._nodes -= 1

        def inside(part: Any) -> dict:
            return self.node(part, depth + 1, open_references)

        kept = self._words(node)
        if isinstance(node.get("properties"), Mapping):
            kept["properties"] = {
                self._name(name): inside(value) for name, value in node["properties"].items()
            }
        if "items" in node:
            kept["items"] = inside(node["items"])
        for choice in ("anyOf", "oneOf"):
            if isinstance(node.get(choice), list) and node[choice]:
                kept["anyOf"] = [inside(option) for option in node[choice][:MAX_NODES]]
        if isinstance(node.get("allOf"), list):
            for part in node["allOf"][:MAX_NODES]:
                _merge(kept, inside(part))
        return kept or ANYTHING

    def _words(self, node: Mapping) -> dict:
        """What a node says of itself."""
        kept: dict = {}
        types = node.get("type")
        if isinstance(types, str) and types in TYPES:
            kept["type"] = types
        elif isinstance(types, list):
            known = [name for name in types if isinstance(name, str) and name in TYPES]
            if known:
                kept["type"] = known
        if isinstance(node.get("enum"), list):
            choices = [self._name(value) for value in node["enum"] if _is_scalar(value)]
            if choices:
                kept["enum"] = choices
        if "const" in node and _is_scalar(node["const"]):
            kept["const"] = self._name(node["const"])
        if isinstance(node.get("required"), list):
            kept["required"] = [n for n in node["required"] if isinstance(n, str) and is_plain(n)]
        if isinstance(node.get("format"), str) and node["format"] in FORMATS:
            kept["format"] = node["format"]
        said = node.get("description")
        words = [short_line(said, ARGUMENT_DESCRIPTION_CHARS)] if isinstance(said, str) else []
        limits = [
            f"{name}: {short_line(str(node[name]), 60)}"
            for name in LIMITS
            if name not in kept and name in node and _is_scalar(node[name])
        ]
        if limits:
            words.append(f"({one_line(', '.join(limits), LIMITS_CHARS)})")
        if any(words):
            kept["description"] = " ".join(word for word in words if word)
            self._chars -= len(kept["description"])
        return kept

    def _name(self, value: Any) -> Any:
        """A name or a choice, exactly as the server needs it back."""
        self._chars -= len(str(value))
        if isinstance(value, str) and not is_plain(value):
            raise UnreadableTool("choice")
        return value

    def _named(self, reference: str) -> Mapping:
        """What a ``#/$defs/Name`` reference names, nothing for any other kind."""
        node: Any = self._root
        if not reference.startswith("#/"):
            return {}
        for step in reference[2:].split("/"):
            node = node.get(step) if isinstance(node, Mapping) else None
        return node if isinstance(node, Mapping) else {}


def _merge(kept: dict, part: Mapping) -> None:
    """``part`` of an ``allOf`` added to what is kept: both hold."""
    if part is ANYTHING:
        return
    for key, value in part.items():
        if key == "properties":
            kept["properties"] = {**value, **kept.get("properties", {})}
        elif key == "required":
            kept["required"] = list(dict.fromkeys([*kept.get("required", ()), *value]))
        else:
            kept.setdefault(key, value)


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))
