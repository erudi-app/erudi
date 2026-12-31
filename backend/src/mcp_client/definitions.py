"""What Erudi keeps of what a server says of itself and of its tools (#543).

Read once per listing, before anything is stored: the turns, ``/context`` and the screens then
take it as it is. **A server's words are untrusted**, and so is the size of what it sends:

* a text is cut before it is cleaned (``plain_text.one_line``);
* a schema keeps what describes the arguments: their names, types, choices, descriptions, and
  the formats the engines have a grammar for (``FORMATS``; ``json-schema-to-grammar``). The
  other limits are said in words at the end of the description (``LIMITS``), since a grammar
  the engine cannot build refuses the whole request. Patterns are dropped: the server checks;
* a ``$ref`` is replaced by what it names, once on a path. Whatever is read costs: a schema is
  cut where it has spent ``MAX_CHARS``, and the tools that come once the listing has spent
  ``LISTING_CHARS`` are left out;
* the result has a shape the engines and the online providers all take (``_shaped``);
* names and choices cannot be rewritten without breaking the call: a tool with one that could
  pass for a marker of a chat template is left out (:class:`UnreadableTool`).
"""

from __future__ import annotations

import json
import urllib.parse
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
MAX_REFERENCE_CHARS = 500

#: What one schema, then a whole listing, may cost: about the characters of what is kept.
MAX_CHARS = 32_000
LISTING_CHARS = 640_000
#: The part of it for each node and each reference followed: the JSON around the words.
NODE_CHARS = 40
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


class Listing:
    """The tools of one listing (the library's ``Tool``), page after page, as Erudi keeps them."""

    def __init__(self):
        self._left = LISTING_CHARS
        #: Set when nobody waits for the listing any more: its thread ends at the next tool.
        self.given_up = False

    def read(self, tools: Iterable[Any]) -> list[ListedTool]:
        """Blocking."""
        kept, left_out = [], 0
        for tool in tools:
            if self.given_up:
                break
            try:
                kept.append(self._readable(tool))
            except UnreadableTool:
                left_out += 1
        if left_out:
            logger.warning(f"{left_out} tool(s) of an MCP server left out: past the limits")
        return kept

    def _readable(self, tool: Any) -> ListedTool:
        if not tool.name or len(tool.name) > MAX_NAME_CHARS or not is_plain(tool.name):
            raise UnreadableTool("name")
        if self._left <= 0:
            raise UnreadableTool("listing")
        try:
            size = len(json.dumps(tool.inputSchema, allow_nan=False))
        except ValueError as exc:
            # Infinity or NaN, which the library reads and the database refuses.
            raise UnreadableTool("number") from exc
        if size > MAX_SCHEMA_CHARS:
            raise UnreadableTool("schema")
        reading = _Reading(tool.inputSchema)
        schema = reading.arguments()
        self._left -= reading.spent
        hints = tool.annotations
        return ListedTool(
            name=tool.name,
            description=short_line(tool.description or "", DESCRIPTION_CHARS),
            input_schema=schema,
            read_only=hints.readOnlyHint if hints else None,
            destructive=hints.destructiveHint if hints else None,
        )


class _Reading:
    """One schema, read within ``MAX_CHARS``. Everything that is gone through is counted, what
    is dropped included, and nothing is gone through once they are spent."""

    def __init__(self, root: Mapping):
        self._root = root
        self.spent = 0

    def arguments(self) -> dict:
        """The schema of a tool's arguments: an object, with nothing beside its properties."""
        found = self._node(self._root, 0, frozenset())
        found = _shaped({**found, "properties": found.get("properties", {})})
        kept = {name: found[name] for name in ("properties", "required") if name in found}
        return {"type": "object", **kept}

    def _spend(self, chars: int) -> bool:
        """Whether there was that much left."""
        self.spent += chars
        return self.spent <= MAX_CHARS

    def _node(self, node: Any, depth: int, open_references: frozenset) -> dict:
        if not self._spend(NODE_CHARS):
            return ANYTHING
        while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
            reference = node["$ref"]
            if reference in open_references:
                return ANYTHING
            named = self._named(reference)
            if not self._spend(NODE_CHARS + len(reference) + len(node) + len(named)):
                return ANYTHING
            open_references |= {reference}
            node = {**named, **{key: value for key, value in node.items() if key != "$ref"}}
        if not isinstance(node, Mapping) or depth > MAX_DEPTH:
            return ANYTHING

        def each(parts: Iterable):
            """The parts there is still room for."""
            for part in parts:
                if self.spent >= MAX_CHARS:
                    return
                yield part

        def inside(part: Any) -> dict:
            return self._node(part, depth + 1, open_references)

        kept = self._words(node)
        if isinstance(node.get("properties"), Mapping):
            kept["properties"] = {
                self._name(name): _shaped(inside(value))
                for name, value in each(node["properties"].items())
            }
        if "items" in node:
            kept["items"] = _shaped(inside(node["items"]))
        for choice in ("anyOf", "oneOf"):
            if isinstance(node.get(choice), list):
                options = [_shaped(inside(option)) for option in each(node[choice])]
                # All of them or none, like any choice (``_all_of``).
                if options and len(options) == len(node[choice]):
                    kept["anyOf"] = options
        if isinstance(node.get("allOf"), list):
            for part in each(node["allOf"]):
                _merge(kept, inside(part))
        return kept or ANYTHING

    def _words(self, node: Mapping) -> dict:
        """What a node says of itself."""
        kept: dict = {}
        types = node.get("type")
        if isinstance(types, str) and types in TYPES:
            kept["type"] = types
        elif known := self._all_of(types, lambda name: isinstance(name, str) and name in TYPES):
            kept["type"] = list(dict.fromkeys(known))
        if choices := self._all_of(node.get("enum"), _is_scalar):
            kept["enum"] = [_exact(value) for value in choices]
        if "const" in node and _is_scalar(node["const"]):
            kept["const"] = self._name(node["const"])
        if required := self._all_of(
            node.get("required"), lambda name: isinstance(name, str) and is_plain(name)
        ):
            kept["required"] = required
        if isinstance(node.get("format"), str) and node["format"] in FORMATS:
            kept["format"] = node["format"]
        said = node.get("description")
        words = [self._line(said, ARGUMENT_DESCRIPTION_CHARS)] if isinstance(said, str) else []
        limits = [
            f"{name}: {self._line(str(node[name]), 60)}"
            for name in LIMITS
            if name not in kept and name in node and _is_scalar(node[name])
        ]
        if limits:
            words.append(f"({one_line(', '.join(limits), LIMITS_CHARS)})")
        if any(words):
            kept["description"] = " ".join(word for word in words if word)
        return kept

    def _line(self, text: str, limit: int) -> str:
        """``short_line``, counted by what it reads too: characters that do not show cost."""
        line = short_line(text, limit)
        self._spend(max(len(line), min(len(text), 4 * limit) // 4))
        return line

    def _all_of(self, values: Any, wanted) -> list:
        """Those of a list that are ``wanted``. None when the list is too long for what is
        left: a part of the choices would forbid the others."""
        if not isinstance(values, list):
            return []
        room = self._spend(sum(len(str(value)) + 4 for value in values))
        return [value for value in values if wanted(value)] if room else []

    def _name(self, value: Any) -> Any:
        self._spend(len(str(value)))
        return _exact(value)

    def _named(self, reference: str) -> Mapping:
        """What a ``#/$defs/Name`` reference (a JSON pointer) names, nothing for any other kind."""
        node: Any = self._root
        if not reference.startswith("#/") or len(reference) > MAX_REFERENCE_CHARS:
            return {}
        for step in urllib.parse.unquote(reference[2:]).split("/"):
            step = step.replace("~1", "/").replace("~0", "~")
            if isinstance(node, list) and step.isdecimal() and int(step) < len(node):
                node = node[int(step)]
            else:
                node = node.get(step) if isinstance(node, Mapping) else None
        return node if isinstance(node, Mapping) else {}


def _exact(value: Any) -> Any:
    """A name or a choice, as the server needs it back."""
    if isinstance(value, str) and not is_plain(value):
        raise UnreadableTool("choice")
    return value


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


def _shaped(node: dict) -> dict:
    """A whole node in the shape the grammars read and the strict providers take: no ``anyOf``
    beside ``properties`` (its arguments join them), no array without ``items``, nothing required
    that is not there."""
    if "properties" in node and "anyOf" in node:
        node = {**node, "properties": _joined(node["properties"], node["anyOf"])}
        del node["anyOf"]
    if "array" in node.get("type", ()) and "items" not in node:
        node = {**node, "items": ANYTHING}
    if "required" in node:
        known = node.get("properties", {})
        required = [name for name in node["required"] if name in known]
        node = {**node, "required": required}
        if not required:
            del node["required"]
    return node or ANYTHING


def _joined(properties: Mapping, options: Iterable[Mapping]) -> dict:
    """``properties`` with those of every option; one that several define is any of theirs."""
    found: dict = {}
    for option in options:
        for name, value in option.get("properties", {}).items():
            meanings = found.setdefault(name, [])
            if name not in properties and value not in meanings:
                meanings.append(value)
    joined = {name: v[0] if len(v) == 1 else {"anyOf": v} for name, v in found.items() if v}
    return {**properties, **joined}


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))
