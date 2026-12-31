"""What the agent may do without asking: modes, rules and the decision (#902).

Every tool call of a conversation turn is decided before it runs
(``src.agents.permission_middleware``), from two settings:

* the **mode** -- ``ask`` (the default), ``auto`` or ``never_ask`` -- the
  conversation's own when it set one, else the global one (Settings);
* the **rule** of the call's tool -- ``allow``, ``ask`` or ``refuse`` -- the
  conversation's own when it set one, else the global one, else the tool's
  default from ``PERMISSION_TOOLS``.

The decision (``decide``): a ``refuse`` rule refuses in every mode; an
``allow`` rule runs; an ``ask`` rule shows the approval card in ``ask`` mode,
runs in ``never_ask`` mode, and in ``auto`` mode runs without a card only when
the call's measured file effects touch nothing but files the agent created in
this conversation or files the user named in their messages -- a call without
file effects to measure (``effects=None``: every tool but the shell, and a
shell command that only reads or whose effects cannot be measured) is asked
as in ``ask`` mode.

The shell (``bash``) decides its own calls (``SELF_DECIDING_TOOLS``): its
effects exist only once the command ran on a mirror of the work folder
(``src.shell``), so the permission step lets the call through and the tool
decides from the measured effects, under the four file keys, pausing on its
own card when one asks (``src.shell.tool``).

``PERMISSION_TOOLS`` is data: a tool that joins the agent (the shell,
memory, skills) adds its entry -- its rule key, the tool names under it, its
default and its group -- and the decision, the routes and the screens take it
as it is. The tools of the MCP servers are not known here: a turn brings their
entries with it (``permission_of``; ``src.mcp_client.views``). A tool with no entry is under its own name with an ``ask`` default:
nothing new ever runs unasked by omission.

The sentence a card explains a call with is never written by a model: the
backend sends ``explanation(tool, args)`` -- a template key and its
parameters -- and the interface fills the template of that key in its
language (``permissions:explain.<key>``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

# The modes, as stored (user_settings.permission_mode, and
# conversations.permission_mode where NULL inherits the global one).
MODE_ASK = "ask"
MODE_AUTO = "auto"
MODE_NEVER_ASK = "never_ask"
PERMISSION_MODES = (MODE_ASK, MODE_AUTO, MODE_NEVER_ASK)
DEFAULT_PERMISSION_MODE = MODE_ASK

# The rules, as stored (permission_rules.decision).
RULE_ALLOW = "allow"
RULE_ASK = "ask"
RULE_REFUSE = "refuse"
RULE_DECISIONS = (RULE_ALLOW, RULE_ASK, RULE_REFUSE)

# What a rule key may look like: lowercase words, digits and the separators
# a family or an MCP tool uses (``files.delete``, ``mcp:github/create_issue``).
TOOL_KEY_PATTERN = re.compile(r"^[a-z0-9_][a-z0-9_.:/\-]{0,63}$")

# The rule groups the screens list rules under.
GROUP_FILES = "files"
GROUP_SEARCH = "search"
GROUP_MCP = "mcp"
GROUP_OTHER = "other"


# What a card asks about: a ``tool`` call, or a ``command`` (the shell).
KIND_TOOL = "tool"
KIND_COMMAND = "command"


@dataclass(frozen=True)
class PermissionTool:
    """One rule key: the tool names it covers, its default rule, the group
    the screens list it under, the argument its card explanation names
    (``None``: the generic sentence), and the kind of call it is (the card's
    title: "Allow this tool?" or "Allow this command?"). ``always_asks``: its
    rule is Ask or Refuse, never Allow, and no mode answers for the user.
    ``origin``: for a tool of an MCP server, the ``server``'s name and the
    server's own name for the ``tool``, which the screens show."""

    key: str
    tools: tuple
    default: str
    group: str
    explained_by: Optional[str] = None
    kind: str = KIND_TOOL
    always_asks: bool = False
    origin: Optional[Mapping[str, str]] = None


# The shell's tool: decided by its own measured effects, under the file keys.
SHELL_TOOL = "bash"
SELF_DECIDING_TOOLS = frozenset({SHELL_TOOL})

PERMISSION_TOOLS: tuple = (
    # The shell's five keys: no tool name maps to them (the shell decides
    # which applies from what a command does, ``src.shell.effects``).
    PermissionTool("files.read", (), RULE_ALLOW, GROUP_FILES, kind=KIND_COMMAND),
    PermissionTool("files.create", (), RULE_ALLOW, GROUP_FILES, kind=KIND_COMMAND),
    PermissionTool("files.move", (), RULE_ASK, GROUP_FILES, kind=KIND_COMMAND),
    PermissionTool("files.overwrite", (), RULE_ASK, GROUP_FILES, kind=KIND_COMMAND),
    PermissionTool("files.delete", (), RULE_ASK, GROUP_FILES, kind=KIND_COMMAND),
    PermissionTool("web_search", ("web_search",), RULE_ALLOW, GROUP_SEARCH, "query"),
    PermissionTool("knowledge_base", ("search_knowledge_base",), RULE_ALLOW, GROUP_SEARCH, "query"),
    # The memories (``src.memory``), written by commands of the shell too. The
    # global one asks: a page or a file the agent read could otherwise leave a
    # lasting instruction in every later conversation.
    PermissionTool("memory.conversation", (), RULE_ALLOW, GROUP_SEARCH, kind=KIND_COMMAND),
    PermissionTool("memory.global", (), RULE_ASK, GROUP_SEARCH, kind=KIND_COMMAND),
    # A skill is a lasting instruction in every conversation, which may carry
    # scripts: installing one always asks (``src.skills.shelf``).
    PermissionTool("skill.install", (), RULE_ASK, GROUP_OTHER, kind=KIND_COMMAND, always_asks=True),
    PermissionTool("calculator", ("calculator",), RULE_ALLOW, GROUP_OTHER, "expression"),
)

_BY_KEY = {entry.key: entry for entry in PERMISSION_TOOLS}
_BY_TOOL = {tool: entry for entry in PERMISSION_TOOLS for tool in entry.tools}


# How long a recorded identifier may be (``tool_approvals``: the thread's
# message id, the call id and the tool name are ``String(128)``).
RECORDED_ID_LENGTH = 128


def recorded_id(value: Any) -> str:
    """An identifier as ``tool_approvals`` stores it and is looked up by:
    the model's own string, cut at ``RECORDED_ID_LENGTH``. A model writes
    the call ids and the names, so nothing bounds them before this."""
    return str(value or "")[:RECORDED_ID_LENGTH]


def tool_key_of(tool_name: str) -> str:
    """The rule key a tool is decided under: its entry's, else its own name
    (lowercased and cut at 64 characters, so two long names can share a key).
    An MCP tool never has a built-in's name (``src.mcp_client.views``). Only a tool the turn offers is ever decided: a name
    the model invented gets no key, no card and no rule (B1). The shell has
    no single key: its calls carry the key their effects fall under."""
    entry = _BY_TOOL.get(tool_name)
    if entry is not None:
        return entry.key
    return (tool_name or "").strip().lower()[:64] or "unknown"


def permission_of(tool: Any) -> Optional[PermissionTool]:
    """The entry a tool of the turn carries itself (an MCP one), or None."""
    return (getattr(tool, "metadata", None) or {}).get("permission")


def call_kind(tool_name: str) -> str:
    """The kind of a call of ``tool_name``: its entry's, ``tool`` without one;
    the shell's calls are commands."""
    if tool_name in SELF_DECIDING_TOOLS:
        return KIND_COMMAND
    entry = _BY_TOOL.get(tool_name)
    return entry.kind if entry is not None else KIND_TOOL


# The rule key of the knowledge base: its search tool, and the systematic
# retrieval a model without verified tool calls gets instead.
KNOWLEDGE_BASE_KEY = "knowledge_base"


def kb_retrieval_refused(
    conversation_rules: Mapping[str, str], global_rules: Mapping[str, str]
) -> bool:
    """Whether a Refuse rule stops the systematic retrieval of the knowledge
    base (the path with no tool call: the excerpts are read before the model
    runs). Allow and Ask keep it: attaching the knowledge base is the user's
    consent, and there is no call to ask about."""
    return effective_rule(KNOWLEDGE_BASE_KEY, conversation_rules, global_rules) == RULE_REFUSE


def shell_refused(conversation_rules: Mapping[str, str], global_rules: Mapping[str, str]) -> bool:
    """Whether no command can run: every file rule, reading included, is
    Refuse. The turn then does not offer the shell, whose description every
    request would carry for calls that are all refused."""
    return all(
        effective_rule(entry.key, conversation_rules, global_rules) == RULE_REFUSE
        for entry in PERMISSION_TOOLS
        if entry.group == GROUP_FILES
    )


def default_rule(tool_key: str) -> str:
    """A key's default rule: its entry's, ``ask`` for a key with none."""
    entry = _BY_KEY.get(tool_key)
    return entry.default if entry is not None else RULE_ASK


def always_asks(tool_key: str) -> bool:
    """Whether a call under this key asks in every mode, with no rule to allow it."""
    entry = _BY_KEY.get(tool_key)
    return entry is not None and entry.always_asks


def group_of(tool_key: str) -> str:
    entry = _BY_KEY.get(tool_key)
    return entry.group if entry is not None else GROUP_OTHER


def registered_keys() -> tuple:
    return tuple(entry.key for entry in PERMISSION_TOOLS)


def is_tool_key(value: Any) -> bool:
    return isinstance(value, str) and bool(TOOL_KEY_PATTERN.match(value))


def effective_mode(conversation_mode: Optional[str], global_mode: Optional[str]) -> str:
    """The conversation's mode when it set one, else the global one."""
    if conversation_mode in PERMISSION_MODES:
        return conversation_mode
    if global_mode in PERMISSION_MODES:
        return global_mode
    return DEFAULT_PERMISSION_MODE


def effective_rule(
    tool_key: str,
    conversation_rules: Mapping[str, str],
    global_rules: Mapping[str, str],
    default: Optional[str] = None,
) -> str:
    """The conversation's rule for the key when it set one, else the global
    one, else the key's default (``default``, for a key the registry does not
    know)."""
    for rules in (conversation_rules, global_rules):
        decision = rules.get(tool_key)
        if decision == RULE_ALLOW and always_asks(tool_key):
            return RULE_ASK
        if decision in RULE_DECISIONS:
            return decision
    return default or default_rule(tool_key)


# The verdicts ``decide`` returns.
VERDICT_RUN = "run"
VERDICT_ASK = "ask"
VERDICT_REFUSE = "refuse"


@dataclass(frozen=True)
class FileEffects:
    """What a call does to files, as measured before it is applied (the
    shell fills it; no tool of today has any). Paths are compared as given,
    so the producer hands them in one normal form.

    An empty set means the measurement saw the call touch no file, and Auto
    runs it. A producer that cannot measure a call, or whose call has
    effects the measurement does not see (the network, a process it
    starts), passes ``effects=None`` instead, never an empty set: the call
    is then asked as in Ask mode."""

    paths: frozenset


@dataclass(frozen=True)
class AutoScope:
    """What Auto mode lets a call touch without asking: the files the agent
    created in this conversation and the files the user named in their
    messages."""

    created: frozenset = frozenset()
    named: frozenset = frozenset()


@dataclass(frozen=True)
class Verdict:
    """``run``, ``ask`` or ``refuse``, and what decided it: ``rule`` (the
    rule alone), ``never_ask`` or ``auto`` (an ``ask`` rule the mode let
    run), ``mode`` (an ``ask`` rule the mode asks for)."""

    action: str
    by: str


def named_covers(path: str, named) -> bool:
    """Whether the user named ``path`` in their messages: by its path in the
    work folder, or by a folder above it. A bare file name is a path at the
    folder's top: ``notes.txt`` names ``notes.txt``, never
    ``archive/notes.txt``."""
    for name in named:
        name = name.rstrip("/")
        if path == name or path.startswith(name + "/"):
            return True
    return False


def in_auto_scope(path: str, scope: AutoScope) -> bool:
    """Whether Auto mode lets a call touch ``path``: a file the agent created
    in this conversation and that is still the agent's version (exactly that
    path: a folder it created does not cover a file of the user's moved into
    it; the caller passes only the paths whose object is still the one the
    agent wrote), or one the user named."""
    return path in scope.created or named_covers(path, scope.named)


def decide(
    rule: str,
    mode: str,
    *,
    effects: Optional[FileEffects] = None,
    scope: Optional[AutoScope] = None,
) -> Verdict:
    """The decision for one call, pure: see the module docstring."""
    if rule == RULE_REFUSE:
        return Verdict(VERDICT_REFUSE, "rule")
    if rule == RULE_ALLOW:
        return Verdict(VERDICT_RUN, "rule")
    if mode == MODE_NEVER_ASK:
        return Verdict(VERDICT_RUN, "never_ask")
    if mode == MODE_AUTO and effects is not None:
        # An empty measurement touches no file and runs; a producer that
        # cannot measure passes None, which asks.
        scope = scope or AutoScope()
        if all(in_auto_scope(path, scope) for path in effects.paths):
            return Verdict(VERDICT_RUN, "auto")
    return Verdict(VERDICT_ASK, "mode")


@dataclass(frozen=True)
class PermissionSettings:
    """What decides a conversation's calls: its effective mode and the
    rules of both levels."""

    mode: str
    conversation_rules: dict
    global_rules: dict


@dataclass(frozen=True)
class StepRow:
    """A recorded call of a step that asked: its card, its call id, its
    status, the user's reason for a refusal and who decided it (``rule``,
    ``user``, or the gesture that settled the card)."""

    approval_id: str
    tool_call_id: str
    status: str
    reason: Optional[str] = None
    decided_by: Optional[str] = None


@dataclass(frozen=True)
class RecordedCall:
    """A call of a step that asked, as it is recorded: ``pending`` for an
    asked call, ``approved`` or ``refused`` (``decided_by`` ``rule``) for
    the others; ``position`` is its place among the step's recorded calls
    (what a card lists them by)."""

    tool_call_id: str
    tool_name: str
    tool_key: str
    args: dict
    status: str
    decided_by: Optional[str]
    position: int = 0
    # A shell command's measured effects, or what an MCP tool's sentence names
    # (``ToolApproval.effects``).
    effects: Optional[dict] = None


def explanation(tool_name: str, args: Any, effects: Optional[Mapping] = None) -> dict:
    """The card's sentence for a call, as a template key and its parameters
    (``permissions:explain.<key>``): the key's own template naming the
    argument its entry says, the generic one naming the tool otherwise. A
    shell command's card carries the sentences its measured effects gave
    (``effects``, as its row recorded them: ``src.shell.effects.sentences_of``):
    ``{"key": "shell", "params": {"where": ...}, "sentences": [...]}``
    (``params.folder``: the name of the folder the user chose; ``tool_keys``:
    every rule key it asks under, when there are several, since "Always
    allow" answers for all of them; ``memories``: the memories it adds or
    forgets, with the very text it would keep; ``skills``: the ones it installs,
    with their description and files). An MCP tool's names the tool and its
    server (``effects["mcp"]``, the entry's ``origin``)."""
    if tool_name in SELF_DECIDING_TOOLS and isinstance(effects, Mapping):
        params = {"where": effects.get("where") or ""}
        if effects.get("folder"):
            params["folder"] = effects["folder"]
        said = {
            "key": "shell",
            "params": params,
            "sentences": list(effects.get("sentences") or []),
        }
        for what in ("memories", "skills"):
            if effects.get(what):
                said[what] = list(effects[what])
        if len(effects.get("asked_keys") or []) > 1:
            said["tool_keys"] = list(effects["asked_keys"])
        return said
    if isinstance(effects, Mapping) and "mcp" in effects:
        return {"key": "mcp", "params": dict(effects["mcp"])}
    entry = _BY_TOOL.get(tool_name)
    if entry is not None and entry.explained_by and isinstance(args, Mapping):
        value = args.get(entry.explained_by)
        if isinstance(value, str) and value.strip():
            return {"key": entry.key, "params": {entry.explained_by: value}}
    return {"key": "generic", "params": {"tool": tool_name or ""}}


def rules_listing(
    stored: Mapping[str, str], *, include_defaults: bool, more: Iterable[PermissionTool] = ()
) -> list:
    """The rules a screen lists: every registered key and those of ``more``
    (the MCP tools) with its stored rule, else its default, when
    ``include_defaults``, then the stored keys of tools with no entry; only
    the stored ones otherwise. Registry order first."""
    entries = {entry.key: entry for entry in more}
    keys: list = [*registered_keys(), *entries] if include_defaults else []
    keys += [key for key in _ordered(stored) if key not in keys]
    listing = []
    for key in keys:
        decision = stored.get(key)
        if decision not in RULE_DECISIONS:
            if not include_defaults:
                continue
            decision = entries[key].default if key in entries else default_rule(key)
        entry = entries.get(key)
        listing.append(
            {
                "tool_key": key,
                "group": entry.group if entry else group_of(key),
                "decision": decision,
                "origin": entry.origin if entry else None,
            }
        )
    return listing


def _ordered(stored: Mapping[str, str]) -> Iterable[str]:
    registered = registered_keys()
    return [
        *(k for k in registered if k in stored),
        *sorted(k for k in stored if k not in registered),
    ]
