"""The permission step of a conversation turn (#902).

``_PermissionMiddleware`` decides every tool call of a conversation turn
before it runs (``src.agents.permissions.decide``), in two places:

* ``aafter_model`` (one graph node after the model): for the step the model
  just wrote, each call's verdict -- run, ask or refuse. When one asks, every
  call of the step is recorded in ``tool_approvals`` under one approval id
  (``pending`` for the asked ones, the rule's verdict for the others), then
  the turn pauses on ONE ``interrupt()`` for the whole step. The rows are the
  source of truth: on the resumed run the node runs again from its start,
  finds the rows of the step and takes each call's fate from its row (the
  card's route flips them before it resumes), and calls ``interrupt()`` again
  only while a row is still ``pending``. A row that says ``approved`` runs
  its call unless a Refuse rule now covers it (the rules are read again),
  any other status refuses it, and a call of an offered tool without a row
  is refused (fail closed).
* Only the calls of the tools the turn offers (``offered``) are decided: a
  call to any other name gets no row and no card, and goes to the tools
  node's unknown-tool error; for a command of the shell called as a tool, and
  not read as the ``bash`` call it means (``src.agents.tool_call_bound``), the
  error says how to call it.
* ``awrap_tool_call`` (around each call the tools node runs): a refused call
  never reaches its tool; it gets an error result in the tools node, so the
  results keep the order of the calls.

A tool that decides its own calls (``SELF_DECIDING_TOOLS``: the shell, whose
effects exist only once its command ran on a mirror) is left out of both
when the turn offers it: it gets no row here and reaches its tool, which
records its own row and pauses on its own card (``src.shell.tool``), in the
tools node, reading the rules again when it resumes. Its call is decided
here only when its id is shared with another offered call of the step: all
the calls under that id are refused, since the shell may ask and a card
could show only one of them.

The step also counts the turn's tool steps from the thread state (the
tool-calling AI messages after the last answer), which a resume keeps while
LangGraph's recursion budget starts again with every run: past
``max_hops`` it raises ``ToolHopLimitException``, which the runner ends like
its recursion limit.

The middleware takes the conversation's id. It refuses to run without a
checkpointer: ``interrupt()`` without one ends the graph silently, with no
answer.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from src.agents.permissions import (
    RULE_REFUSE,
    SELF_DECIDING_TOOLS,
    SHELL_TOOL,
    PermissionSettings,
    PermissionTool,
    RecordedCall,
    StepRow,
    VERDICT_ASK,
    VERDICT_REFUSE,
    VERDICT_RUN,
    call_kind,
    decide,
    effective_rule,
    explanation,
    recorded_id,
    tool_key_of,
)
from src.core.logging import logger
from src.entities.ToolApproval import APPROVAL_APPROVED, APPROVAL_PENDING, APPROVAL_REFUSED
from src.shell.called_as_tool import CALLED_AS_TOOLS, not_a_tool

# What the model reads in place of a refused call's result. ASCII, addressed
# to the model.
REFUSED_BY_USER = "Refused by the user."
REFUSED_BY_USER_WITH_REASON = "Refused by the user: {reason}"
REFUSED_BY_RULE = (
    "Refused: the user's permission settings do not allow this tool. "
    "Do not call it again: go on without it, and say so."
)
NOT_AUTHORIZED = "Refused: this tool call was not authorized."
REFUSED_SHARED_ID = (
    "Refused: several tool calls of this step share one id; "
    "call each tool with an id of its own."
)

# The ``permission`` a ``tool_call`` event carries for a call that ran or
# was refused without a card (the screens show a discreet line for it).
PERMISSION_NEVER_ASK = "never_ask"
PERMISSION_AUTO = "auto"
PERMISSION_REFUSED_BY_RULE = "refused_by_rule"


class ToolHopLimitException(Exception):
    """The turn took more tool steps than its budget (across its resumes)."""

    def __init__(self, hops: int, limit: int):
        super().__init__(f"tool steps {hops} > {limit}")
        self.hops = hops
        self.limit = limit


class PermissionStore(Protocol):
    """Where the middleware reads the settings and records a step."""

    async def settings(self, conversation_id: int) -> PermissionSettings: ...

    async def step_rows(self, conversation_id: int, message_id: str) -> list: ...

    async def record_step(self, conversation_id: int, message_id: str, calls: list) -> str: ...


@dataclass(frozen=True)
class CallVerdict:
    """The fate of one call: ``run`` or ``refuse``, the ``permission`` a
    ``tool_call`` event carries for it (None: nothing to say), and the text
    a refused call's result holds."""

    action: str
    permission: Optional[str] = None
    refusal: Optional[str] = None
    # A call of a tool the turn does not offer: the tools node's
    # unknown-tool error answers it.
    unknown: bool = False


def open_tool_steps(messages: list) -> int:
    """The tool steps of the open turn: the AI messages with tool calls after
    the thread's last answer (an AI message without tool calls)."""
    steps = 0
    for message in reversed(messages):
        if getattr(message, "type", None) != "ai":
            continue
        if not getattr(message, "tool_calls", None):
            break
        steps += 1
    return steps


def _refusal_text(reason: Optional[str]) -> str:
    reason = (reason or "").strip()
    return REFUSED_BY_USER_WITH_REASON.format(reason=reason) if reason else REFUSED_BY_USER


def _checkpointed() -> bool:
    from langgraph.config import get_config

    try:
        configurable = get_config().get("configurable") or {}
    except RuntimeError:
        return False
    return configurable.get("__pregel_checkpointer") is not None


class _PermissionMiddleware(AgentMiddleware):
    """See the module docstring. ``verdicts`` is shared with the runner,
    which reads the ``permission`` of each call it reports."""

    def __init__(
        self,
        conversation_id: int,
        store: PermissionStore,
        *,
        max_hops: int,
        offered: frozenset,
        entries: Optional[Mapping[str, PermissionTool]] = None,
        verdicts: Optional[dict] = None,
    ):
        super().__init__()
        self.conversation_id = conversation_id
        self.store = store
        self.max_hops = max_hops
        self.verdicts: dict = verdicts if verdicts is not None else {}
        # The names of the tools the turn offers; a call of any other name is
        # no permission matter.
        self.offered = offered
        # The offered tools whose rule is not in the registry (the MCP ones),
        # by name.
        self.entries = entries or {}

    def _key(self, name: str) -> str:
        entry = self.entries.get(name)
        return entry.key if entry is not None else tool_key_of(name)

    def _rule(self, name: str, settings: PermissionSettings) -> str:
        entry = self.entries.get(name)
        return effective_rule(
            self._key(name),
            settings.conversation_rules,
            settings.global_rules,
            entry.default if entry is not None else None,
        )

    def _shown(self, name: str) -> Optional[dict]:
        """What the card's sentence needs beside the call (``explanation``)."""
        entry = self.entries.get(name)
        return {"mcp": dict(entry.origin)} if entry is not None and entry.origin else None

    def after_model(self, state, runtime):
        raise NotImplementedError("The permission step runs on async turns only")

    async def aafter_model(self, state, runtime):
        if not _checkpointed():
            raise RuntimeError("PermissionMiddleware needs a checkpointed (conversation) turn")
        messages = list((state or {}).get("messages") or [])
        if not messages:
            return None
        last = messages[-1]
        calls = list(getattr(last, "tool_calls", None) or [])
        if getattr(last, "type", None) != "ai" or not calls:
            return None
        hops = open_tool_steps(messages)
        if hops > self.max_hops:
            raise ToolHopLimitException(hops, self.max_hops)
        message_id = recorded_id(getattr(last, "id", ""))
        rows = await self.store.step_rows(self.conversation_id, message_id)
        if rows:
            await self._from_rows(calls, rows, message_id)
            return None
        settings = await self.store.settings(self.conversation_id)
        # Each call's verdict, by the id its row is recorded under (the step's
        # unique key). Calls under one id that all run, or that a rule
        # refuses, share one row and the stricter fate; when any of them
        # would ask, a card could show only one, so all are refused
        # (``_shared_and_asked``): no call ever runs that the card did not
        # show.
        chosen: dict = {}
        fates: dict = {}
        actions: dict = {}
        shell_shared = self._shell_shared(calls)
        for call in calls:
            name = call.get("name") or ""
            call_id = call.get("id") or ""
            if not self._offered(name):
                # A tool the turn does not offer (a name the model invented)
                # is no permission matter: no row, no card, no rule; the
                # agent's unknown-tool error answers it (B1).
                self.verdicts[call_id] = CallVerdict(VERDICT_RUN, unknown=True)
                continue
            if recorded_id(call_id) in shell_shared:
                self.verdicts[call_id] = CallVerdict(VERDICT_REFUSE, None, REFUSED_SHARED_ID)
                continue
            if name in SELF_DECIDING_TOOLS:
                # The shell decides it from the command's measured effects.
                self.verdicts.pop(call_id, None)
                continue
            rule = self._rule(name, settings)
            verdict = decide(rule, settings.mode)
            row_id = recorded_id(call_id)
            if (
                row_id not in chosen
                or _STRICTNESS[verdict.action] > _STRICTNESS[chosen[row_id][1].action]
            ):
                chosen[row_id] = (call, verdict)
            fates.setdefault(row_id, []).append(call_id)
            actions.setdefault(row_id, []).append(verdict.action)
        asked = []
        recorded = []
        for row_id, (call, verdict) in chosen.items():
            name = call.get("name") or ""
            if len(fates[row_id]) > 1 and VERDICT_ASK in actions[row_id]:
                for call_id in fates[row_id]:
                    self.verdicts[call_id] = CallVerdict(VERDICT_REFUSE, None, REFUSED_SHARED_ID)
                continue
            if verdict.action == VERDICT_ASK:
                asked.append(call)
                status, by, fate = APPROVAL_PENDING, None, None
            elif verdict.action == VERDICT_REFUSE:
                status, by = APPROVAL_REFUSED, "rule"
                fate = CallVerdict(VERDICT_REFUSE, PERMISSION_REFUSED_BY_RULE, REFUSED_BY_RULE)
            else:
                status, by = APPROVAL_APPROVED, "rule"
                permission = verdict.by if verdict.by in ("never_ask", "auto") else None
                fate = CallVerdict(VERDICT_RUN, permission)
            for call_id in fates[row_id]:
                if fate is not None:
                    self.verdicts[call_id] = fate
                else:
                    # Asked: decided once the card is answered (from the rows).
                    self.verdicts.pop(call_id, None)
            recorded.append(
                RecordedCall(
                    row_id,
                    recorded_id(name),
                    self._key(name),
                    dict(call.get("args") or {}),
                    status,
                    by,
                    position=len(recorded),
                    effects=self._shown(name),
                )
            )
        if not asked:
            return None
        approval_id = await self.store.record_step(self.conversation_id, message_id, recorded)
        logger.info(
            f"Turn paused for approval: conversation={self.conversation_id}, "
            f"approval_id={approval_id}, asked={[c.get('name') for c in asked]}"
        )
        self._interrupt(approval_id, settings.mode, asked)
        # A resume runs this node from its start and decides from the rows
        # above; reaching here means a resume value came in while the step
        # still had no rows, which never happens: refuse what was asked.
        for call in asked:
            self.verdicts[call.get("id") or ""] = CallVerdict(VERDICT_REFUSE, None, NOT_AUTHORIZED)
        return None

    def _offered(self, name: str) -> bool:
        return name in self.offered

    def _shell_shared(self, calls: list) -> set:
        """The recorded ids an offered shell call shares with another offered
        call of the step: every call under such an id is refused."""
        offered = [c for c in calls if self._offered(c.get("name") or "")]
        counts = Counter(recorded_id(c.get("id")) for c in offered)
        return {
            recorded_id(c.get("id"))
            for c in offered
            if (c.get("name") or "") in SELF_DECIDING_TOOLS and counts[recorded_id(c.get("id"))] > 1
        }

    async def _from_rows(self, calls: list, rows: list, message_id: str) -> None:
        by_call = {row.tool_call_id: row for row in rows}
        # The ids several offered calls share: never recorded when one of
        # them asked (see ``aafter_model``), so their calls are refused here.
        shared = Counter(
            recorded_id(c.get("id")) for c in calls if self._offered(c.get("name") or "")
        )

        def row_of(call):
            return by_call.get(recorded_id(call.get("id")))

        shell_shared = self._shell_shared(calls)

        def decides_itself(call):
            return (call.get("name") or "") in SELF_DECIDING_TOOLS and self._offered(
                call.get("name") or ""
            )

        pending = [
            c
            for c in calls
            if not decides_itself(c) and (row_of(c) or _NO_ROW).status == APPROVAL_PENDING
        ]
        settings = await self.store.settings(self.conversation_id)
        if pending:
            approval_id = row_of(pending[0]).approval_id
            self._interrupt(approval_id, settings.mode, pending)
            # Resumed while still pending (never, the route flips first):
            # read the rows and the rules again, a pending row refuses below.
            rows = await self.store.step_rows(self.conversation_id, message_id)
            by_call = {row.tool_call_id: row for row in rows}
            settings = await self.store.settings(self.conversation_id)
        for call in calls:
            call_id = call.get("id") or ""
            if recorded_id(call_id) in shell_shared:
                self.verdicts[call_id] = CallVerdict(VERDICT_REFUSE, None, REFUSED_SHARED_ID)
                continue
            if decides_itself(call):
                self.verdicts.pop(call_id, None)
                continue
            row = row_of(call)
            if row is None:
                # No row: a name the turn does not offer goes to the agent's
                # unknown-tool error; an offered call nobody decided is
                # refused (fail closed).
                if not self._offered(call.get("name") or ""):
                    self.verdicts[call_id] = CallVerdict(VERDICT_RUN, unknown=True)
                elif shared[recorded_id(call_id)] > 1:
                    self.verdicts[call_id] = CallVerdict(VERDICT_REFUSE, None, REFUSED_SHARED_ID)
                else:
                    self.verdicts[call_id] = CallVerdict(VERDICT_REFUSE, None, NOT_AUTHORIZED)
                continue
            rule = self._rule(call.get("name") or "", settings)
            refused_by_rule = row.decided_by == "rule" and row.status != APPROVAL_APPROVED
            if refused_by_rule or (row.status == APPROVAL_APPROVED and rule == RULE_REFUSE):
                # A Refuse rule refuses in every mode, also one set while
                # the card waited: it wins over a call a rule let run at the
                # pause and over the user's Allow once (S4).
                self.verdicts[call_id] = CallVerdict(
                    VERDICT_REFUSE, PERMISSION_REFUSED_BY_RULE, REFUSED_BY_RULE
                )
            elif row.status == APPROVAL_APPROVED:
                self.verdicts[call_id] = CallVerdict(VERDICT_RUN)
            else:
                self.verdicts[call_id] = CallVerdict(
                    VERDICT_REFUSE, None, _refusal_text(row.reason)
                )

    def _interrupt(self, approval_id: str, mode: str, asked: list) -> Any:
        from langgraph.types import interrupt

        return interrupt(
            {
                "approval_id": approval_id,
                "mode": mode,
                "calls": [
                    {
                        "tool_call_id": call.get("id") or "",
                        "tool": call.get("name") or "",
                        "tool_key": self._key(call.get("name") or ""),
                        "kind": call_kind(call.get("name") or ""),
                        "args": dict(call.get("args") or {}),
                        "explanation": explanation(
                            call.get("name") or "",
                            call.get("args"),
                            self._shown(call.get("name") or ""),
                        ),
                    }
                    for call in asked
                ],
            }
        )

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        verdict = self.verdicts.get(call.get("id") or "")
        name = call.get("name") or ""
        if name in SELF_DECIDING_TOOLS and self._offered(name) and verdict is None:
            # The shell decides its own call (also on a resume of its own
            # card, which runs the tools node without this step).
            return await handler(request)
        if verdict is not None and verdict.unknown:
            # A name the turn does not offer: the tools node answers with its
            # unknown-tool error. Should the name resolve to a tool after all,
            # it is refused (fail closed).
            if request.tool is not None:
                verdict = None
            elif name in CALLED_AS_TOOLS and self._offered(SHELL_TOOL):
                verdict = CallVerdict(VERDICT_REFUSE, None, not_a_tool(name))
            else:
                return await handler(request)
        elif verdict is not None and verdict.action == VERDICT_RUN:
            return await handler(request)
        refusal = verdict.refusal if verdict is not None else NOT_AUTHORIZED
        return ToolMessage(
            content=refusal or NOT_AUTHORIZED,
            tool_call_id=call.get("id") or "",
            name=call.get("name") or "",
            status="error",
        )


_NO_ROW = StepRow(approval_id="", tool_call_id="", status="")

# How strict a verdict is, for two calls recorded under one id.
_STRICTNESS = {VERDICT_RUN: 0, VERDICT_ASK: 1, VERDICT_REFUSE: 2}
