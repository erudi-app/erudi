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
  its call, any other status refuses it, and a call without a row is refused
  (fail closed).
* ``awrap_tool_call`` (around each call the tools node runs): a refused call
  never reaches its tool; it gets an error result in the tools node, so the
  results keep the order of the calls.

A tool that decides its own calls (``SELF_DECIDING_TOOLS``: the shell, whose
effects exist only once its command ran on a mirror) is left out of both:
it gets no row here and always reaches its tool, which records its own row
and pauses on its own card (``src.shell.tool``), in the tools node.

The step also counts the turn's tool steps from the thread state (the
tool-calling AI messages after the last answer), which a resume keeps while
LangGraph's recursion budget starts again with every run: past
``max_hops`` it raises ``ToolHopLimitException``, which the runner ends like
its recursion limit.

The middleware only exists on a checkpointed conversation turn (it takes the
conversation's id, which the Arena never has), and it refuses to run without
a checkpointer: ``interrupt()`` without one ends the graph silently, with no
answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from src.agents.permissions import (
    SELF_DECIDING_TOOLS,
    PermissionSettings,
    RecordedCall,
    StepRow,
    VERDICT_ASK,
    VERDICT_REFUSE,
    VERDICT_RUN,
    call_kind,
    decide,
    effective_rule,
    explanation,
    tool_key_of,
)
from src.core.logging import logger
from src.entities.ToolApproval import APPROVAL_APPROVED, APPROVAL_PENDING, APPROVAL_REFUSED

# What the model reads in place of a refused call's result. ASCII, addressed
# to the model.
REFUSED_BY_USER = "Refused by the user."
REFUSED_BY_USER_WITH_REASON = "Refused by the user: {reason}"
REFUSED_BY_RULE = "Refused: the user's permission settings do not allow this tool."
NOT_AUTHORIZED = "Refused: this tool call was not authorized."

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
        verdicts: Optional[dict] = None,
    ):
        super().__init__()
        self.conversation_id = conversation_id
        self.store = store
        self.max_hops = max_hops
        self.verdicts: dict = verdicts if verdicts is not None else {}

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
        message_id = str(getattr(last, "id", "") or "")
        rows = await self.store.step_rows(self.conversation_id, message_id)
        if rows:
            await self._from_rows(calls, rows, message_id)
            return None
        settings = await self.store.settings(self.conversation_id)
        asked = []
        recorded = []
        for call in calls:
            name = call.get("name") or ""
            if name in SELF_DECIDING_TOOLS:
                continue
            key = tool_key_of(name)
            rule = effective_rule(key, settings.conversation_rules, settings.global_rules)
            verdict = decide(rule, settings.mode)
            call_id = call.get("id") or ""
            if verdict.action == VERDICT_ASK:
                asked.append(call)
                status, by = APPROVAL_PENDING, None
            elif verdict.action == VERDICT_REFUSE:
                self.verdicts[call_id] = CallVerdict(
                    VERDICT_REFUSE, PERMISSION_REFUSED_BY_RULE, REFUSED_BY_RULE
                )
                status, by = APPROVAL_REFUSED, "rule"
            else:
                permission = verdict.by if verdict.by in ("never_ask", "auto") else None
                self.verdicts[call_id] = CallVerdict(VERDICT_RUN, permission)
                status, by = APPROVAL_APPROVED, "rule"
            recorded.append(
                RecordedCall(call_id, name, key, dict(call.get("args") or {}), status, by)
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

    async def _from_rows(self, calls: list, rows: list, message_id: str) -> None:
        by_call = {row.tool_call_id: row for row in rows}
        pending = [
            c
            for c in calls
            if (c.get("name") or "") not in SELF_DECIDING_TOOLS
            and (by_call.get(c.get("id") or "") or _NO_ROW).status == APPROVAL_PENDING
        ]
        if pending:
            approval_id = by_call[pending[0].get("id") or ""].approval_id
            settings = await self.store.settings(self.conversation_id)
            self._interrupt(approval_id, settings.mode, pending)
            # Resumed while still pending (never, the route flips first):
            # read the rows again, a pending one refuses below.
            rows = await self.store.step_rows(self.conversation_id, message_id)
            by_call = {row.tool_call_id: row for row in rows}
        for call in calls:
            call_id = call.get("id") or ""
            if (call.get("name") or "") in SELF_DECIDING_TOOLS:
                continue
            row = by_call.get(call_id)
            if row is None:
                self.verdicts[call_id] = CallVerdict(VERDICT_REFUSE, None, NOT_AUTHORIZED)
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
                        "tool_key": tool_key_of(call.get("name") or ""),
                        "kind": call_kind(call.get("name") or ""),
                        "args": dict(call.get("args") or {}),
                        "explanation": explanation(call.get("name") or "", call.get("args")),
                    }
                    for call in asked
                ],
            }
        )

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        if (call.get("name") or "") in SELF_DECIDING_TOOLS:
            return await handler(request)
        verdict = self.verdicts.get(call.get("id") or "")
        if verdict is not None and verdict.action == VERDICT_RUN:
            return await handler(request)
        refusal = verdict.refusal if verdict is not None else NOT_AUTHORIZED
        return ToolMessage(
            content=refusal or NOT_AUTHORIZED,
            tool_call_id=call.get("id") or "",
            name=call.get("name") or "",
            status="error",
        )


_NO_ROW = StepRow(approval_id="", tool_call_id="", status="")
