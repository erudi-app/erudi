"""Per-turn KB mode routing (issue #84).

The KB mode is DERIVED from the model, never a user toggle:
  - KB attached & the size tier allows context & the model's tool calls are
    VERIFIED to work on this engine's wire (#298)
    -> AGENTIC: the KB is exposed as the ``search_knowledge_base`` tool and the
       model decides when to consult it (no systematic injection).
  - KB attached & tier allows & not verified -> SYSTEMATIC: excerpts retrieved
    up front and merged request-time (unchanged).
  - otherwise -> PLAIN: zero tools (#129), unless the conversation's web
    toggle (#310), its shell (#541) or its MCP servers (#543) add their tools
    on a wire-capable model.

Agentic gating (#298): tool-calling reliability is a per-model WIRE property
(#273 matrix — same server, some templates parse, others leak raw JSON or get
swallowed, #295), so the blanket #288 kill switch became the tri-state
``config.KB_AGENTIC_MODE``:

    agentic iff should_use_kb(llm) AND (flag is True
                                        OR (flag is None AND supports_tools
                                            AND supports_tools_wire is True))

Flag None (default) = per-model routing on the verified capability; True =
force agentic (debug); False = force systematic (kill switch). A NULL/False
wire verdict always routes systematic.

Retrieval is injected as a callable, which keeps its own failure policy (a
conversation degrades to no-context); it is only invoked in systematic mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional

from src.agents.prompts import (
    answer_language_line,
    bound_starred_messages,
    build_agent_system_prompt,
    build_kb_agentic_system_prompt,
    build_kb_context_block,
    build_kb_system_prompt,
)
from src.core.logging import logger
from src.utils.kb_utils import KbExcerpt
from src.utils.prompt_utils import get_prompting_strategy, prompting_size


@dataclass(frozen=True)
class TurnPlan:
    """The runner bundle for one turn: prompt, tools, KB block, tool context."""

    system_prompt: str
    tools: list
    kb_context_block: Optional[str]
    kb_language_line: str
    context: Optional[Any]  # TurnToolContext on tool-carrying turns, else None
    # The systematic KB path: its excerpts are merged into the request,
    # never part of the conversation.
    systematic_kb: bool = False
    # The MCP tools the turn had no room for, by the name the model would call.
    mcp_left_out: tuple = ()


def should_use_kb(llm) -> bool:
    """True when the model has a KB attached AND its size tier allows context."""
    if not getattr(llm, "is_attached_to_kb", False):
        return False
    return get_prompting_strategy(prompting_size(llm)).get("use_kb_context", False)


def calls_tools(llm) -> bool:
    """Whether the engine is known to read the tool calls of ``llm``: what the
    web search, the shell and the MCP tools are offered on."""
    wire = getattr(llm, "supports_tools_wire", None)
    return bool(getattr(llm, "supports_tools", False)) and wire is True


def plan_turn(
    llm,
    *,
    question: str,
    retrieve: Callable[[], List[KbExcerpt]],
    custom_prompt: Optional[str] = None,
    starred_messages: Optional[List[str]] = None,
    web_search_enabled: bool = False,
    effort_section: Optional[str] = None,
    context_count: bool = False,
    shell: Optional[Any] = None,
    skills_section: Optional[Callable[[str, Optional[int]], Optional[str]]] = None,
    memory_section: Optional[Callable[[str, Optional[int]], Optional[str]]] = None,
    mcp: Optional[Any] = None,
    window: Optional[int] = None,
) -> TurnPlan:
    """Decide the turn's mode and build the runner bundle.

    ``retrieve`` is only called in systematic mode: agentic mode defers
    retrieval to the model's tool call, and plain mode has no KB.

    ``context_count=True`` plans the NEXT turn for the context panel
    (``/context``, #608), not a turn: nothing is retrieved, a systematic
    assistant keeps its KB system prompt and zero tools with no excerpt
    block (instead of the plain fallback an empty retrieval takes), and no
    ``Turn ...`` line is logged.

    ``effort_section`` is the graded reasoning instruction for this turn
    (1.1.2, ``src.agents.reasoning_effort``) or ``None`` when the level needs
    no instruction. Every mode takes it in the same slot -- after the tool
    regime, before the user's own instructions -- so the level means the same
    thing on a plain, a systematic and an agentic turn.

    ``starred_messages`` reach the prompt bounded (#659,
    ``bound_starred_messages``): the beginning of each, oldest first.

    ``web_search_enabled`` is the conversation's toggle (#310, set at creation
    from the model's saved defaults or the global default). The
    web_search tool joins the turn iff the toggle is on AND the model is
    wire-capable — the SAME gate as agentic KB (#301): supports_tools AND
    supports_tools_wire is True. It rides plain turns (plain+web becomes a
    tool turn) and agentic-KB turns (both tools); the systematic path stays
    zero-tool, toggle or not — a non-wire model cannot execute tools, and the
    debug force-systematic flag deliberately keeps its zero-tool contract.
    The tool is ALWAYS exposed when gated in, online or not: offline turns get
    the tool's honest deterministic failure text instead of a missing tool.

    ``shell`` is the conversation's shell (``src.shell.tool.ShellTurn``): the ``bash`` tool joins the turn under the same wire
    gate as the web tool, on the agentic and the plain paths (a plain turn
    with the shell is a tool turn), never on the systematic path. Its
    description is all it adds, with its sections (below). The
    context count (``context_count``) takes a truthy ``shell`` to count the
    tool's schema.

    ``skills_section`` and ``memory_section`` build what the system prompt says
    of the skills (``src.skills.index``) and of the memory
    (``src.memory.index``) for a size of model and its window. They go with the shell, whose
    commands read them: a turn without it has neither.

    ``mcp`` is what the conversation may use of the MCP servers
    (``src.mcp_client.turn.McpOffer``): their tools join the turn under the same
    gate and on the same paths as the shell, in the room their share of the
    prompt leaves (``window``: the model's, when it is known), with their
    section of the system prompt.

    These sections close the prompt, the one that changes least first: the
    skills change when the user installs or switches one, the servers' also when
    one connects or drops, the memory whenever the agent keeps something.
    """
    # Deferred (#160): importing the tools module pulls the LangChain ``@tool``
    # machinery, needed on turns only — never at boot. Deterministic tools are
    # carried by KB turns only (the KB tool is added in agentic mode); plain
    # chat is zero-tool (#129) unless the web toggle turns it into a tool turn.
    from src.agents.tools import (
        TurnToolContext,
        calculator,
        search_knowledge_base,
        web_search,
    )
    from src.core import config

    base_tools = [calculator]
    starred_messages = bound_starred_messages(starred_messages) if starred_messages else None

    # #298 agentic gate: the tri-state flag arbitrates, the per-model verified
    # wire capability decides in the default (flag None) state.
    flag = config.KB_AGENTIC_MODE
    supports_tools = bool(getattr(llm, "supports_tools", False))
    wire = getattr(llm, "supports_tools_wire", None)
    agentic = should_use_kb(llm) and (
        flag is True or (flag is None and supports_tools and wire is True)
    )

    # #310 web gate: strictly the verified wire capability — the KB tri-state
    # flag never bypasses it (a forced-agentic debug run on an unverified wire
    # still gets no web tool).
    wire_capable = calls_tools(llm)
    web = web_search_enabled and wire_capable
    shell_tools = []
    if shell is not None and wire_capable:
        from src.shell.tool import bash_tool

        shell_tools = [bash_tool(shell)]
    shell_context = shell if not context_count else None
    size_category = get_prompting_strategy(prompting_size(llm))["system_prompt_size_category"]
    external = mcp.turn(size_category, window) if mcp is not None and wire_capable else None
    mcp_tools = external.tools if external is not None else []

    def beside_shell(section):
        return section(size_category, window) if shell_tools and section is not None else None

    closing_sections = [
        section
        for section in (
            beside_shell(skills_section),
            external.section if external is not None else None,
            beside_shell(memory_section),
        )
        if section
    ]
    left_out = tuple(external.left_out) if external is not None else ()
    if left_out and not context_count:
        logger.info(f"Turn tools: {len(left_out)} MCP tool(s) left out, no room for them")

    def _log_web(mode_allows_tools: bool) -> None:
        if not web_search_enabled or context_count:
            return
        if web and mode_allows_tools:
            logger.info(
                "Turn tools: web_search enabled "
                "(decided_by=web toggle on + verified wire capability)"
            )
        elif not wire_capable:
            logger.info(
                "Turn tools: web_search unavailable "
                "(model tool-call wire capability not verified)"
            )
        else:
            logger.info("Turn tools: web_search unavailable (systematic KB path is zero-tool)")

    if agentic:
        if flag is True:
            decided_by = "flag force-agentic (ERUDI_KB_AGENTIC=1)"
        else:
            decided_by = (
                "per-model verified wire capability "
                "(supports_tools=True, supports_tools_wire=True)"
            )
        budget = get_prompting_strategy(prompting_size(llm))["kb_token_budget"]
        _log_web(mode_allows_tools=True)
        if not context_count:
            logger.info(
                f"Turn mode: agentic KB (kb_id={getattr(llm, 'kb_id', None)}, "
                f"decided_by={decided_by}, web_search={'on' if web else 'off'}, "
                f"shell={'on' if shell_tools else 'off'}, mcp_tools={len(mcp_tools)})"
            )
        return TurnPlan(
            system_prompt=build_kb_agentic_system_prompt(
                llm,
                custom_prompt=custom_prompt,
                starred_messages=starred_messages,
                web_search=web,
                effort_section=effort_section,
                closing_sections=closing_sections,
            ),
            tools=[
                *base_tools,
                search_knowledge_base,
                *([web_search] if web else []),
                *shell_tools,
                *mcp_tools,
            ],
            kb_context_block=None,
            kb_language_line="",
            context=TurnToolContext(
                kb_id=llm.kb_id,
                kb_token_budget=budget,
                web_token_budget=budget,
                shell=shell_context if shell_tools else None,
            ),
            mcp_left_out=left_out,
        )

    if context_count and should_use_kb(llm):
        return TurnPlan(
            system_prompt=build_kb_system_prompt(
                llm,
                custom_prompt=custom_prompt,
                starred_messages=starred_messages,
                effort_section=effort_section,
            ),
            tools=[],
            kb_context_block=None,
            kb_language_line="",
            context=None,
            systematic_kb=True,
        )

    # Systematic: retrieve() encapsulates is_attached + tier + failure policy.
    excerpts = [] if context_count else retrieve()
    if excerpts:
        # Name the gate that kept this KB turn off the agentic path (#298).
        if flag is False:
            decided_by = "flag force-systematic (ERUDI_KB_AGENTIC=0)"
        elif not supports_tools:
            decided_by = "model does not declare tool support"
        elif wire is None:
            decided_by = "tool-call wire capability unverified (NULL)"
        else:
            decided_by = "tool-call wire capability verified unreliable (False)"
        _log_web(mode_allows_tools=False)
        logger.info(
            f"Turn mode: systematic KB (kb_id={getattr(llm, 'kb_id', None)}, "
            f"excerpts={len(excerpts)}, decided_by={decided_by})"
        )
        return TurnPlan(
            system_prompt=build_kb_system_prompt(
                llm,
                custom_prompt=custom_prompt,
                starred_messages=starred_messages,
                effort_section=effort_section,
            ),
            # Zero tools on the systematic path (#288): the context is injected
            # directly, so the model only has to answer. Carrying the calculator
            # here bought nothing for document Q&A and made leak-prone models
            # (e.g. Llama 3.1 8B) wrap the answer in a raw calculator tool-call
            # JSON. Same #129 rationale that made plain chat zero-tool.
            tools=[],
            kb_context_block=build_kb_context_block(excerpts=excerpts, question=question),
            kb_language_line=answer_language_line(question),
            context=None,
            systematic_kb=True,
        )

    if not getattr(llm, "is_attached_to_kb", False):
        plain_reason = "no KB attached"
    elif not should_use_kb(llm):
        plain_reason = "size tier disables KB context"
    else:
        plain_reason = "KB retrieval returned no excerpts"
    _log_web(mode_allows_tools=True)
    if not context_count:
        logger.info(
            f"Turn mode: plain (reason={plain_reason}, web_search={'on' if web else 'off'}, "
            f"shell={'on' if shell_tools else 'off'}, mcp_tools={len(mcp_tools)})"
        )
    # Zero tools in plain mode (#129): the calculator was a demo tool whose
    # scaffolding cost hurt every model (and wrecked small ones) for no product
    # value outside KB turns. Three exceptions, on a wire-capable model: the
    # web toggle (#310) carries web_search, a conversation's shell (#541)
    # carries bash, and the MCP servers (#543) carry their tools.
    if web or shell_tools or mcp_tools:
        budget = get_prompting_strategy(prompting_size(llm))["kb_token_budget"]
        return TurnPlan(
            system_prompt=build_agent_system_prompt(
                llm,
                custom_prompt=custom_prompt,
                starred_messages=starred_messages,
                web_search=web,
                effort_section=effort_section,
                closing_sections=closing_sections,
            ),
            tools=[*([web_search] if web else []), *shell_tools, *mcp_tools],
            kb_context_block=None,
            kb_language_line="",
            context=TurnToolContext(
                web_token_budget=budget, shell=shell_context if shell_tools else None
            ),
            mcp_left_out=left_out,
        )
    return TurnPlan(
        system_prompt=build_agent_system_prompt(
            llm,
            custom_prompt=custom_prompt,
            starred_messages=starred_messages,
            effort_section=effort_section,
        ),
        tools=[],
        kb_context_block=None,
        kb_language_line="",
        context=None,
        mcp_left_out=left_out,
    )
