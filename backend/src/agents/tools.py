"""Agent tools: calculator, knowledge-base search, and web search.

LLMs predict tokens, they don't compute: small quantized models add
multi-digit numbers wrong with full confidence (measured: a different
wrong total on every eval run, correct operands displayed alongside).
The agent therefore carries a deterministic ``calculator`` tool; models
with native function calling (Qwen, Mistral, Llama 3.1+…) invoke it
through the standard agent loop. Models without it (e.g. Gemma 3 — no
tool format in its chat template, never emits ``tool_calls``) fall back
to the KB prompt's no-mental-math rule. The evaluator is a strict AST
whitelist — NEVER ``eval``: numbers and arithmetic operators only (no
names, calls, attributes, subscripts).

``search_knowledge_base`` lets a tool-capable model query the user's
attached knowledge base on demand instead of having excerpts injected
up-front every turn; it shares per-turn context (``kb_id``, token
budgets) with ``web_search`` through the ``TurnToolContext`` dataclass
passed via ``create_agent(context_schema=...)`` and read through
``ToolRuntime``, since ``create_agent`` accepts only one context schema.

``web_search`` runs a metasearch query (via ``ddgs``) and returns
attributed, token-budgeted snippets so the model can ground an answer in
a current external fact; it degrades to an explicit error string on any
failure (offline, timeout, no results) instead of raising, so a broken
search never crashes the agent loop.
"""

from __future__ import annotations

import asyncio
import ast
import math
import operator
from dataclasses import dataclass
from typing import List, Optional

from fastapi.concurrency import run_in_threadpool
from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from src.agents.language import language_deciding_text
from src.agents.prompts import (
    ANSWER_LANGUAGE_LINES,
    KB_EXCERPT_HEADERS,
    KB_REMINDERS,
    answer_language_line,
    build_kb_context_block,
)
from src.core.exceptions import EmbeddingModelMissingException
from src.core.logging import logger
from src.core.logutils import truncate_for_log
from src.utils.kb_utils import KbExcerpt, retrieve_kb_excerpts

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Bounds against degenerate inputs (9**9**9 would hang/explode memory).
_MAX_EXPRESSION_LENGTH = 200
_MAX_POWER_EXPONENT = 1000
_MAX_ABS_VALUE = 1e15


def _evaluate_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"unsupported constant: {node.value!r}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POWER_EXPONENT:
            raise ValueError("exponent too large")
        try:
            result = _BINARY_OPERATORS[type(node.op)](left, right)
        except ZeroDivisionError:
            raise ValueError("division by zero")
        if abs(result) > _MAX_ABS_VALUE:
            raise ValueError("result too large")
        return result
    raise ValueError(f"unsupported syntax: {type(node).__name__}")


def evaluate_arithmetic(expression: str) -> str:
    """Evaluate a pure arithmetic expression deterministically.

    Returns the result as a string (integers without a trailing ``.0``).

    Raises:
        ValueError: empty input, non-arithmetic syntax, division by zero,
            or out-of-bounds magnitude.
    """
    expression = (expression or "").strip()
    if not expression:
        raise ValueError("empty expression")
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError("expression too long")
    try:
        parsed = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise ValueError("invalid arithmetic expression")
    result = _evaluate_node(parsed.body)
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)


@tool
def calculator(expression: str) -> str:
    """Compute an arithmetic expression exactly. Use this for EVERY
    calculation instead of doing mental math: additions, subtractions,
    multiplications, divisions, percentages, powers.

    Args:
        expression: A pure arithmetic expression, e.g. "1240 + 1378 + 1456"
            or "(290 - 89) * 12". Numbers and + - * / // % ** ( ) only.
    """
    logger.info(f"Tool invoked: calculator(expression={truncate_for_log(expression, 200)})")
    try:
        return evaluate_arithmetic(expression)
    except ValueError as exc:
        # Text the model can react to — never crash the agent loop.
        return f"Error: {exc}. Provide a pure arithmetic expression."


# ===================== Shared per-turn tool context =====================

# Web search bounds (issue #310): a handful of attributed snippets is enough
# grounding for a small local model; more results just burn its context.
WEB_SEARCH_MAX_RESULTS = 5
# Per-request ddgs timeout (seconds) — the tool must never hang a turn.
WEB_SEARCH_TIMEOUT_S = 5
# Belt-and-braces overall guard around the threadpool call: ddgs may retry
# several engine backends, each with its own timeout.
WEB_SEARCH_OVERALL_TIMEOUT_S = 20
# Locked error contract (#310): every failure text starts with this exact
# prefix; the tail names the cause. The tool NEVER raises.
WEB_SEARCH_ERROR_PREFIX = "Error during Web Search: "
# What the model reads of a search that returned nothing. ddgs cannot tell
# "nothing matched" from "every engine refused" (a non-200 answer or a
# timeout leaves no error behind), so the text never says nothing exists.
_WEB_NO_RESULTS_TEXT = (
    "The search engines returned nothing for this query (they may have refused it)."
)
# The rate-limited failure's cause, then its advice to the user (which a
# later turn's copy drops, ``past_result_text``).
WEB_RATE_LIMITED_FACT = "search engines are rate-limiting requests"
WEB_RATE_LIMITED_ADVICE = ", try again later"
# The frame of a web search's result: its header, and the citation line that
# follows the snippets (then the answer-language line, last).
WEB_RESULTS_HEADER = "Web search results:"
WEB_CITATION_REMINDER = (
    "Ground your answer on these results and cite the source URLs of the results you use."
)
# Default web snippet budget (measured with ``_estimate_web_tokens``, not e5
# tokens) — plan_turn overrides it with the model's size-tier budget; this
# default keeps a bare context bounded too.
WEB_SEARCH_DEFAULT_TOKEN_BUDGET = 1000


@dataclass
class TurnToolContext:
    """Per-turn context for ALL runtime-context tools, hidden from the model.

    ``create_agent`` accepts ONE ``context_schema`` (see ``runner.py``), so
    the KB and web tools share this single dataclass instead of one context
    type per tool: passed via ``create_agent(context_schema=TurnToolContext)``
    + ``astream(..., context=...)`` and read through ``ToolRuntime``; the
    model only ever sees each tool's ``query`` argument. KB fields stay at
    their defaults on turns without the KB tool (issue #310).
    """

    kb_id: Optional[int] = None
    kb_token_budget: int = 0
    web_max_results: int = WEB_SEARCH_MAX_RESULTS
    web_token_budget: int = WEB_SEARCH_DEFAULT_TOKEN_BUDGET
    # The conversation's shell (``src.shell.tool.ShellTurn``) on turns that
    # carry the ``bash`` tool, else None.
    shell: Optional[object] = None


# What an empty Knowledge Base search returns: the fact, then the order to
# tell the user. ``kb_then_web_result`` keeps the fact alone: beside web
# results the order would contradict them. A later turn keeps the fact alone
# too (``past_result_text``): the order was for the turn that searched.
KB_NO_EXCERPTS_FACT = "No relevant excerpts were found in the user's documents for this query."
KB_NO_EXCERPTS_ORDER = "Tell the user the information is not in their documents."
KB_NO_EXCERPTS_TEXT = f"{KB_NO_EXCERPTS_FACT} {KB_NO_EXCERPTS_ORDER}"
# What a Knowledge Base search that failed returns (the store is down).
KB_SEARCH_FAILED_TEXT = "The knowledge base could not be searched right now."


def turn_question(state) -> str:
    """The user's words that set the language of a search result's
    instructions, from the agent's ``state``: of every user message, the
    running turn's question and the messages slipped into its answer
    included, the latest that tells (``language_deciding_text``), so a
    question too short to tell ("E12?") follows the earlier ones, and an
    earlier request for the answers' language lasts: small models read the
    generic line as English. Never the model's search query: a few keywords,
    whose detected language is often wrong. ``""`` (the generic line) when
    no message tells."""
    from src.agents.runner import is_previous_summary, user_text

    messages = (state or {}).get("messages", [])
    users = [m for m in messages if m.type == "human" and not is_previous_summary(m)]
    return language_deciding_text([user_text(m.content) for m in users])


def format_kb_tool_result(excerpts: List[KbExcerpt], question: str) -> str:
    """Grounded ToolMessage payload: attributed excerpts + grounding reminder +
    the answer-language line in ``question``'s language (the user's words,
    ``turn_question``), LAST (close to generation — the spot
    small local models honor, per the issue #81 findings). Reuses the systematic
    block builder so both KB paths ground identically. Empty pool -> an explicit
    "not in the documents" instruction rather than silence."""
    if not excerpts:
        return KB_NO_EXCERPTS_TEXT
    block = build_kb_context_block(excerpts=excerpts, question=question)
    return f"{block}\n\n{answer_language_line(question)}"


async def run_kb_search(query: str, ctx: TurnToolContext) -> Optional[List[KbExcerpt]]:
    """The Knowledge Base search behind ``search_knowledge_base`` and the
    KB-before-web guard: the excerpts, or ``None`` when the store could not
    be searched (logged here with its traceback, never raised: a broken
    vector store must not crash the agent loop)."""
    logger.info(
        f"Tool invoked: search_knowledge_base(query={truncate_for_log(query, 200)}, "
        f"kb_id={ctx.kb_id}, token_budget={ctx.kb_token_budget})"
    )
    try:
        excerpts = await run_in_threadpool(
            retrieve_kb_excerpts, query, ctx.kb_id, ctx.kb_token_budget
        )
    except EmbeddingModelMissingException:
        # A state the interface owns (#594: the gate, the conversation/Arena
        # banner), not a failure of this turn: one INFO, and the tool answers
        # that the documents cannot be searched right now.
        logger.info(
            f"search_knowledge_base skipped: the embedding model is not downloaded (kb_id={ctx.kb_id})"
        )
        return None
    except Exception:
        logger.exception("search_knowledge_base tool failed (degrading gracefully)")
        return None
    logger.info(
        f"Tool search_knowledge_base returned {len(excerpts)} excerpt(s) " f"(kb_id={ctx.kb_id})"
    )
    return excerpts


@tool
async def search_knowledge_base(query: str, runtime: ToolRuntime[TurnToolContext]) -> str:
    """Search the user's personal knowledge base (their uploaded documents).

    Use this whenever the question concerns the content of those documents.
    Answer only from what this tool returns; if it returns no excerpts, tell the
    user the information is not in their documents.

    Args:
        query: A focused natural-language search query for the documents.
    """
    excerpts = await run_kb_search(query, runtime.context)
    if excerpts is None:
        return KB_SEARCH_FAILED_TEXT
    return format_kb_tool_result(excerpts, turn_question(runtime.state))


# ===================== Web search (issue #310) =====================


def _run_ddgs_text(query: str, max_results: int) -> list:
    """Blocking ddgs metasearch call — always run via ``run_in_threadpool``.

    Deferred import (#160 discipline): ddgs only loads on the first web
    search, never at boot. ``backend="auto"`` lets ddgs fail over across
    engines when one blocks/throttles.

    A search that returned nothing is an empty list, said at INFO: ddgs
    raises a bare ``DDGSException`` (``"No results found."``) when no engine
    returned a result and none recorded an error. That covers a search
    nothing matched, and also one every engine refused or let time out
    (ddgs 9.15: an engine that answers non-200 returns None without an error,
    and a timed-out one is dropped), which ddgs cannot tell apart. One that
    holds an engine's error (in its arguments or its chain), and its
    ``TimeoutException`` and ``RatelimitException``, are failures and
    propagate.
    """
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    try:
        return DDGS(timeout=WEB_SEARCH_TIMEOUT_S).text(
            query, max_results=max_results, backend="auto"
        )
    except DDGSException as exc:
        engine_error = (
            exc.__cause__ is not None
            or exc.__context__ is not None
            or any(isinstance(arg, BaseException) for arg in exc.args)
        )
        if type(exc) is DDGSException and not engine_error:
            logger.info(
                "web_search: ddgs returned nothing for this query "
                "(no result, or the engines may have refused it)"
            )
            return []
        raise


def _chain_has_network_error(exc: BaseException) -> bool:
    """True when the exception, or any exception it was raised from, is a
    connection failure: an ``OSError`` (ConnectionError, socket.gaierror...),
    or primp's ``ConnectError`` or ``DNSError`` (primp is the HTTP client most
    ddgs engines search with; offline, every one of them fails on DNS).

    Recognised by type, never by message. Of primp's ``RequestError``
    subclasses, ``ConnectError`` and ``DNSError`` are the ones that mean the
    network cannot be reached; its ``TimeoutError`` (``DNSTimeoutError``
    included) is a timeout, which ddgs maps to its own ``TimeoutException``
    and this module to "timed out", never to "no internet". ``DNSError`` is a
    sibling of ``ConnectError`` (primp 2), not a subclass, and absent from
    older primp, hence the ``getattr``.

    ddgs wraps the client's error in a ``DDGSException`` per engine (``from``
    it), then raises a new ``DDGSException`` that holds the last engine's error
    as its argument, without ``from``: so the walk follows the exceptions held
    in ``args`` as well as ``__cause__`` and ``__context__``.
    """
    try:
        import primp
    except ImportError:
        # The failure being mapped may BE the missing package (ddgs needs it).
        primp_offline: tuple = ()
        primp_timeout: tuple = ()
    else:
        primp_offline = (primp.ConnectError, getattr(primp, "DNSError", ()))
        primp_timeout = (primp.TimeoutError,)

    seen: set = set()
    pending: List[BaseException] = [exc]
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, OSError):
            return True
        if isinstance(node, primp_offline) and not isinstance(node, primp_timeout):
            return True
        linked = [node.__cause__, node.__context__, *node.args]
        pending.extend(item for item in linked if isinstance(item, BaseException))
    return False


def map_web_search_error(exc: BaseException) -> str:
    """Deterministic error text for a failed web search (locked #310 contract).

    Exact prefix ``Error during Web Search: `` + a cause-specific tail:
      - ddgs TimeoutException / builtin TimeoutError -> timed out
      - ddgs RatelimitException -> rate-limited
      - OSError, primp ConnectError or DNSError anywhere in the chain -> no internet
      - anything else -> unexpected failure (<short cause>)

    ``TimeoutError`` is checked BEFORE the OSError chain walk: since 3.10 the
    builtin is an OSError subclass and would otherwise map to "no internet".
    """
    try:
        from ddgs.exceptions import RatelimitException, TimeoutException
    except ImportError:
        # The failure being mapped may BE the missing package: the mapper
        # must still return text, never raise into the agent loop.
        RatelimitException = TimeoutException = ()  # type: ignore[assignment]

    if isinstance(exc, (TimeoutException, TimeoutError)):
        tail = "the request timed out"
    elif isinstance(exc, RatelimitException):
        tail = f"{WEB_RATE_LIMITED_FACT}{WEB_RATE_LIMITED_ADVICE}"
    elif _chain_has_network_error(exc):
        tail = "no internet connection"
    else:
        message = str(exc).strip()
        summary = message.splitlines()[0][:120] if message else type(exc).__name__
        tail = f"unexpected failure ({summary})"
    return f"{WEB_SEARCH_ERROR_PREFIX}{tail}"


def _estimate_web_tokens(text: str) -> int:
    """Network-free token estimate: ``ceil(UTF-8 byte length / 3)``.

    The web tool does not use the e5 tokenizer from ``src.ingestion.chunking``:
    it is not the chat model's tokenizer either, and loading it holds about
    250 MB and half a second for what is a soft ceiling. Bytes
    over 3 overestimates natural language in every script, CJK included, so it
    stays a conservative (fewer-results) ceiling there; it can undercount
    punctuation- or code-heavy text by roughly a third, which a soft budget
    ceiling tolerates. ``surrogatepass`` because the text comes from the web: a
    lone surrogate in a result must cost bytes like any other character, not
    raise out of a tool that never raises.
    """
    return math.ceil(len(text.encode("utf-8", errors="surrogatepass")) / 3)


def format_web_blocks(results: list, token_budget: int) -> str:
    """The attributed snippets of a web search (``[title - href]`` + snippet),
    kept whole and best-first within ``token_budget`` tokens as measured by
    ``_estimate_web_tokens`` (the first result always survives — mirroring the
    KB budget rule); no frame, no instruction."""
    blocks: List[str] = []
    spent = 0
    for result in results:
        title = (result.get("title") or "").strip()
        href = (result.get("href") or "").strip()
        body = (result.get("body") or "").strip()
        block = f"[{title} - {href}]\n{body}"
        cost = _estimate_web_tokens(block)
        if blocks and spent + cost > token_budget:
            break
        blocks.append(block)
        spent += cost
    return "\n\n".join(blocks)


def format_web_tool_result(results: list, question: str, token_budget: int) -> str:
    """ToolMessage payload for a web search: attributed snippets with SOURCE
    URLS (``title - href`` + snippet) so the model can cite, kept whole and
    best-first within ``token_budget`` tokens as measured by
    ``_estimate_web_tokens`` (the first result always survives — mirroring the
    KB budget rule), a citation reminder, and the answer-language line in
    ``question``'s language (the user's words, ``turn_question``) LAST (the
    spot small local models honor, same as ``format_kb_tool_result``). Empty results are NOT an error."""
    if not results:
        return _WEB_NO_RESULTS_TEXT
    return (
        f"{WEB_RESULTS_HEADER}\n\n"
        f"{format_web_blocks(results, token_budget)}\n\n"
        f"{WEB_CITATION_REMINDER}\n\n"
        f"{answer_language_line(question)}"
    )


@tool
async def web_search(query: str, runtime: ToolRuntime[TurnToolContext]) -> str:
    """Search the web for current or external information.

    Use this when the question needs recent events, live data, or specific
    external facts you do not reliably know. Results include source URLs to
    cite in your answer.

    Args:
        query: A focused natural-language web search query.
    """
    ctx = runtime.context
    results = await run_web_search(query, ctx)
    if isinstance(results, str):
        return results
    return format_web_tool_result(results, turn_question(runtime.state), ctx.web_token_budget)


async def run_web_search(query: str, ctx: TurnToolContext):
    """The web search behind ``web_search`` and the KB-before-web guard: the
    results (a list, empty when nothing matched), or the locked error text
    (#310) when the search failed -- never raised."""
    logger.info(
        f"Tool invoked: web_search(query={truncate_for_log(query, 200)}, "
        f"max_results={ctx.web_max_results}, token_budget={ctx.web_token_budget})"
    )
    try:
        results = await asyncio.wait_for(
            run_in_threadpool(_run_ddgs_text, query, ctx.web_max_results),
            timeout=WEB_SEARCH_OVERALL_TIMEOUT_S,
        )
    except Exception as exc:
        # Locked contract (#310): NEVER raise — return deterministic text the
        # model can read and react to (offline, rate-limits, timeouts...).
        # The traceback is attached only when the cause is not one of the
        # expected network outcomes, whose text says everything.
        expected = isinstance(exc, TimeoutError) or _chain_has_network_error(exc)
        logger.warning(
            f"web_search tool failed: {type(exc).__name__}: {truncate_for_log(str(exc), 300)}",
            exc_info=not expected,
        )
        return map_web_search_error(exc)
    logger.info(f"Tool web_search returned {len(results)} result(s)")
    return results


# ===================== Documents before the web (issue #707) =====================

# The frame of a web result the guard preceded with a Knowledge Base search
# (``src.agents.middleware._KbBeforeWebMiddleware``): the documents' excerpts,
# then the web's snippets, then the ONE instruction -- which of the two
# answers what -- and the answer-language line LAST, close to generation.
# Neither tool's own instructions ride along: the KB reminder ("answer from
# your own knowledge when unrelated", "say it is not in the documents") and
# the web grounding line would compete with the arbitration.
KB_THEN_WEB_DOCUMENTS_HEADER = "The user's documents were searched first, with the same query:"
KB_THEN_WEB_WEB_HEADER = "Then the web:"
KB_THEN_WEB_ARBITRATION = (
    "When the document excerpts answer the question, answer from them and name "
    "the source document; use the web results only for what the documents do "
    "not cover, and cite their source URLs."
)


def _kb_part(excerpts: Optional[List[KbExcerpt]], question: str) -> str:
    if excerpts is None:
        return KB_SEARCH_FAILED_TEXT
    if not excerpts:
        return KB_NO_EXCERPTS_FACT
    return build_kb_context_block(excerpts=excerpts, question=question, reminder=False)


def _web_part(results, token_budget: int) -> str:
    if isinstance(results, str):
        return results
    if not results:
        return _WEB_NO_RESULTS_TEXT
    return format_web_blocks(results, token_budget)


def kb_then_web_result(
    question: str, excerpts: Optional[List[KbExcerpt]], web_results, web_token_budget: int
) -> str:
    """The one tool result that answers a ``web_search`` call the guard
    preceded with a Knowledge Base search: the documents' part (excerpts, or
    the fact that there were none, or that the store failed), the web's part
    (snippets, no results, or the error text), the arbitration, and the
    answer-language line in ``question``'s language (the user's words,
    ``turn_question``), once, last. Paragraphs are separated by a blank
    line, which ``kb_then_web_answer`` relies on to drop the frame."""
    return "\n\n".join(
        [
            KB_THEN_WEB_DOCUMENTS_HEADER,
            _kb_part(excerpts, question),
            KB_THEN_WEB_WEB_HEADER,
            _web_part(web_results, web_token_budget),
            KB_THEN_WEB_ARBITRATION,
            answer_language_line(question),
        ]
    )


def kb_then_web_answer(result_text: str) -> str:
    """What the user is shown when the model answers a guarded turn with no
    text (#90 fallback): the result's content -- the attributed excerpts and
    snippets, or what stood for them -- without the frame written for the
    model (headers, arbitration, excerpt header, answer-language line)."""
    frame = {
        KB_THEN_WEB_DOCUMENTS_HEADER,
        KB_THEN_WEB_WEB_HEADER,
        KB_THEN_WEB_ARBITRATION,
        *KB_EXCERPT_HEADERS,
        *ANSWER_LANGUAGE_LINES,
    }
    paragraphs = [p for p in result_text.split("\n\n") if p.strip() not in frame]
    return "\n\n".join(paragraphs).strip()


# ===================== Past turns' results =====================

# The search tools, whose results lose their instruction lines on later turns.
SEARCH_TOOLS = frozenset({"search_knowledge_base", "web_search"})
# The shell's tool, whose past output a later turn sends cut (#541).
SHELL_TOOL_NAME = "bash"
# The tools whose results a later turn sends as their light copy.
LIGHT_COPY_TOOLS = SEARCH_TOOLS | {SHELL_TOOL_NAME}
# What a later turn reads of a shell command's output: its beginning and its
# end, about 300 tokens in all.
PAST_SHELL_HEAD_CHARS = 800
PAST_SHELL_TAIL_CHARS = 400
# What a later turn reads of a search call the tool node answered with an
# error (``status="error"``: bad arguments, a raised tool): the fact alone,
# without LangGraph's "Please fix the error and try again." order.
SEARCH_CALL_FAILED_TEXT = "[the search call failed]"
# The rate-limited web failure, as it ends a result.
_WEB_RATE_LIMITED_TEXT = (
    f"{WEB_SEARCH_ERROR_PREFIX}{WEB_RATE_LIMITED_FACT}{WEB_RATE_LIMITED_ADVICE}"
)

# The instruction lines a search result ends with, written for the turn that
# fetched it: one reminder (the Knowledge Base grounding reminder in any of
# its languages, the web citation line, or the KB-before-web arbitration),
# then the answer-language line. The two are cut together, from the very end
# only: content that merely resembles one of them is never cut.
_INSTRUCTION_TAILS = tuple(
    f"\n\n{reminder}\n\n{language_line}"
    for reminder in sorted({*KB_REMINDERS, WEB_CITATION_REMINDER, KB_THEN_WEB_ARBITRATION})
    for language_line in sorted(ANSWER_LANGUAGE_LINES)
)


def past_result_text(name: Optional[str], text, status: Optional[str] = None):
    """What a later turn's request carries of a ``name`` tool result.

    A Knowledge Base or web search result (``SEARCH_TOOLS``) loses the
    instruction lines it carried for the turn that searched -- the grounding
    reminder, the citation line or the arbitration line, and the
    answer-language line -- and keeps its content: the headers, the excerpts
    and snippets, and their sources (document names, titles and URLs). An
    empty Knowledge Base search keeps its fact without the order to tell the
    user, a rate-limited web search its cause without the advice to try
    again later, and a call the tool node answered with an error
    (``status="error"``) becomes ``SEARCH_CALL_FAILED_TEXT``. A result with
    no such lines (a failed search, no web results, another error text) and
    any other tool's result are returned as they are.

    Deterministic, and applied ONCE, to the result as the tool returned it:
    a document excerpt that ends exactly like these lines is followed by the
    result's own lines, so only those are cut; cutting the copy again could
    take the document's. Whoever reads a copy already made (the summarizer's
    pool) counts it as it is.

    A shell command's output (``bash``) keeps its first
    ``PAST_SHELL_HEAD_CHARS`` and its last ``PAST_SHELL_TAIL_CHARS``
    characters, with how many were left out between them: a later turn
    keeps what the command did and how it ended (its exit code is the last
    line), not a long listing. An output already that short is kept whole.
    """
    if name == SHELL_TOOL_NAME and isinstance(text, str):
        return _past_shell_output(text)
    if name not in SEARCH_TOOLS or not isinstance(text, str):
        return text
    if status == "error":
        return SEARCH_CALL_FAILED_TEXT
    if text == KB_NO_EXCERPTS_TEXT:
        return KB_NO_EXCERPTS_FACT
    for tail in _INSTRUCTION_TAILS:
        if text.endswith(tail):
            text = text[: -len(tail)]
            break
    if text.endswith(_WEB_RATE_LIMITED_TEXT):
        text = text[: -len(WEB_RATE_LIMITED_ADVICE)]
    return text


def _past_shell_output(text: str) -> str:
    head, tail = PAST_SHELL_HEAD_CHARS, PAST_SHELL_TAIL_CHARS
    # A copy already made is longer than the two parts only by its marker
    # line: never cut twice.
    if len(text) <= head + tail + 80:
        return text
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[... {omitted} characters omitted ...]\n{text[-tail:]}"
