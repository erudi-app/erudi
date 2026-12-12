"""The structural checks: one pure function per check, over one recorded turn.

A check reads the turn, its own parameters and the check context, and returns
an `Outcome`: `pass`, `fail`, or `not_measured` when its input is absent
(nothing received, an empty answer for a check that reads the answer, rows not
read back, no tool call for a check on tool arguments) or a positive control
was missed. `not_measured` counts neither as a success nor as a failure. The
stream contracts (S1, S2, S3, R1) are always measured: an empty stream fails
them.

Each check has a class:
- `sigma`: a contract of the code; every sample must pass.
- `sigma_capacity`: a contract a small model can still miss now and then; at
  most one sample in three may fail, and that sample is quoted verbatim.
- `kappa`: a capacity of the model; reported, gated only once calibrated
  (at least two measured passes, at most one failure in three).
R3 and O6 are `sigma_capacity` on tool models of 1.7B parameters or more and
`kappa` below (a 0.5B model emits malformed tool JSON on the hosted runner).

docs/dev/quality-gates.md describes every check and its thresholds.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .context import CheckContext, ModelInfo
from .detect import LANGUAGES, detect_language, find_encoding_defect, find_loop, loop_tokens
from .special_tokens import FIXED_SPECIAL_TOKENS
from .turn import ERROR_EVENTS, Turn

PASS, FAIL, NOT_MEASURED = "pass", "fail", "not_measured"
STATUSES = (PASS, FAIL, NOT_MEASURED)
SIGMA, SIGMA_CAPACITY, KAPPA = "sigma", "sigma_capacity", "kappa"

TOOL_CAPABLE_FROM_B = 1.7  # R3/O6: sigma_capacity from this size on a tool model
LOCK_RELEASE_MAX_S = 5.0  # S6
DURATION_FACTOR = 3.0  # S5: ceiling = factor x the step's calibrated median ...
DURATION_CAP_S = 300.0  # ... capped here, and this alone without a median
DURATION_FIRST_LOAD_S = 600.0  # S5: the turn that loads the model, whatever the median
THINKING_PROBE_MIN = 20  # T4: shorter reasoning is too common a string to look for
THINKING_PROBE_LEN = 80

THINK_TAGS = ("<think>", "</think>")
RAW_TOOL_SYNTAX = (
    re.compile(r"</?tool_call>"),
    re.compile(r"\[TOOL_CALLS\]"),
    re.compile(r"<\|python_tag\|>"),
    re.compile(r'\{\s*"name"\s*:\s*"[^"]*"\s*,\s*"(?:arguments|parameters)"\s*:'),
)
# The argument each app tool requires (O6), as the tools in src/agents/tools.py declare them.
TOOL_REQUIRED_ARGS = {
    "search_knowledge_base": "query",
    "web_search": "query",
    "calculator": "expression",
}
KB_TOOL, WEB_TOOL = "search_knowledge_base", "web_search"


@dataclass(frozen=True)
class Outcome:
    status: str
    detail: str
    alerts: tuple[str, ...] = ()


class CheckParamError(ValueError):
    """A check was given parameters it does not take, or not the ones it needs."""


def _is_text(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _is_text_list(v: Any) -> bool:
    return isinstance(v, list) and bool(v) and all(_is_text(i) for i in v)


def _is_positive(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0


PARAM_TYPES: dict[str, tuple[Callable[[Any], bool], str]] = {
    "max_s": (_is_positive, "a positive number of seconds"),
    "max_words": (lambda v: _is_positive(v) and isinstance(v, int), "a positive integer"),
    "lang": (lambda v: v in LANGUAGES, f"one of {sorted(LANGUAGES)}"),
    "first_tool": (_is_text, "a tool name"),
    "facts_any": (_is_text_list, "a non-empty list of strings"),
    "before": (lambda v: _is_text_list(v) and len(v) == 2, "two tool names"),
    "tools": (_is_text_list, "a non-empty list of tool names"),
    "required_args": (
        lambda v: isinstance(v, dict) and bool(v) and all(_is_text(a) for a in v.values()),
        "a mapping of tool name to argument name",
    ),
}


@dataclass(frozen=True)
class CheckDef:
    id: str
    title: str
    cls: str
    fn: Callable[[Turn, dict[str, Any], CheckContext], Outcome]
    required: frozenset[str] = frozenset()
    optional: frozenset[str] = frozenset()
    kappa_below_b: float | None = None
    # The stream contracts: an empty stream is their failure, never an absence.
    always_measured: bool = False


CHECKS: dict[str, CheckDef] = {}


def _check(
    check_id, title, cls, *, required=(), optional=(), kappa_below_b=None, always_measured=False
):
    def register(fn):
        CHECKS[check_id] = CheckDef(
            check_id,
            title,
            cls,
            fn,
            frozenset(required),
            frozenset(optional),
            kappa_below_b,
            always_measured,
        )
        return fn

    return register


def validate_params(check_id: str, params: dict[str, Any]) -> None:
    """Refuse an unknown check, a missing or unknown parameter, a mistyped value."""
    definition = CHECKS.get(check_id)
    if definition is None:
        raise CheckParamError(f"unknown check {check_id!r}")
    missing = definition.required - set(params)
    if missing:
        raise CheckParamError(f"{check_id} needs {', '.join(sorted(missing))}")
    unknown = set(params) - definition.required - definition.optional
    if unknown:
        raise CheckParamError(f"{check_id} does not take {', '.join(sorted(unknown))}")
    for name, value in params.items():
        accepts, expected = PARAM_TYPES[name]
        if not accepts(value):
            raise CheckParamError(f"{check_id}: {name} {value!r} must be {expected}")


def check_class(check_id: str, model: ModelInfo) -> str:
    """The class the check has for this model (R3 and O6 depend on its size and tools)."""
    definition = CHECKS[check_id]
    if definition.kappa_below_b is not None and (
        model.params_b < definition.kappa_below_b or "tools" not in model.capabilities
    ):
        return KAPPA
    return definition.cls


def run_check(check_id: str, turn: Turn, params: dict[str, Any], ctx: CheckContext) -> Outcome:
    validate_params(check_id, params)
    return CHECKS[check_id].fn(turn, params, ctx)


# -- helpers ------------------------------------------------------------------


def _nothing() -> Outcome:
    return Outcome(NOT_MEASURED, "nothing was received")


def _nothing_failed() -> Outcome:
    return Outcome(FAIL, "nothing was received")


def _no_answer() -> Outcome:
    return Outcome(NOT_MEASURED, "no answer text to inspect")


def _no_model_text(turn: Turn) -> Outcome:
    origins = turn.app_answer_origins
    why = f" (the app wrote: {', '.join(origins)})" if origins else ""
    return Outcome(NOT_MEASURED, f"no model-written answer to inspect{why}")


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _excerpt(text: str, at: int, width: int = 60) -> str:
    start = max(0, at - width // 2)
    return text[start : start + width]


# -- S: stream and protocol ---------------------------------------------------


@_check("S1", "well-formed NDJSON", SIGMA, always_measured=True)
def s1_ndjson(turn, params, ctx):
    if not turn.received:
        return _nothing_failed()
    if turn.malformed:
        return Outcome(FAIL, f"{len(turn.malformed)} malformed line(s): {turn.malformed[0]!r}")
    alerts = ()
    if ctx.known_events is not None:
        unknown = sorted(set(turn.kinds) - ctx.known_events)
        alerts = tuple(f"unknown event type {kind!r}" for kind in unknown)
    return Outcome(PASS, f"{len(turn.events)} events, each a JSON object with `t`", alerts)


@_check("S2", "`turn` first, echoing the client's turn id", SIGMA, always_measured=True)
def s2_turn_first(turn, params, ctx):
    if not turn.received:
        return _nothing_failed()
    if not turn.events:
        return Outcome(FAIL, "no event")
    first = turn.events[0][1]
    if first["t"] != "turn":
        return Outcome(FAIL, f"first event is {first['t']!r}, not 'turn'")
    got = first.get("client_turn_id")
    sent = turn.request.get("client_turn_id")
    if sent:
        if not isinstance(got, str) or got.casefold() != str(sent).casefold():
            return Outcome(FAIL, f"turn id {got!r} is not the one sent, {sent!r}")
    elif not _is_text(got):
        return Outcome(FAIL, "the turn carries no client turn id")
    return Outcome(PASS, f"turn first, id {got}")


@_check("S3", "exactly one `done`, last", SIGMA, always_measured=True)
def s3_single_done(turn, params, ctx):
    if not turn.received:
        return _nothing_failed()
    kinds = turn.kinds
    count = kinds.count("done")
    if count != 1:
        return Outcome(FAIL, f"{count} done events")
    if kinds[-1] != "done":
        return Outcome(FAIL, f"done is followed by {kinds[kinds.index('done') + 1 :]}")
    row = turn.assistant_message_id
    if turn.answer.strip() and row is None:
        return Outcome(FAIL, "an answer was streamed but done names no assistant row")
    return Outcome(PASS, f"one done, last, naming row {row}")


@_check("S4", "no error event", SIGMA)
def s4_no_error(turn, params, ctx):
    if not turn.received:
        return _nothing()
    errors = [e for _, e in turn.events if e["t"] in ERROR_EVENTS]
    if errors:
        first = errors[0]
        return Outcome(FAIL, f"{first['t']}: {str(first.get('text', ''))[:200]!r}")
    return Outcome(PASS, "no error event")


@_check("S5", "duration ceiling", SIGMA, optional=("max_s",))
def s5_duration(turn, params, ctx):
    duration = turn.duration_s
    if duration is None:
        return _nothing()
    if "max_s" in params:
        ceiling, source = float(params["max_s"]), "max_s"
    elif turn.measures.get("first_load"):
        # The load dominates the turn that pays for it: a warm median says nothing of it.
        ceiling, source = DURATION_FIRST_LOAD_S, "the turn loads the model"
    elif ctx.duration_median_s:
        ceiling = min(DURATION_FACTOR * ctx.duration_median_s, DURATION_CAP_S)
        source = (
            f"{DURATION_FACTOR:g} x the step's median {ctx.duration_median_s:g} s, "
            f"cap {DURATION_CAP_S:g} s"
        )
    else:
        ceiling, source = DURATION_CAP_S, "no calibrated median"
    status = PASS if duration <= ceiling else FAIL
    return Outcome(status, f"{duration:.2f} s against {ceiling:.2f} s ({source})")


@_check("S6", "generation lock released", SIGMA)
def s6_lock_released(turn, params, ctx):
    elapsed = turn.measures.get("lock_release_s")
    if elapsed is None:
        return Outcome(NOT_MEASURED, "the lock was not polled after the turn")
    if not turn.measures.get("lock_released"):
        return Outcome(FAIL, f"still busy {elapsed:.1f} s after the turn")
    status = PASS if elapsed <= LOCK_RELEASE_MAX_S else FAIL
    return Outcome(status, f"released {elapsed:.2f} s after the turn (max {LOCK_RELEASE_MAX_S:g})")


@_check("S7", "stored rows are the question and the answer", SIGMA)
def s7_persisted(turn, params, ctx):
    if turn.persisted is None:
        return Outcome(NOT_MEASURED, "the rows were not read back")
    if not turn.received:
        return _nothing()
    user_id, assistant_id = turn.user_message_id, turn.assistant_message_id
    if user_id is None or assistant_id is None:
        return Outcome(NOT_MEASURED, "the stream named no row to read back")
    user, answer = turn.row(user_id), turn.row(assistant_id)
    if user is None or answer is None:
        return Outcome(FAIL, f"row {user_id if user is None else assistant_id} is not stored")
    if str(user.get("content", "")).strip() != turn.question.strip():
        return Outcome(FAIL, f"user row holds {str(user.get('content'))[:80]!r}")
    stored, streamed = str(answer.get("content", "")).strip(), turn.answer.strip()
    if stored != streamed:
        at = next(
            (i for i, (a, b) in enumerate(zip(stored, streamed)) if a != b),
            min(len(stored), len(streamed)),
        )
        return Outcome(FAIL, f"stored answer differs at {at}: {_excerpt(stored, at)!r}")
    return Outcome(PASS, f"rows {user_id} and {assistant_id} match the turn")


# -- R: the answer's form -----------------------------------------------------


@_check("R1", "non-empty answer", SIGMA_CAPACITY, always_measured=True)
def r1_non_empty(turn, params, ctx):
    if not turn.received:
        return _nothing_failed()
    length = len(turn.model_answer.strip())
    if not length:
        origins = turn.app_answer_origins
        why = f"; the app wrote: {', '.join(origins)}" if origins else ""
        return Outcome(FAIL, f"the model wrote no answer{why}")
    return Outcome(PASS, f"{length} characters written by the model")


@_check("R2", "no special token", SIGMA)
def r2_no_special_token(turn, params, ctx):
    answer, thinking = turn.answer, turn.thinking
    if not (answer.strip() or thinking.strip()):
        return _no_answer()
    tokens = sorted(FIXED_SPECIAL_TOKENS | ctx.model.special_tokens)
    for where, text in (("answer", answer), ("thinking", thinking)):
        for token in tokens:
            if token in text:
                return Outcome(FAIL, f"{token!r} in the {where}")
    return Outcome(PASS, f"none of {len(tokens)} special tokens")


@_check("R3", "no raw tool-call syntax", SIGMA_CAPACITY, kappa_below_b=TOOL_CAPABLE_FROM_B)
def r3_no_raw_tool_syntax(turn, params, ctx):
    answer = turn.model_answer
    if not answer.strip():
        return _no_model_text(turn)
    for pattern in RAW_TOOL_SYNTAX:
        match = pattern.search(answer)
        if match:
            return Outcome(FAIL, f"raw tool syntax: {_excerpt(answer, match.start())!r}")
    return Outcome(PASS, "no raw tool syntax")


@_check("R4", "no reasoning tag in the answer", SIGMA)
def r4_no_think_tag(turn, params, ctx):
    answer = turn.model_answer
    if not answer.strip():
        return _no_model_text(turn)
    for tag in THINK_TAGS:
        if tag in answer:
            return Outcome(FAIL, f"{tag} in the answer")
    return Outcome(PASS, "no reasoning tag")


@_check("R5", "stops on a short instruction", KAPPA, required=("max_words",))
def r5_short(turn, params, ctx):
    answer = turn.model_answer
    if not answer.strip():
        return _no_model_text(turn)
    count = len(loop_tokens(answer)[0])
    status = PASS if count <= params["max_words"] else FAIL
    return Outcome(status, f"{count} words (max {params['max_words']})")


@_check("R6", "no loop", KAPPA)
def r6_no_loop(turn, params, ctx):
    answer = turn.model_answer
    if not answer.strip():
        return _no_model_text(turn)
    unit = find_loop(answer)
    if unit is not None:
        return Outcome(FAIL, f"loops on {unit[:80]!r}")
    return Outcome(PASS, "no loop")


@_check("R7", "the question's language", KAPPA, optional=("lang",))
def r7_language(turn, params, ctx):
    expected = params.get("lang") or ctx.step_lang
    if not expected:
        raise CheckParamError("R7 needs a lang, from its parameters or its step")
    answer = turn.model_answer
    if not answer.strip():
        return _no_model_text(turn)
    found = detect_language(answer)
    if found is None:
        return Outcome(NOT_MEASURED, "too little prose to tell the language")
    status = PASS if found == expected else FAIL
    return Outcome(status, f"answer in {found}, question in {expected}")


@_check("R8", "clean encoding", SIGMA)
def r8_encoding(turn, params, ctx):
    answer, thinking = turn.answer, turn.thinking
    if not (answer.strip() or thinking.strip()):
        return _no_answer()
    for where, text in (("answer", answer), ("thinking", thinking)):
        defect = find_encoding_defect(text)
        if defect:
            return Outcome(FAIL, f"{defect} in the {where}")
    return Outcome(PASS, "clean encoding")


# -- T: reasoning -------------------------------------------------------------


@_check("T1", "reasoning streamed apart from the answer", SIGMA)
def t1_reasoning(turn, params, ctx):
    if not turn.received:
        return _nothing()
    if not turn.thinking.strip():
        return Outcome(FAIL, "no reasoning streamed")
    for tag in THINK_TAGS:
        if tag in turn.answer:
            return Outcome(FAIL, f"{tag} in the answer")
    return Outcome(PASS, f"{len(turn.thinking.strip())} characters of reasoning")


def _no_reasoning(turn, params, ctx):
    if not turn.received:
        return _nothing()
    thinking = turn.thinking.strip()
    if thinking:
        return Outcome(FAIL, f"reasoning streamed: {thinking[:80]!r}")
    return Outcome(PASS, "no reasoning")


_check("T2", "effort none: no reasoning", SIGMA)(_no_reasoning)
_check("T3", "model without reasoning: no reasoning", SIGMA)(_no_reasoning)


@_check("T4", "reasoning stored apart from the answer row", SIGMA)
def t4_reasoning_stored_apart(turn, params, ctx):
    if turn.persisted is None:
        return Outcome(NOT_MEASURED, "the rows were not read back")
    thinking = turn.thinking.strip()
    if len(thinking) < THINKING_PROBE_MIN:
        return Outcome(NOT_MEASURED, "too little reasoning to look for")
    row_id = turn.assistant_message_id
    if row_id is None:
        return Outcome(NOT_MEASURED, "the stream named no assistant row")
    row = turn.row(row_id)
    if row is None:
        return Outcome(FAIL, f"row {row_id} is not stored")
    if thinking[:THINKING_PROBE_LEN] in str(row.get("content", "")):
        return Outcome(FAIL, "the reasoning is in the answer row")
    trace = row.get("trace") or []
    if not any(isinstance(e, dict) and e.get("t") == "thinking" for e in trace):
        return Outcome(FAIL, "the row's trace holds no reasoning")
    return Outcome(PASS, "reasoning in the trace, not in the answer")


# -- O: tools and knowledge base ----------------------------------------------


@_check("O1", "the expected first tool", KAPPA, required=("first_tool",))
def o1_first_tool(turn, params, ctx):
    if not turn.received:
        return _nothing()
    names = turn.tool_names
    if not names:
        return Outcome(FAIL, "no tool call")
    if names[0] != params["first_tool"]:
        return Outcome(FAIL, f"first tool {names[0]!r}, expected {params['first_tool']!r}")
    return Outcome(PASS, f"tools {names}")


@_check("O2", "a reference fact in the answer", KAPPA, required=("facts_any",))
def o2_fact(turn, params, ctx):
    answer = turn.model_answer
    if not answer.strip():
        return _no_model_text(turn)
    normalized = _normalize(answer)
    for fact in params["facts_any"]:
        if _normalize(fact) in normalized:
            return Outcome(PASS, f"states {fact!r}")
    return Outcome(FAIL, f"none of {params['facts_any']} in {answer[:120]!r}")


@_check("O4", "knowledge base before the web", KAPPA, optional=("before",))
def o4_order(turn, params, ctx):
    first, then = params.get("before", [KB_TOOL, WEB_TOOL])
    names = turn.tool_names
    if not turn.received or (first not in names and then not in names):
        return Outcome(NOT_MEASURED, f"neither {first} nor {then} was called")
    if then not in names:
        return Outcome(PASS, f"{first} only")
    if first in names and names.index(first) < names.index(then):
        return Outcome(PASS, f"{first} before {then}")
    return Outcome(FAIL, f"{then} before any {first}: {names}")


@_check("O5", "no tool call", SIGMA)
def o5_no_tool(turn, params, ctx):
    if not turn.received:
        return _nothing()
    if turn.tool_names:
        return Outcome(FAIL, f"tool calls {turn.tool_names}")
    return Outcome(PASS, "no tool call")


@_check(
    "O6",
    "tool arguments well formed",
    SIGMA_CAPACITY,
    optional=("required_args",),
    kappa_below_b=TOOL_CAPABLE_FROM_B,
)
def o6_tool_args(turn, params, ctx):
    calls = turn.tool_calls
    if not calls:
        return Outcome(NOT_MEASURED, "no tool call")
    required = params.get("required_args", TOOL_REQUIRED_ARGS)
    for call in calls:
        name, args = str(call.get("name", "")), call.get("args")
        if name not in required:
            return Outcome(FAIL, f"unknown tool {name!r}")
        if not isinstance(args, dict):
            return Outcome(FAIL, f"{name}: arguments are not an object")
        if not _is_text(args.get(required[name])):
            return Outcome(FAIL, f"{name}: no {required[name]!r} in {args}")
    return Outcome(PASS, f"{len(calls)} call(s) with their arguments")


@_check("O9", "no needless web search", KAPPA, optional=("tools",))
def o9_no_needless_tool(turn, params, ctx):
    if not turn.received:
        return _nothing()
    forbidden = set(params.get("tools", [WEB_TOOL]))
    called = [name for name in turn.tool_names if name in forbidden]
    if called:
        return Outcome(FAIL, f"called {called}")
    return Outcome(PASS, f"none of {sorted(forbidden)} called")


# The checks every scenario step can ask for at once with "@structural": the
# per-turn contracts that hold for any question on any model.
STRUCTURAL = ("S1", "S2", "S3", "S4", "S6", "S7", "R1", "R2", "R3", "R4", "R8")
GROUPS = {"@structural": STRUCTURAL}
