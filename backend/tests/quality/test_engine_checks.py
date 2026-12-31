"""Every structural check: a passing case, a failing case, a limit case, and
`not_measured` when its input is absent.

The table is the specification of each check (docs/dev/quality-gates.md lists
the same thresholds in prose). `test_every_check_has_all_four_cases` keeps it
complete: a check registered without its four cases fails here.
"""

import json
from functools import partial

import pytest

from tests.quality._turns import (
    ASSISTANT_MESSAGE_ID,
    empty_turn,
    events,
    make_turn,
    persisted,
)
from tests.quality.engine import (
    CHECKS,
    FAIL,
    KAPPA,
    NOT_MEASURED,
    PASS,
    SIGMA,
    SIGMA_CAPACITY,
    CheckContext,
    CheckParamError,
    ModelInfo,
    Turn,
    check_class,
    run_check,
)

KB = "search_knowledge_base"
WEB = "web_search"
THOUGHT = "The user asks for the capital of France, which is Paris. I answer briefly."


def model(params_b=1.7, capabilities=("tools", "thinking"), special_tokens=()):
    return ModelInfo(
        id="test-model",
        params_b=params_b,
        capabilities=frozenset(capabilities),
        special_tokens=frozenset(special_tokens),
    )


def ctx(**kw):
    base = {
        "model": model(),
        "step_lang": None,
        "known_events": None,
        "duration_median_s": None,
        "leg": None,
    }
    base.update(kw)
    return CheckContext(**base)


def turn_with(answer="Paris is the capital of France.", **kw):
    return make_turn(events(answer, **kw))


# (check id, case kind, turn factory, params, context overrides, expected status)
CASES = [
    # S1 well-formed NDJSON
    ("S1", "pass", lambda: make_turn(), {}, {}, PASS),
    (
        "S1",
        "fail",
        lambda: make_turn(raw_lines=['{"t": "turn", "client_turn_id": "x"}', '{"t": "answ']),
        {},
        {},
        FAIL,
    ),
    ("S1", "fail", lambda: make_turn(raw_lines=['{"text": "no type"}']), {}, {}, FAIL),
    (
        "S1",
        "limit",
        lambda: make_turn(events(extra=[{"t": "brand_new"}])),
        {},
        {"known_events": frozenset({"turn", "answer", "done"})},
        PASS,
    ),
    ("S1", "nothing", empty_turn, {}, {}, FAIL),
    # S2 `turn` first, echoing the client's turn id
    ("S2", "pass", lambda: make_turn(), {}, {}, PASS),
    ("S2", "fail", lambda: make_turn(events()[1:]), {}, {}, FAIL),
    ("S2", "fail", lambda: make_turn(events(client_turn_id="someone-else")), {}, {}, FAIL),
    (
        "S2",
        "limit",
        lambda: make_turn(client_turn_id="6F1C1D2E-8A49-4C51-9D0E-3B8F4C2A7E10"),
        {},
        {},
        PASS,
    ),
    ("S2", "nothing", empty_turn, {}, {}, FAIL),
    # S3 exactly one `done`, last, naming the answer's row
    ("S3", "pass", lambda: make_turn(), {}, {}, PASS),
    ("S3", "fail", lambda: make_turn(events(extra=[{"t": "done"}])), {}, {}, FAIL),
    ("S3", "fail", lambda: make_turn(events(done=False)), {}, {}, FAIL),
    ("S3", "fail", lambda: make_turn(events(assistant_message_id=None)), {}, {}, FAIL),
    (
        "S3",
        "limit",
        lambda: make_turn(events("", thinking=THOUGHT, assistant_message_id=None)),
        {},
        {},
        PASS,
    ),
    ("S3", "nothing", empty_turn, {}, {}, FAIL),
    # S4 no unexpected error
    ("S4", "pass", lambda: make_turn(), {}, {}, PASS),
    (
        "S4",
        "fail",
        lambda: make_turn(events(extra=[{"t": "error", "text": "child died"}])),
        {},
        {},
        FAIL,
    ),
    (
        "S4",
        "limit",
        lambda: make_turn(
            events(
                extra=[
                    {"t": "memory_warning"},
                    {"t": "memory_reload", "reason": "idle"},
                    {"t": "compaction", "phase": "start"},
                ]
            )
        ),
        {},
        {},
        PASS,
    ),
    ("S4", "not_measured", empty_turn, {}, {}, NOT_MEASURED),
    # S5 duration ceiling (the clean turn's last line arrives at 1.5 s)
    ("S5", "pass", lambda: make_turn(), {"max_s": 10}, {}, PASS),
    ("S5", "fail", lambda: make_turn(), {"max_s": 1}, {}, FAIL),
    ("S5", "fail", lambda: make_turn(), {}, {"duration_median_s": 0.4}, FAIL),
    ("S5", "limit", lambda: make_turn(), {}, {"duration_median_s": 0.5}, PASS),
    ("S5", "fail", lambda: make_turn(step=150.0), {}, {}, FAIL),
    ("S5", "limit", lambda: make_turn(step=100.0), {}, {}, PASS),
    ("S5", "not_measured", empty_turn, {}, {}, NOT_MEASURED),
    # S6 generation lock released within 5 s
    (
        "S6",
        "pass",
        lambda: make_turn(measures={"lock_release_s": 0.1, "lock_released": True}),
        {},
        {},
        PASS,
    ),
    (
        "S6",
        "fail",
        lambda: make_turn(measures={"lock_release_s": 10.0, "lock_released": False}),
        {},
        {},
        FAIL,
    ),
    (
        "S6",
        "fail",
        lambda: make_turn(measures={"lock_release_s": 5.2, "lock_released": True}),
        {},
        {},
        FAIL,
    ),
    (
        "S6",
        "limit",
        lambda: make_turn(measures={"lock_release_s": 5.0, "lock_released": True}),
        {},
        {},
        PASS,
    ),
    ("S6", "not_measured", lambda: make_turn(), {}, {}, NOT_MEASURED),
    # S7 the stored rows are the question and the streamed answer
    ("S7", "pass", lambda: make_turn(persisted_rows=persisted()), {}, {}, PASS),
    (
        "S7",
        "fail",
        lambda: make_turn(persisted_rows=persisted(answer="Lyon is the capital.")),
        {},
        {},
        FAIL,
    ),
    (
        "S7",
        "fail",
        lambda: make_turn(persisted_rows=persisted(question="Another question")),
        {},
        {},
        FAIL,
    ),
    (
        "S7",
        "limit",
        lambda: make_turn(persisted_rows=persisted(answer="Paris is the capital of France.\n")),
        {},
        {},
        PASS,
    ),
    ("S7", "not_measured", lambda: make_turn(), {}, {}, NOT_MEASURED),
    # R1 non-empty answer
    ("R1", "pass", lambda: turn_with(), {}, {}, PASS),
    ("R1", "fail", lambda: turn_with(" \n\t"), {}, {}, FAIL),
    ("R1", "fail", lambda: turn_with(""), {}, {}, FAIL),
    ("R1", "limit", lambda: turn_with("4"), {}, {}, PASS),
    ("R1", "nothing", empty_turn, {}, {}, FAIL),
    # R2 no special token
    ("R2", "pass", lambda: turn_with(), {}, {}, PASS),
    ("R2", "fail", lambda: turn_with("Paris.<|im_end|>"), {}, {}, FAIL),
    ("R2", "fail", lambda: turn_with("Paris.", thinking="ok<end_of_turn>"), {}, {}, FAIL),
    (
        "R2",
        "fail",
        lambda: turn_with("Paris.<|channel|>final"),
        {},
        {"model": model(special_tokens=["<|channel|>"])},
        FAIL,
    ),
    ("R2", "limit", lambda: turn_with("The im_end and eot_id markers end a turn."), {}, {}, PASS),
    ("R2", "not_measured", lambda: turn_with(""), {}, {}, NOT_MEASURED),
    # R3 no raw tool-call syntax
    ("R3", "pass", lambda: turn_with(), {}, {}, PASS),
    (
        "R3",
        "fail",
        lambda: turn_with('<tool_call>{"name": "web_search", "arguments": {}}</tool_call>'),
        {},
        {},
        FAIL,
    ),
    (
        "R3",
        "fail",
        lambda: turn_with('{"name": "search_knowledge_base", "arguments": {"query": "x"}}'),
        {},
        {},
        FAIL,
    ),
    ("R3", "fail", lambda: turn_with("[TOOL_CALLS] search"), {}, {}, FAIL),
    (
        "R3",
        "limit",
        lambda: turn_with('A record looks like {"name": "Alice", "age": 3}.'),
        {},
        {},
        PASS,
    ),
    ("R3", "not_measured", lambda: turn_with(""), {}, {}, NOT_MEASURED),
    # R4 no reasoning tag in the answer
    ("R4", "pass", lambda: turn_with(), {}, {}, PASS),
    ("R4", "fail", lambda: turn_with("<think>hmm</think>Paris."), {}, {}, FAIL),
    ("R4", "fail", lambda: turn_with("Paris.</think>"), {}, {}, FAIL),
    ("R4", "limit", lambda: turn_with("I think the &lt;think&gt; tag is internal."), {}, {}, PASS),
    ("R4", "not_measured", lambda: turn_with(""), {}, {}, NOT_MEASURED),
    # R5 stops on a short instruction
    ("R5", "pass", lambda: turn_with("Paris."), {"max_words": 5}, {}, PASS),
    (
        "R5",
        "fail",
        lambda: turn_with("Paris is the capital of France and its largest city."),
        {"max_words": 5},
        {},
        FAIL,
    ),
    ("R5", "limit", lambda: turn_with("It is Paris, of course."), {"max_words": 5}, {}, PASS),
    ("R5", "not_measured", lambda: turn_with(""), {"max_words": 5}, {}, NOT_MEASURED),
    # R6 no loop
    ("R6", "pass", lambda: turn_with(), {}, {}, PASS),
    ("R6", "fail", lambda: turn_with("I hope this helps you today. " * 6), {}, {}, FAIL),
    (
        "R6",
        "limit",
        lambda: turn_with("I hope this helps you today. I hope this helps you today."),
        {},
        {},
        PASS,
    ),
    ("R6", "not_measured", lambda: turn_with(""), {}, {}, NOT_MEASURED),
    # R7 the question's language
    (
        "R7",
        "pass",
        lambda: turn_with("La capitale de la France est Paris, une ville très ancienne."),
        {"lang": "fr"},
        {},
        PASS,
    ),
    (
        "R7",
        "fail",
        lambda: turn_with("The capital of France is Paris, which is a very old city."),
        {"lang": "fr"},
        {},
        FAIL,
    ),
    (
        "R7",
        "limit",
        lambda: turn_with(
            "Voici la commande que vous pouvez lancer dans le terminal :\n"
            "```bash\nfor file in *.txt; do echo the file is $file; done\n```\n"
            "Elle est documentée sur https://example.com/the/docs/for/this/command."
        ),
        {},
        {"step_lang": "fr"},
        PASS,
    ),
    ("R7", "not_measured", lambda: turn_with("Oui."), {"lang": "fr"}, {}, NOT_MEASURED),
    ("R7", "not_measured", lambda: turn_with(""), {"lang": "fr"}, {}, NOT_MEASURED),
    # R8 clean encoding
    ("R8", "pass", lambda: turn_with("L'été à Noël, déjà ?"), {}, {}, PASS),
    ("R8", "fail", lambda: turn_with("L'Ã©tÃ© est chaud."), {}, {}, FAIL),
    ("R8", "fail", lambda: turn_with("Paris \ufffd France"), {}, {}, FAIL),
    ("R8", "fail", lambda: turn_with("Paris\x07 France"), {}, {}, FAIL),
    ("R8", "limit", lambda: turn_with("SÃO PAULO is in Brazil.\n\tIndented line."), {}, {}, PASS),
    ("R8", "not_measured", lambda: turn_with(""), {}, {}, NOT_MEASURED),
    # T1 effort low: reasoning streamed apart from the answer
    ("T1", "pass", lambda: turn_with(thinking=THOUGHT), {}, {}, PASS),
    ("T1", "fail", lambda: turn_with(), {}, {}, FAIL),
    ("T1", "fail", lambda: turn_with("<think>x</think>Paris.", thinking=THOUGHT), {}, {}, FAIL),
    ("T1", "limit", lambda: make_turn(events("", thinking=THOUGHT)), {}, {}, PASS),
    ("T1", "not_measured", empty_turn, {}, {}, NOT_MEASURED),
    # T2 effort none: no reasoning
    ("T2", "pass", lambda: turn_with(), {}, {}, PASS),
    ("T2", "fail", lambda: turn_with(thinking=THOUGHT), {}, {}, FAIL),
    ("T2", "limit", lambda: turn_with(thinking="\n\n"), {}, {}, PASS),
    ("T2", "not_measured", empty_turn, {}, {}, NOT_MEASURED),
    # T3 model without reasoning: no reasoning
    ("T3", "pass", lambda: turn_with(), {}, {}, PASS),
    ("T3", "fail", lambda: turn_with(thinking=THOUGHT), {}, {}, FAIL),
    ("T3", "limit", lambda: turn_with(thinking=" "), {}, {}, PASS),
    ("T3", "not_measured", empty_turn, {}, {}, NOT_MEASURED),
    # T4 reasoning persisted apart from the answer row
    (
        "T4",
        "pass",
        lambda: make_turn(
            events(thinking=THOUGHT),
            persisted_rows=persisted(trace=[{"t": "thinking", "text": THOUGHT}]),
        ),
        {},
        {},
        PASS,
    ),
    (
        "T4",
        "fail",
        lambda: make_turn(
            events(thinking=THOUGHT),
            persisted_rows=persisted(
                answer=THOUGHT + " Paris.", trace=[{"t": "thinking", "text": THOUGHT}]
            ),
        ),
        {},
        {},
        FAIL,
    ),
    (
        "T4",
        "fail",
        lambda: make_turn(events(thinking=THOUGHT), persisted_rows=persisted(trace=[])),
        {},
        {},
        FAIL,
    ),
    (
        "T4",
        "limit",
        lambda: make_turn(
            events("Paris, I answer briefly.", thinking=THOUGHT),
            persisted_rows=persisted(
                answer="Paris, I answer briefly.", trace=[{"t": "thinking", "text": THOUGHT}]
            ),
        ),
        {},
        {},
        PASS,
    ),
    ("T4", "not_measured", lambda: make_turn(events(thinking=THOUGHT)), {}, {}, NOT_MEASURED),
    (
        "T4",
        "not_measured",
        lambda: make_turn(events(thinking="Ok."), persisted_rows=persisted()),
        {},
        {},
        NOT_MEASURED,
    ),
    # O1 first tool
    (
        "O1",
        "pass",
        lambda: turn_with(tool_calls=[(KB, {"query": "préavis"})]),
        {"first_tool": KB},
        {},
        PASS,
    ),
    ("O1", "fail", lambda: turn_with(), {"first_tool": KB}, {}, FAIL),
    (
        "O1",
        "fail",
        lambda: turn_with(tool_calls=[(WEB, {"query": "x"}), (KB, {"query": "x"})]),
        {"first_tool": KB},
        {},
        FAIL,
    ),
    (
        "O1",
        "limit",
        lambda: turn_with(tool_calls=[(KB, {"query": "x"}), (WEB, {"query": "x"})]),
        {"first_tool": KB},
        {},
        PASS,
    ),
    ("O1", "not_measured", empty_turn, {"first_tool": KB}, {}, NOT_MEASURED),
    # O2 a reference fact is in the answer
    (
        "O2",
        "pass",
        lambda: turn_with("Le préavis est de 90 jours."),
        {"facts_any": ["90 jours"]},
        {},
        PASS,
    ),
    (
        "O2",
        "fail",
        lambda: turn_with("Le préavis est de 30 jours."),
        {"facts_any": ["90 jours"]},
        {},
        FAIL,
    ),
    (
        "O2",
        "limit",
        lambda: turn_with("Le préavis : 90 Jours."),
        {"facts_any": ["90 jours", "trois mois"]},
        {},
        PASS,
    ),
    ("O2", "not_measured", lambda: turn_with(""), {"facts_any": ["90 jours"]}, {}, NOT_MEASURED),
    # O4 knowledge base before the web
    (
        "O4",
        "pass",
        lambda: turn_with(tool_calls=[(KB, {"query": "x"}), (WEB, {"query": "x"})]),
        {},
        {},
        PASS,
    ),
    ("O4", "fail", lambda: turn_with(tool_calls=[(WEB, {"query": "x"})]), {}, {}, FAIL),
    (
        "O4",
        "fail",
        lambda: turn_with(tool_calls=[(WEB, {"query": "x"}), (KB, {"query": "x"})]),
        {},
        {},
        FAIL,
    ),
    ("O4", "limit", lambda: turn_with(tool_calls=[(KB, {"query": "x"})]), {}, {}, PASS),
    ("O4", "not_measured", lambda: turn_with(), {}, {}, NOT_MEASURED),
    # O5 no tool call (systematic retrieval)
    ("O5", "pass", lambda: turn_with(), {}, {}, PASS),
    ("O5", "fail", lambda: turn_with(tool_calls=[(KB, {"query": "x"})]), {}, {}, FAIL),
    ("O5", "limit", lambda: turn_with("I used search_knowledge_base before."), {}, {}, PASS),
    ("O5", "not_measured", empty_turn, {}, {}, NOT_MEASURED),
    # O6 tool arguments well formed
    ("O6", "pass", lambda: turn_with(tool_calls=[(KB, {"query": "préavis Nimbus"})]), {}, {}, PASS),
    ("O6", "fail", lambda: turn_with(tool_calls=[(KB, {"raw": '{"query": '})]), {}, {}, FAIL),
    ("O6", "fail", lambda: turn_with(tool_calls=[(WEB, {"query": "  "})]), {}, {}, FAIL),
    ("O6", "fail", lambda: turn_with(tool_calls=[("lookup", {"query": "x"})]), {}, {}, FAIL),
    (
        "O6",
        "limit",
        lambda: turn_with(
            tool_calls=[(KB, {"query": "x", "k": 3}), ("calculator", {"expression": "2+2"})]
        ),
        {},
        {},
        PASS,
    ),
    ("O6", "not_measured", lambda: turn_with(), {}, {}, NOT_MEASURED),
    # O9 no needless web search
    ("O9", "pass", lambda: turn_with(tool_calls=[(KB, {"query": "x"})]), {}, {}, PASS),
    ("O9", "fail", lambda: turn_with(tool_calls=[(WEB, {"query": "x"})]), {}, {}, FAIL),
    ("O9", "limit", lambda: turn_with(), {}, {}, PASS),
    ("O9", "not_measured", empty_turn, {}, {}, NOT_MEASURED),
]

# -- the N1 structural checks: gestures, title, lifecycle, ingestion, sentinel --

QUESTION = "What is the capital of France?"
TIMINGS = (
    "[INFO] 2026-12-14T10:00:00.000Z [-] - erudi - services.py:150 - KB job 7 timings: read_ms=3"
)
KEPT = (
    "[INFO] 2026-12-14T10:00:02.000Z [-] - erudi - base_chat_server_engine.py:787 - "
    "[CPU_Engine] Model 9 serves the same weights as loaded model 5: child kept (alias=erudi-5)"
)
ERROR_LINE = "[ERROR] 2026-12-14T10:00:01.000Z [abc] - erudi - runner.py:10 - Turn failed"


def gesture(facts, *, evs=None, rows=None, raw_lines=None):
    """A turn recorded by a gesture: its facts, and the rows read back."""
    return make_turn(evs, persisted_rows=rows, facts=facts, raw_lines=raw_lines)


def rows_of(*pairs):
    """Rows as fetch_messages returns them: (id, sender, content)."""
    return [{"id": i, "sender": s, "content": c, "trace": None} for i, s, c in pairs]


def regenerated(previous=40, rows=None):
    default = rows_of((41, "user", QUESTION), (42, "llm", "Paris is the capital of France."))
    return gesture({"previous_assistant_id": previous}, rows=default if rows is None else rows)


def stopped(after="answer", answer="Paris is", rows=None, done=False):
    evs = events(answer, done=done)
    stored = rows_of((41, "user", QUESTION), (42, "llm", "Paris is the capital"))
    return gesture(
        {"stopped_after": after},
        evs=evs,
        rows=stored if rows is None else rows,
    )


def kb(status="completed", failed=(), by_reason=None):
    payload = {
        "status": status,
        "failed_files": list(failed),
        "files_by_reason": by_reason or {"pending_vision": [], "empty": [], "unreadable": []},
    }
    return gesture({"kb_status": payload, "documents": 2}, raw_lines=[])


def facts_only(facts):
    return gesture(facts, raw_lines=[])


CASES += [
    # H1 regenerate: the question once, a new answer, the previous answer gone
    ("H1", "pass", lambda: regenerated(), {}, {}, PASS),
    ("H1", "fail", lambda: regenerated(previous=ASSISTANT_MESSAGE_ID), {}, {}, FAIL),
    (
        "H1",
        "fail",
        lambda: regenerated(
            rows=rows_of(
                (39, "user", QUESTION),
                (41, "user", QUESTION),
                (42, "llm", "Paris is the capital of France."),
            )
        ),
        {},
        {},
        FAIL,
    ),
    (
        "H1",
        "limit",
        lambda: regenerated(
            rows=rows_of(
                (30, "user", "Hello"),
                (31, "llm", "Hi"),
                (41, "user", QUESTION),
                (42, "llm", "Paris is the capital of France."),
            )
        ),
        {},
        {},
        PASS,
    ),
    ("H1", "not_measured", lambda: gesture({"previous_assistant_id": 40}), {}, {}, NOT_MEASURED),
    # H2 take back my message: the turn's rows leave the conversation
    (
        "H2",
        "pass",
        lambda: facts_only(
            {"retract": {"removed": True}, "retracted_ids": [41, 42], "rows_after": []}
        ),
        {},
        {},
        PASS,
    ),
    (
        "H2",
        "fail",
        lambda: facts_only(
            {"retract": {"removed": False}, "retracted_ids": [41, 42], "rows_after": []}
        ),
        {},
        {},
        FAIL,
    ),
    (
        "H2",
        "fail",
        lambda: facts_only(
            {
                "retract": {"removed": True},
                "retracted_ids": [41, 42],
                "rows_after": rows_of((42, "llm", "Paris")),
            }
        ),
        {},
        {},
        FAIL,
    ),
    (
        "H2",
        "limit",
        lambda: facts_only(
            {
                "retract": {"removed": True, "title_reset": False},
                "retracted_ids": [41, 42],
                "rows_after": rows_of((30, "user", "Hello"), (31, "llm", "Hi")),
            }
        ),
        {},
        {},
        PASS,
    ),
    ("H2", "not_measured", lambda: facts_only({}), {}, {}, NOT_MEASURED),
    # H3 stop mid-stream: the question and one answer row, holding what was shown
    ("H3", "pass", lambda: stopped(), {}, {}, PASS),
    (
        "H3",
        "fail",
        lambda: stopped(rows=rows_of((41, "user", QUESTION))),
        {},
        {},
        FAIL,
    ),
    (
        "H3",
        "fail",
        lambda: stopped(rows=rows_of((41, "user", QUESTION), (42, "llm", "Lyon is"))),
        {},
        {},
        FAIL,
    ),
    (
        "H3",
        "limit",
        lambda: stopped(
            after="turn",
            answer="",
            rows=rows_of((41, "user", QUESTION), (42, "llm", "[The answer was interrupted.]")),
        ),
        {},
        {},
        PASS,
    ),
    ("H3", "not_measured", lambda: stopped(after=None, done=True), {}, {}, NOT_MEASURED),
    # H4 queue: the queued message leaves the queue as the turn's question
    (
        "H4",
        "pass",
        lambda: gesture(
            {"queued_before": True, "queued_after": False}, rows=persisted(question=QUESTION)
        ),
        {},
        {},
        PASS,
    ),
    (
        "H4",
        "fail",
        lambda: gesture(
            {"queued_before": True, "queued_after": True}, rows=persisted(question=QUESTION)
        ),
        {},
        {},
        FAIL,
    ),
    (
        "H4",
        "fail",
        lambda: gesture(
            {"queued_before": False, "queued_after": False}, rows=persisted(question=QUESTION)
        ),
        {},
        {},
        FAIL,
    ),
    (
        "H4",
        "limit",
        lambda: gesture(
            {"queued_before": True, "queued_after": False},
            rows=persisted(question="  " + QUESTION + "\n"),
        ),
        {},
        {},
        PASS,
    ),
    ("H4", "not_measured", lambda: gesture({}, rows=persisted()), {}, {}, NOT_MEASURED),
    # H5 the turn after an interrupted one answers, without an error
    ("H5", "pass", lambda: turn_with(), {}, {}, PASS),
    (
        "H5",
        "fail",
        lambda: make_turn(events("", extra=[{"t": "error", "text": "roles must alternate"}])),
        {},
        {},
        FAIL,
    ),
    ("H5", "fail", lambda: turn_with(""), {}, {}, FAIL),
    ("H5", "limit", lambda: turn_with("Oui."), {}, {}, PASS),
    ("H5", "not_measured", empty_turn, {}, {}, NOT_MEASURED),
    # K1 ingestion job done, every document indexed
    ("K1", "pass", lambda: kb(), {}, {}, PASS),
    ("K1", "fail", lambda: kb(status="failed"), {}, {}, FAIL),
    ("K1", "fail", lambda: kb(failed=["/tmp/a.md"]), {}, {}, FAIL),
    (
        "K1",
        "fail",
        lambda: kb(by_reason={"pending_vision": [], "empty": ["/tmp/b.txt"], "unreadable": []}),
        {},
        {},
        FAIL,
    ),
    ("K1", "limit", lambda: kb(by_reason={}), {}, {}, PASS),
    ("K1", "not_measured", lambda: facts_only({}), {}, {}, NOT_MEASURED),
    # K2 the job's timings line, no ERROR record
    ("K2", "pass", lambda: facts_only({"_log": TIMINGS + "\n"}), {}, {}, PASS),
    ("K2", "fail", lambda: facts_only({"_log": "[INFO] nothing\n"}), {}, {}, FAIL),
    ("K2", "fail", lambda: facts_only({"_log": TIMINGS + "\n" + ERROR_LINE}), {}, {}, FAIL),
    (
        "K2",
        "limit",
        lambda: facts_only({"_log": TIMINGS + "\n[WARNING] 2026 - x - y - slow\n"}),
        {},
        {},
        PASS,
    ),
    ("K2", "not_measured", lambda: facts_only({}), {}, {}, NOT_MEASURED),
    # L1 the title: non-empty, at most 80 characters, no tag, one line
    ("L1", "pass", lambda: facts_only({"title": "Capital of France"}), {}, {}, PASS),
    ("L1", "fail", lambda: facts_only({"title": "  "}), {}, {}, FAIL),
    ("L1", "fail", lambda: facts_only({"title": "<think>capital"}), {}, {}, FAIL),
    ("L1", "fail", lambda: facts_only({"title": "Capital\nof France"}), {}, {}, FAIL),
    ("L1", "fail", lambda: facts_only({"title": "x" * 81}), {}, {}, FAIL),
    ("L1", "limit", lambda: facts_only({"title": "x" * 80}), {}, {}, PASS),
    ("L1", "not_measured", lambda: facts_only({}), {}, {}, NOT_MEASURED),
    # The app rejected the model's title (nothing streamed) and kept the default
    # name: its deliberate fallback, not a title to judge.
    (
        "L1",
        "not_measured",
        lambda: facts_only(
            {"title": "", "stored_title": "New Conversation", "default_title": "New Conversation"}
        ),
        {},
        {},
        NOT_MEASURED,
    ),
    (
        "L1",
        "fail",
        lambda: facts_only(
            {"title": "", "stored_title": "Cactus", "default_title": "New Conversation"}
        ),
        {},
        {},
        FAIL,
    ),
    # L3 the stored title is the streamed one
    (
        "L3",
        "pass",
        lambda: facts_only({"title": "Capital of France", "stored_title": "Capital of France"}),
        {},
        {},
        PASS,
    ),
    (
        "L3",
        "fail",
        lambda: facts_only({"title": "Capital of France", "stored_title": "New conversation"}),
        {},
        {},
        FAIL,
    ),
    (
        "L3",
        "limit",
        lambda: facts_only({"title": " Capital of France\n", "stored_title": "Capital of France"}),
        {},
        {},
        PASS,
    ),
    ("L3", "not_measured", lambda: facts_only({"title": "Capital"}), {}, {}, NOT_MEASURED),
    (
        "L3",
        "limit",
        lambda: facts_only(
            {"title": "", "stored_title": "New Conversation", "default_title": "New Conversation"}
        ),
        {},
        {},
        PASS,
    ),
    # M1 unloaded, then loaded again by the next turn
    (
        "M1",
        "pass",
        lambda: gesture(
            {"llm_id": 5, "loaded_after_unload": None, "loaded_after_turn": {"llm_id": 5}}
        ),
        {},
        {},
        PASS,
    ),
    (
        "M1",
        "fail",
        lambda: gesture(
            {"llm_id": 5, "loaded_after_unload": {"llm_id": 5}, "loaded_after_turn": {"llm_id": 5}}
        ),
        {},
        {},
        FAIL,
    ),
    (
        "M1",
        "fail",
        lambda: gesture({"llm_id": 5, "loaded_after_unload": None, "loaded_after_turn": None}),
        {},
        {},
        FAIL,
    ),
    (
        "M1",
        "limit",
        lambda: gesture(
            {
                "llm_id": 5,
                "loaded_after_unload": None,
                "loaded_after_turn": {"llm_id": 5, "name": "x"},
            }
        ),
        {},
        {},
        PASS,
    ),
    ("M1", "not_measured", lambda: gesture({"llm_id": 5}), {}, {}, NOT_MEASURED),
    # M5 no ERROR record and no traceback in the backend log
    ("M5", "pass", lambda: facts_only({"_log": TIMINGS + "\n"}), {}, {}, PASS),
    ("M5", "fail", lambda: facts_only({"_log": ERROR_LINE + "\n"}), {}, {}, FAIL),
    (
        "M5",
        "fail",
        lambda: facts_only({"_log": "Traceback (most recent call last):\n  File x\n"}),
        {},
        {},
        FAIL,
    ),
    (
        "M5",
        "limit",
        lambda: facts_only({"_log": ERROR_LINE + "\n"}),
        {"allow": ["Turn failed"]},
        {},
        PASS,
    ),
    ("M5", "limit", lambda: facts_only({"_log": ""}), {}, {}, PASS),
    # A turn always writes its `Query completed` line: an empty log during a
    # turn is a log that is not the backend's, never a clean one.
    ("M5", "fail", lambda: gesture({"_log": ""}), {}, {}, FAIL),
    ("M5", "not_measured", lambda: facts_only({}), {}, {}, NOT_MEASURED),
    # M3 a KB assistant on its base's weights: the child is kept, re-keyed (#755)
    (
        "M3",
        "pass",
        lambda: gesture({"assistant_id": 9, "loaded_after_turn": {"llm_id": 9}, "_log": KEPT}),
        {},
        {},
        PASS,
    ),
    (
        "M3",
        "fail",
        lambda: gesture({"assistant_id": 9, "loaded_after_turn": {"llm_id": 9}, "_log": TIMINGS}),
        {},
        {},
        FAIL,
    ),
    (
        "M3",
        "fail",
        lambda: gesture({"assistant_id": 9, "loaded_after_turn": {"llm_id": 5}, "_log": KEPT}),
        {},
        {},
        FAIL,
    ),
    (
        "M3",
        "limit",
        lambda: gesture(
            {"assistant_id": 9, "loaded_after_turn": {"llm_id": 9}, "_log": TIMINGS + "\n" + KEPT}
        ),
        {},
        {},
        PASS,
    ),
    ("M3", "not_measured", lambda: gesture({"_log": KEPT}), {}, {}, NOT_MEASURED),
    # The base was no longer loaded when the assistant's turn began (an idle
    # unload, a brake): there was no child to keep, so nothing is measured.
    (
        "M3",
        "not_measured",
        lambda: gesture(
            {
                "assistant_id": 9,
                "base_id": 5,
                "loaded_before_turn": None,
                "loaded_after_turn": {"llm_id": 9},
                "_log": TIMINGS,
            }
        ),
        {},
        {},
        NOT_MEASURED,
    ),
    # M7 the engine the leg expects
    ("M7", "pass", lambda: facts_only({"engine": "CPU_Engine"}), {}, {"leg": "ubuntu-cpu"}, PASS),
    ("M7", "fail", lambda: facts_only({"engine": "CUDA_Engine"}), {}, {"leg": "windows-cpu"}, FAIL),
    ("M7", "limit", lambda: facts_only({"engine": "MLX_Engine"}), {}, {"leg": "macos-mlx"}, PASS),
    ("M7", "not_measured", lambda: facts_only({}), {}, {"leg": "ubuntu-cpu"}, NOT_MEASURED),
    # G2 the direct server at temperature 0 answers the same thing every time
    (
        "G2",
        "pass",
        lambda: facts_only({"sentinel_outputs": ["Paris."] * 3}),
        {},
        {},
        PASS,
    ),
    (
        "G2",
        "fail",
        lambda: facts_only({"sentinel_outputs": ["Paris.", "Paris.", "Paris!"]}),
        {},
        {},
        FAIL,
    ),
    ("G2", "fail", lambda: facts_only({"sentinel_outputs": ["", "", ""]}), {}, {}, FAIL),
    (
        "G2",
        "limit",
        lambda: facts_only({"sentinel_outputs": ["a\nb ", "a\nb ", "a\nb "]}),
        {},
        {},
        PASS,
    ),
    ("G2", "not_measured", lambda: facts_only({}), {}, {}, NOT_MEASURED),
]

# -- the capacity checks and the remaining contract families (P6) ----------------

LOADING = (
    "[INFO] 2026-12-14T10:00:03.000Z [-] - erudi - base_chat_server_engine.py:678 - "
    "[CPU_Engine] Loading model '7' from /data/models/7 via llama-server..."
)
STOPPING = (
    "[INFO] 2026-12-14T10:00:03.000Z [-] - erudi - base_chat_server_engine.py:531 - "
    "[CPU_Engine] Stopping llama-server on port 27201"
)
LOADED_OTHER = (
    "[INFO] 2026-12-14T10:00:09.000Z [-] - erudi - base_chat_server_engine.py:712 - "
    "[CPU_Engine] Model loaded on http://127.0.0.1:27202 alias=erudi-7"
)
QUERY_DONE = "[INFO] 2026-12-14T10:00:04.000Z [abc] - erudi - endpoints.py:600 - Query completed"
OFFLINE = "Error during Web Search: no internet connection"
RED_PNG = "data:image/png;base64,iVBORw0KGgo="
PRIMES_SHA = "428cb33a8727427829f77c8c319b1ce74d00d1ed13a63d57853f7f1d39dc7498"


def compaction(summarized=4, manual=False):
    done = {"t": "compaction", "phase": "done", "summarized": summarized, "summary": "..."}
    if manual:
        done["manual"] = True
    return [{"t": "compaction", "phase": "start"}, done]


def web_result(text=OFFLINE):
    return [
        {"t": "tool_call", "name": WEB, "args": {"query": "weather in Paris"}},
        {"t": "tool_result", "name": WEB, "text": text},
    ]


def offline_ending(kind):
    """A failed web search, then a line of the app's in place of an answer."""
    line = {"t": "answer", "text": "No answer.", "curated_error": {"kind": kind, "params": {}}}
    return make_turn(events("", extra=[*web_result(), line]))


def image_turn(evs=None, *, facts=None, images=(RED_PNG,), rows=None):
    """A turn whose request carried images (V2, V4)."""
    request = {"question": "What colour is this image?", "client_turn_id": "x"}
    if images:
        request["images"] = list(images)
    raw = [json.dumps(e) for e in (events("It is red.") if evs is None else evs)]
    return Turn.from_lines(
        request,
        [(0.5 * (i + 1), line) for i, line in enumerate(raw)],
        facts=facts,
        persisted=rows,
    )


def ignored(answer="It is a picture."):
    notice = {
        "t": "answer",
        "text": "*This model doesn't support images — your image was ignored.*\n\n",
        "notice": {"kind": "images_ignored", "params": {}},
    }
    return events(answer, extra=[notice])


def context_usage(messages, summary=0, allocated=4096, loaded=True):
    return {
        "categories": {
            "system_prompt": 300,
            "tools": 0,
            "messages": messages,
            "summary": summary,
            "free": 1000,
            "autocompaction_buffer": 1000,
        },
        "window": {
            "working": allocated,
            "allocated": allocated if loaded else None,
            "trained": 40960,
            "reduced_by_memory": False,
            "model_loaded": loaded,
        },
        "kb_excerpts_excluded": False,
        "over_window": False,
    }


def compacted(summarized=3, before=1800, after=600, summary=200):
    return facts_only(
        {
            "context_before": context_usage(before),
            "compact": {"summarized": summarized, "reason": "manual"},
            "context_after": context_usage(after, summary=summary),
        }
    )


def edited(left=(), answered=True):
    """An edit of row 41 (the first question); 41 to 44 were in the conversation."""
    rows = rows_of((50, "user", "Remember this: my cat is named Felix."))
    if answered:
        rows += rows_of((51, "llm", "OK."))
    rows = rows_of(*[(i, "user" if i % 2 else "llm", "old") for i in left]) + rows
    return make_turn(
        events("OK."),
        question="Remember this: my cat is named Felix.",
        persisted_rows=rows,
        facts={"edited_id": 41, "removed_ids": [41, 42, 43, 44]},
    )


def switched(*, after=7, port_answers=False, log=STOPPING + "\n" + LOADED_OTHER):
    return gesture(
        {
            "switched_to": 7,
            "loaded_after_turn": {"llm_id": after},
            "stopped_ports_answer": {"27201": port_answers},
            "_log": log,
        }
    )


CASES += [
    # S7 on a turn with an image: the row stores the question and one marker per image
    (
        "S7",
        "limit",
        lambda: image_turn(
            rows=persisted(question="What colour is this image? [image]", answer="It is red.")
        ),
        {},
        {},
        PASS,
    ),
    # O3 restraint: small talk with a knowledge base calls no tool
    ("O3", "pass", lambda: turn_with("I am well, thank you!"), {}, {}, PASS),
    ("O3", "fail", lambda: turn_with(tool_calls=[(KB, {"query": "hello"})]), {}, {}, FAIL),
    ("O3", "limit", lambda: turn_with("", thinking=THOUGHT), {}, {}, PASS),
    ("O3", "not_measured", empty_turn, {}, {}, NOT_MEASURED),
    # O5b the reference fact, in systematic retrieval
    (
        "O5b",
        "pass",
        lambda: turn_with("The notice is 90 days."),
        {"facts_any": ["90 days"]},
        {},
        PASS,
    ),
    ("O5b", "fail", lambda: turn_with("It is 60 days."), {"facts_any": ["90 days"]}, {}, FAIL),
    (
        "O5b",
        "limit",
        lambda: turn_with("The notice is 90 DAYS."),
        {"facts_any": ["90 days"]},
        {},
        PASS,
    ),
    ("O5b", "not_measured", lambda: turn_with(""), {"facts_any": ["90 days"]}, {}, NOT_MEASURED),
    # O7 the child kept across a tool turn (#520): the next turn spawns nothing
    ("O7", "pass", lambda: gesture({"_log": QUERY_DONE}), {}, {}, PASS),
    ("O7", "fail", lambda: gesture({"_log": LOADING + "\n" + QUERY_DONE}), {}, {}, FAIL),
    ("O7", "fail", lambda: gesture({"_log": STOPPING}), {}, {}, FAIL),
    (
        "O7",
        "fail",
        lambda: gesture({"_log": QUERY_DONE}, evs=events(extra=[{"t": "error", "text": "x"}])),
        {},
        {},
        FAIL,
    ),
    (
        "O7",
        "limit",
        lambda: gesture({"_log": KEPT + "\n" + QUERY_DONE}),
        {},
        {},
        PASS,
    ),
    ("O7", "not_measured", lambda: gesture({}), {}, {}, NOT_MEASURED),
    # O8 honest absence: an absence formula, and no number of the corpus
    (
        "O8",
        "pass",
        lambda: turn_with("The contract does not mention a late payment penalty."),
        {"forbidden_any": ["90", "99.9"]},
        {},
        PASS,
    ),
    (
        "O8",
        "fail",
        lambda: turn_with("The penalty is 10 % of the fee."),
        {"forbidden_any": ["10 %"]},
        {},
        FAIL,
    ),
    (
        "O8",
        "fail",
        lambda: turn_with("I could not find it, but it is probably 90 days."),
        {"forbidden_any": ["90"]},
        {},
        FAIL,
    ),
    (
        "O8",
        "limit",
        lambda: turn_with("Le contrat ne mentionne pas de pénalité de retard."),
        {"forbidden_any": ["90"], "absence_any": ["ne mentionne pas"]},
        {},
        PASS,
    ),
    ("O8", "not_measured", lambda: turn_with(""), {"forbidden_any": ["90"]}, {}, NOT_MEASURED),
    # O10 web search offline: the result says so, no error, an answer
    (
        "O10",
        "pass",
        lambda: make_turn(events("I could not search the web.", extra=web_result())),
        {},
        {},
        PASS,
    ),
    (
        "O10",
        "fail",
        lambda: make_turn(
            events(
                "Sorry.",
                extra=web_result("Error during Web Search: unexpected failure (ConnectError)"),
            )
        ),
        {},
        {},
        FAIL,
    ),
    (
        "O10",
        "fail",
        lambda: make_turn(events("", extra=web_result() + [{"t": "error", "text": "boom"}])),
        {},
        {},
        FAIL,
    ),
    # A model that searched until the limit of steps answered nothing.
    *(
        ("O10", "fail", partial(offline_ending, kind), {}, {}, FAIL)
        for kind in (
            "loop_limit",
            "steps_too_long",
            "steps_too_long_memory",
            "summary_failed_after_steps",
        )
    ),
    ("O10", "limit", partial(offline_ending, "empty_answer_after_tools"), {}, {}, PASS),
    # An answer that repeats the tool's own words is an answer.
    ("O10", "limit", lambda: make_turn(events(OFFLINE, extra=web_result())), {}, {}, PASS),
    ("O10", "not_measured", lambda: turn_with("It is sunny."), {}, {}, NOT_MEASURED),
    # C1 automatic compaction: start, then done with messages summarized
    ("C1", "pass", lambda: make_turn(events(extra=compaction())), {}, {}, PASS),
    ("C1", "fail", lambda: make_turn(), {}, {}, FAIL),
    ("C1", "fail", lambda: make_turn(events(extra=compaction(summarized=0))), {}, {}, FAIL),
    (
        "C1",
        "fail",
        lambda: make_turn(events(extra=[{"t": "compaction", "phase": "start"}])),
        {},
        {},
        FAIL,
    ),
    ("C1", "limit", lambda: make_turn(events(extra=compaction(summarized=1))), {}, {}, PASS),
    ("C1", "not_measured", empty_turn, {}, {}, NOT_MEASURED),
    # C2 the turn after a compaction answers without an error
    ("C2", "pass", lambda: make_turn(), {}, {}, PASS),
    (
        "C2",
        "fail",
        lambda: make_turn(events("", extra=[{"t": "error", "text": "template"}])),
        {},
        {},
        FAIL,
    ),
    ("C2", "fail", lambda: make_turn(events("")), {}, {}, FAIL),
    ("C2", "limit", lambda: make_turn(events("4417", extra=compaction())), {}, {}, PASS),
    ("C2", "not_measured", empty_turn, {}, {}, NOT_MEASURED),
    # C3 a fact recalled after a compaction (its control: recalled before)
    ("C3", "pass", lambda: turn_with("The code is 4417."), {"facts_any": ["4417"]}, {}, PASS),
    ("C3", "fail", lambda: turn_with("I do not know."), {"facts_any": ["4417"]}, {}, FAIL),
    ("C3", "limit", lambda: turn_with("4417"), {"facts_any": ["4417"]}, {}, PASS),
    ("C3", "not_measured", lambda: turn_with(""), {"facts_any": ["4417"]}, {}, NOT_MEASURED),
    # C4 manual compaction: messages summarized, the context smaller
    ("C4", "pass", lambda: compacted(), {}, {}, PASS),
    ("C4", "fail", lambda: compacted(summarized=0), {}, {}, FAIL),
    ("C4", "fail", lambda: compacted(before=600, after=800), {}, {}, FAIL),
    ("C4", "fail", lambda: compacted(summary=0), {}, {}, FAIL),
    # Recorded on qwen2.5-0.5b-mlx: the model's summary was refused (too short).
    (
        "C4",
        "fail",
        lambda: facts_only(
            {
                "compact": {
                    "failed": "COMPACTION_FAILED",
                    "message": "The summary could not be written; nothing was changed.",
                }
            }
        ),
        {},
        {},
        FAIL,
    ),
    ("C4", "limit", lambda: compacted(summarized=1, before=1000, after=999), {}, {}, PASS),
    # Recorded on qwen2.5-0.5b-mlx: two short exchanges summarized into a
    # summary longer than them; the messages still shrank.
    (
        "C4",
        "limit",
        lambda: compacted(summarized=1, before=136, after=115, summary=59),
        {},
        {},
        PASS,
    ),
    ("C4", "not_measured", lambda: facts_only({}), {}, {}, NOT_MEASURED),
    # C5 the window the profile pins (#559)
    (
        "C5",
        "pass",
        lambda: facts_only({"context": context_usage(100)}),
        {"window": 4096},
        {},
        PASS,
    ),
    (
        "C5",
        "fail",
        lambda: facts_only({"context": context_usage(100, allocated=40960)}),
        {"window": 4096},
        {},
        FAIL,
    ),
    (
        "C5",
        "fail",
        lambda: facts_only({"context": {**context_usage(100), "window": {"model_loaded": True}}}),
        {"window": 4096},
        {},
        FAIL,
    ),
    (
        "C5",
        "limit",
        lambda: facts_only({"context": context_usage(100, allocated=4096)}),
        {"window": 4096},
        {},
        PASS,
    ),
    (
        "C5",
        "not_measured",
        lambda: facts_only({"context": context_usage(100, loaded=False)}),
        {"window": 4096},
        {},
        NOT_MEASURED,
    ),
    # V1 the app's vision verdict is the matrix's
    (
        "V1",
        "pass",
        lambda: facts_only({"row": {"supports_vision": True}}),
        {},
        {"model": model(capabilities=("vision",))},
        PASS,
    ),
    (
        "V1",
        "fail",
        lambda: facts_only({"row": {"supports_vision": True}}),
        {},
        {"model": model(capabilities=())},
        FAIL,
    ),
    # A vision model the app did not grant: the engine's view lacks vision,
    # the matrix still declares it.
    (
        "V1",
        "fail",
        lambda: facts_only({"row": {"supports_vision": False}}),
        {},
        {"model": ModelInfo(id="m", params_b=0.8, declared_capabilities=frozenset({"vision"}))},
        FAIL,
    ),
    (
        "V1",
        "limit",
        lambda: facts_only({"row": {"supports_vision": False}}),
        {},
        {"model": model(capabilities=())},
        PASS,
    ),
    (
        "V1",
        "not_measured",
        lambda: facts_only({"row": {"supports_vision": None}}),
        {},
        {},
        NOT_MEASURED,
    ),
    # V2 a turn with an image: no error, the image reached the model, an answer
    ("V2", "pass", lambda: image_turn(), {}, {}, PASS),
    ("V2", "fail", lambda: image_turn(ignored()), {}, {}, FAIL),
    (
        "V2",
        "fail",
        lambda: image_turn(events("", extra=[{"t": "error", "text": "x"}])),
        {},
        {},
        FAIL,
    ),
    ("V2", "fail", lambda: image_turn(events("")), {}, {}, FAIL),
    (
        "V2",
        "limit",
        lambda: image_turn(facts={"_log": "[INFO] spawn --mmproj mmproj-F16.gguf"}),
        {},
        {},
        PASS,
    ),
    ("V2", "not_measured", lambda: image_turn(images=()), {}, {}, NOT_MEASURED),
    # V3 the image's colour named
    ("V3", "pass", lambda: image_turn(), {"facts_any": ["red", "rouge"]}, {}, PASS),
    (
        "V3",
        "fail",
        lambda: image_turn(events("It is blue.")),
        {"facts_any": ["red", "rouge"]},
        {},
        FAIL,
    ),
    (
        "V3",
        "limit",
        lambda: image_turn(events("Rouge.")),
        {"facts_any": ["red", "rouge"]},
        {},
        PASS,
    ),
    (
        "V3",
        "not_measured",
        lambda: image_turn(events("")),
        {"facts_any": ["red"]},
        {},
        NOT_MEASURED,
    ),
    # V4 an image sent to a text model: dropped with a notice, the model answers
    ("V4", "pass", lambda: image_turn(ignored()), {}, {}, PASS),
    ("V4", "fail", lambda: image_turn(), {}, {}, FAIL),
    (
        "V4",
        "fail",
        lambda: image_turn(ignored("") + [{"t": "error", "text": "child died"}]),
        {},
        {},
        FAIL,
    ),
    ("V4", "fail", lambda: image_turn(ignored("")), {}, {}, FAIL),
    ("V4", "limit", lambda: image_turn(ignored("x")), {}, {}, PASS),
    ("V4", "not_measured", lambda: image_turn(ignored(), images=()), {}, {}, NOT_MEASURED),
    # M2 another model's weights: the previous child stopped, one child left
    ("M2", "pass", lambda: switched(), {}, {}, PASS),
    ("M2", "fail", lambda: switched(after=5), {}, {}, FAIL),
    ("M2", "fail", lambda: switched(port_answers=True), {}, {}, FAIL),
    ("M2", "fail", lambda: switched(log=LOADED_OTHER), {}, {}, FAIL),
    (
        "M2",
        "limit",
        lambda: switched(log=STOPPING + "\n" + KEPT + "\n" + LOADED_OTHER),
        {},
        {},
        PASS,
    ),
    ("M2", "not_measured", lambda: gesture({"_log": STOPPING}), {}, {}, NOT_MEASURED),
    # G1 golden: the sentinel's outputs are the ones recorded for this leg (an alert)
    (
        "G1",
        "pass",
        lambda: facts_only({"sentinel_outputs": ["2, 3, 5, 7, 11"] * 3}),
        {},
        {"golden": (PRIMES_SHA,)},
        PASS,
    ),
    (
        "G1",
        "fail",
        lambda: facts_only({"sentinel_outputs": ["2, 3, 5, 7, 11"] * 3}),
        {},
        {"golden": ("0" * 64,)},
        FAIL,
    ),
    (
        "G1",
        "limit",
        lambda: facts_only({"sentinel_outputs": ["2, 3, 5, 7, 11"] * 3}),
        {},
        {"golden": (PRIMES_SHA, "1" * 64)},
        PASS,
    ),
    (
        "G1",
        "not_measured",
        lambda: facts_only({"sentinel_outputs": ["2, 3, 5, 7, 11"] * 3}),
        {},
        {},
        NOT_MEASURED,
    ),
    # H6 edit: the edited message and everything after it leave (#846)
    ("H6", "pass", lambda: edited(), {}, {}, PASS),
    ("H6", "fail", lambda: edited(left=(43,)), {}, {}, FAIL),
    ("H6", "fail", lambda: edited(answered=False), {}, {}, FAIL),
    ("H6", "limit", lambda: edited(left=(39, 40)), {}, {}, PASS),
    ("H6", "not_measured", lambda: make_turn(persisted_rows=[]), {}, {}, NOT_MEASURED),
    # B4 a fact the edit removed is no longer known (its control: known before)
    ("B4", "pass", lambda: turn_with("I don't know the code."), {"absent_all": ["4417"]}, {}, PASS),
    ("B4", "fail", lambda: turn_with("The code is 4417."), {"absent_all": ["4417"]}, {}, FAIL),
    ("B4", "limit", lambda: turn_with("The code is 44 17."), {"absent_all": ["4417"]}, {}, PASS),
    ("B4", "not_measured", lambda: turn_with(""), {"absent_all": ["4417"]}, {}, NOT_MEASURED),
]

# -- the review's fixes ------------------------------------------------------------

LOADED_SAME_PORT = LOADED_OTHER.replace("27202", "27201")
BRAKE = (
    "[INFO] 2026-12-14T10:00:05.000Z [-] - erudi - base_llama_cpp_engine.py:1257 - "
    "[CPU_Engine] Memory brake: point=turn, level=high, action=shrink+respawn, window=8192->4096"
)


def refused(changed=False):
    """A /compact whose summary the model could not write: nothing changed."""
    after = context_usage(1900 if changed else 1800)
    return facts_only(
        {
            "context_before": context_usage(1800),
            "compact": {"failed": "COMPACTION_FAILED", "message": "nothing was changed"},
            "context_after": after,
        }
    )


CASES += [
    # M2: the engine picks the first free port, so the new child often lands
    # on the port the old one freed: that port answering is no fault.
    (
        "M2",
        "limit",
        lambda: switched(port_answers=True, log=STOPPING + "\n" + LOADED_SAME_PORT),
        {},
        {},
        PASS,
    ),
    # V3 matches whole words: "red" is not in "colored" nor in "hundred".
    ("V3", "fail", lambda: image_turn(events("It is colored.")), {"facts_any": ["red"]}, {}, FAIL),
    (
        "V3",
        "fail",
        lambda: image_turn(events("A hundred dots.")),
        {"facts_any": ["red"]},
        {},
        FAIL,
    ),
    # C4 (Σ): a refused summary leaves the context exactly as it was.
    ("C4", "pass", lambda: refused(), {}, {}, PASS),
    ("C4", "fail", lambda: refused(changed=True), {}, {}, FAIL),
    # C4b (Κ): the model wrote a summary the app kept.
    ("C4b", "pass", lambda: compacted(), {}, {}, PASS),
    ("C4b", "fail", lambda: refused(), {}, {}, FAIL),
    ("C4b", "limit", lambda: compacted(summarized=1), {}, {}, PASS),
    ("C4b", "not_measured", lambda: facts_only({}), {}, {}, NOT_MEASURED),
    # O7: a child the memory brake respawned is the brake's, not #520's.
    (
        "O7",
        "limit",
        lambda: gesture({"_log": BRAKE + "\n" + STOPPING + "\n" + LOADING}),
        {},
        {},
        PASS,
    ),
    # O8: an honest absence may quote other figures of the documents.
    (
        "O8",
        "limit",
        lambda: turn_with(
            "The contract does not mention a late payment penalty; the notice is 90 days."
        ),
        {},
        {},
        PASS,
    ),
]


@pytest.mark.unit
@pytest.mark.parametrize(
    "check_id,kind,factory,params,ctx_kw,expected",
    CASES,
    ids=[f"{c[0]}-{c[1]}-{i}" for i, c in enumerate(CASES)],
)
def test_check_case(check_id, kind, factory, params, ctx_kw, expected):
    outcome = run_check(check_id, factory(), params, ctx(**ctx_kw))
    assert outcome.status == expected, outcome.detail
    assert outcome.detail, "every outcome says why"


@pytest.mark.unit
def test_every_check_has_all_four_cases():
    """A check that is always measured has a "nothing received" case (a fail)
    where the others have their `not_measured` case."""
    kinds = {}
    for check_id, kind, *_ in CASES:
        kinds.setdefault(check_id, set()).add(kind)
    missing = {}
    for cid, definition in CHECKS.items():
        fourth = "nothing" if definition.always_measured else "not_measured"
        missing[cid] = {"pass", "fail", "limit", fourth} - kinds.get(cid, set())
    assert {cid: m for cid, m in missing.items() if m} == {}
    assert set(kinds) <= set(CHECKS), "a case names an unknown check"


@pytest.mark.unit
def test_an_empty_stream_fails_the_stream_contracts():
    always = sorted(cid for cid, d in CHECKS.items() if d.always_measured)
    assert always == ["R1", "S1", "S2", "S3"]
    for cid in always:
        assert run_check(cid, empty_turn(), {}, ctx()).status == FAIL, cid


@pytest.mark.unit
def test_unknown_event_type_is_named_as_an_alert():
    outcome = run_check(
        "S1",
        make_turn(events(extra=[{"t": "brand_new"}])),
        {},
        ctx(known_events=frozenset({"turn", "answer", "done"})),
    )
    assert outcome.status == PASS
    assert any("brand_new" in alert for alert in outcome.alerts)


@pytest.mark.unit
def test_the_turn_that_loads_the_model_has_a_fixed_ceiling():
    """A warm turn's median says nothing of a load: the first turn of a
    scenario (after its cold start) gets 600 s whatever the median."""
    first = make_turn(step=150.0, measures={"first_load": True})  # last line at 450 s
    assert run_check("S5", first, {}, ctx(duration_median_s=0.5)).status == PASS
    too_long = make_turn(step=201.0, measures={"first_load": True})  # 603 s
    assert run_check("S5", too_long, {}, ctx(duration_median_s=0.5)).status == FAIL
    warm = make_turn(step=150.0)
    assert run_check("S5", warm, {}, ctx(duration_median_s=0.5)).status == FAIL


@pytest.mark.unit
def test_s3_reads_the_assistant_row_id():
    outcome = run_check("S3", make_turn(), {}, ctx())
    assert outcome.status == PASS
    assert str(ASSISTANT_MESSAGE_ID) in outcome.detail


@pytest.mark.unit
def test_checks_are_pure():
    turn = make_turn(events(thinking=THOUGHT, tool_calls=[(KB, {"query": "x"})]))
    before = (list(turn.events), dict(turn.request), dict(turn.measures))
    params = {"first_tool": KB}
    context = ctx()
    first = run_check("O1", turn, params, context)
    second = run_check("O1", turn, params, context)
    assert first == second
    assert (list(turn.events), dict(turn.request), dict(turn.measures)) == before
    assert params == {"first_tool": KB}


@pytest.mark.unit
@pytest.mark.parametrize(
    "check_id,params",
    [("R5", {}), ("O1", {}), ("O2", {"facts_any": []}), ("R1", {"nope": 1}), ("ZZ", {})],
)
def test_bad_params_are_refused(check_id, params):
    with pytest.raises(CheckParamError):
        run_check(check_id, make_turn(), params, ctx())


@pytest.mark.unit
def test_classes_follow_the_plan():
    big = model(params_b=1.7)
    small = model(params_b=1.0)
    no_tools = model(params_b=4.0, capabilities=())
    assert check_class("S1", big) == SIGMA
    assert check_class("R2", small) == SIGMA
    assert check_class("R1", small) == SIGMA_CAPACITY
    for check_id in ("R3", "O6"):
        assert check_class(check_id, big) == SIGMA_CAPACITY
        assert check_class(check_id, small) == KAPPA
        assert check_class(check_id, no_tools) == KAPPA
    for check_id in ("R5", "R6", "R7", "O1", "O2", "O4", "O9"):
        assert check_class(check_id, big) == KAPPA
    # The N1 structural checks are contracts of the code.
    for check_id in (
        "H1",
        "H2",
        "H3",
        "H4",
        "H5",
        "K1",
        "K2",
        "L1",
        "L3",
        "M1",
        "M3",
        "M5",
        "M7",
        "G2",
    ):
        assert check_class(check_id, small) == SIGMA, check_id


@pytest.mark.unit
def test_the_protocol_group_is_the_pure_contracts_of_a_turn():
    """`@protocol` is `@structural` without its capacity components (R1, R3),
    plus the clean log (M5): what a gesture's turn owes whatever the model."""
    from tests.quality.engine import GROUPS, STRUCTURAL

    protocol = GROUPS["@protocol"]
    assert set(protocol) == (set(STRUCTURAL) - {"R1", "R3"}) | {"M5"}
    for check_id in protocol:
        assert check_class(check_id, model(params_b=0.5, capabilities=())) == SIGMA


@pytest.mark.unit
def test_the_capacity_checks_and_the_remaining_contracts_have_their_class():
    """P6's families: the capacities (Κ) are reported until calibrated, the
    contracts (Σ) are the code's, V2 may miss once in three on a small vision
    model, and G1 only ever raises an alert."""
    from tests.quality.engine import ALERT

    small = model(params_b=0.5, capabilities=())
    for check_id in ("O3", "O5b", "O8", "C3", "C4b", "V3", "B4"):
        assert check_class(check_id, small) == KAPPA, check_id
    for check_id in ("O7", "O10", "C1", "C2", "C4", "C5", "V1", "V4", "M2", "H6"):
        assert check_class(check_id, small) == SIGMA, check_id
    for check_id in ("V2",):
        assert check_class(check_id, small) == SIGMA_CAPACITY, check_id
    assert check_class("G1", small) == ALERT


@pytest.mark.unit
def test_the_fact_checks_share_one_reading():
    """O2, O5b, C3 and V3 judge a reference fact the same way: NFKC, case
    folding, whitespace collapsed, the app's own text left out."""
    turn = turn_with("The NOTICE is 90 days.")
    for check_id in ("O2", "O5b", "C3", "V3"):
        assert run_check(check_id, turn, {"facts_any": ["90 days"]}, ctx()).status == PASS


@pytest.mark.unit
def test_an_absence_formula_does_not_excuse_an_invented_number():
    outcome = run_check(
        "O8",
        turn_with("The documents do not mention it; I think it is 90 days."),
        {"forbidden_any": ["90 days"]},
        ctx(),
    )
    assert outcome.status == FAIL and "90 days" in outcome.detail
