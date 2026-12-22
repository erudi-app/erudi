"""Every structural check: a passing case, a failing case, a limit case, and
`not_measured` when its input is absent.

The table is the specification of each check (docs/dev/quality-gates.md lists
the same thresholds in prose). `test_every_check_has_all_four_cases` keeps it
complete: a check registered without its four cases fails here.
"""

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
