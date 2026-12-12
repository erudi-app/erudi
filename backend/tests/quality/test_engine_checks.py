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
