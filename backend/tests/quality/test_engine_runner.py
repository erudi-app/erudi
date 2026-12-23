"""The engine end to end over a fake session: samples, paraphrases, the
aggregation rules of each check class, positive controls, session failures,
the lock measure and the machine-readable result."""

import json

import pytest

from tests.quality.engine import (
    FAIL,
    NOT_MEASURED,
    PASS,
    RESULT_SCHEMA,
    ModelInfo,
    RunContext,
    Session,
    ScenarioError,
    SessionError,
    load_scenario,
    run_scenarios,
    write_result,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeSession(Session):
    """Answers from a script: question text -> answer text (or an exception)."""

    def __init__(self, script, *, clock, busy_polls=0, default="Paris is the capital of France."):
        self.script = script
        self.clock = clock
        self.default = default
        self.busy_polls = busy_polls
        self.cold_starts = 0
        self.conversations = []
        self.asked = []
        self.rows = {}
        self._busy_left = 0

    def cold_start(self):
        self.cold_starts += 1

    def open_conversation(self, setup):
        self.conversations.append(dict(setup))
        cid = len(self.conversations)
        self.rows[cid] = []
        return cid

    def query(self, conversation, payload):
        self.asked.append((conversation, payload["question"]))
        answer = self.script.get(payload["question"], self.default)
        if isinstance(answer, Exception):
            raise answer
        self._busy_left = self.busy_polls
        user_id = 2 * len(self.asked) - 1
        assistant_id = user_id + 1
        self.rows[conversation] += [
            {
                "id": user_id,
                "sender": "user",
                "content": payload["question"],
                "client_turn_id": payload["client_turn_id"],
                "trace": None,
            },
            {"id": assistant_id, "sender": "llm", "content": answer, "trace": None},
        ]
        events = [
            {"t": "turn", "user_message_id": user_id, "client_turn_id": payload["client_turn_id"]},
            {"t": "answer", "text": answer},
            {"t": "done", "user_message_id": user_id, "assistant_message_id": assistant_id},
        ]
        for event in events:
            self.clock.now += 0.25
            yield json.dumps(event)

    def fetch_messages(self, conversation):
        return list(self.rows[conversation])

    def generation_busy(self):
        if self._busy_left > 0:
            self._busy_left -= 1
            return True
        return False


MODEL = ModelInfo(
    id="qwen3-1.7b", params_b=1.7, capabilities=frozenset({"tools"}), special_tokens=frozenset()
)
PARAPHRASES = ["Capital of France?", "Which city is the capital of France?", "France's capital?"]


def scenario(
    checks, *, sid="n1.format.capital", samples=3, paraphrases=PARAPHRASES, extra_steps=()
):
    return load_scenario(
        {
            "schema": 1,
            "id": sid,
            "samples": samples,
            "steps": [
                {
                    "do": "ask",
                    "label": "ask",
                    "lang": "en",
                    "paraphrases": paraphrases,
                    "checks": checks,
                },
                *extra_steps,
            ],
        }
    )


def run(scenarios, script=None, **session_kw):
    clock = FakeClock()
    session = FakeSession(script or {}, clock=clock, **session_kw)
    ctx = RunContext(leg="ubuntu-cpu", model=MODEL)
    result = run_scenarios(scenarios, session, ctx, clock=clock, sleep=clock.sleep)
    return result, session


def verdict(result, check, sid="n1.format.capital", step="ask"):
    (entry,) = [s for s in result["scenarios"] if s["id"] == sid]
    (found,) = [v for v in entry["verdicts"] if v["check"] == check and v["step"] == step]
    return found


@pytest.mark.unit
def test_each_sample_gets_a_fresh_conversation_and_its_own_paraphrase():
    result, session = run([scenario(["@structural"])])
    assert session.cold_starts == 1
    assert len(session.conversations) == 3
    assert [q for _, q in session.asked] == PARAPHRASES
    samples = result["scenarios"][0]["samples"]
    assert [s["steps"][0]["question"] for s in samples] == PARAPHRASES
    for check in ("S1", "S2", "S3", "S4", "S6", "S7", "R1", "R2", "R3", "R4", "R8"):
        assert verdict(result, check)["status"] == PASS, check


@pytest.mark.unit
def test_the_result_is_machine_readable(tmp_path):
    result, _ = run([scenario(["R1"])])
    assert result["schema"] == RESULT_SCHEMA
    assert result["leg"] == "ubuntu-cpu"
    assert result["model"]["id"] == "qwen3-1.7b"
    assert result["summary"] == {
        PASS: 1,
        FAIL: 0,
        NOT_MEASURED: 0,
        "alert": 0,
        "nothing_ran": False,
    }
    path = tmp_path / "out" / "result.json"
    write_result(result, path)
    assert json.loads(path.read_text(encoding="utf-8")) == result


@pytest.mark.unit
def test_sigma_capacity_tolerates_one_failing_sample_in_three_and_quotes_it():
    result, _ = run([scenario(["R1"])], {PARAPHRASES[1]: " "})
    found = verdict(result, "R1")
    assert found["class"] == "sigma_capacity"
    assert found["status"] == PASS
    assert found["failures"] == 1
    (attention,) = found["attention"]
    assert attention["question"] == PARAPHRASES[1]
    assert attention["answer"] == " "


@pytest.mark.unit
def test_sigma_capacity_fails_on_two_failing_samples():
    result, _ = run([scenario(["R1"])], {PARAPHRASES[0]: " ", PARAPHRASES[2]: ""})
    assert verdict(result, "R1")["status"] == FAIL


@pytest.mark.unit
def test_a_pure_sigma_check_fails_on_one_failing_sample():
    result, _ = run([scenario(["R4"])], {PARAPHRASES[2]: "<think>x</think>Paris."})
    found = verdict(result, "R4")
    assert found["class"] == "sigma"
    assert found["status"] == FAIL
    assert found["failures"] == 1


@pytest.mark.unit
def test_kappa_needs_two_passing_samples_in_three():
    checks = [{"id": "O2", "facts_any": ["Paris"]}]
    result, _ = run([scenario(checks)], {PARAPHRASES[0]: "Lyon."})
    assert verdict(result, "O2")["status"] == PASS
    assert verdict(result, "O2")["class"] == "kappa"
    result, _ = run([scenario(checks)], {PARAPHRASES[0]: "Lyon.", PARAPHRASES[1]: "Nice."})
    assert verdict(result, "O2")["status"] == FAIL


@pytest.mark.unit
def test_the_same_paraphrase_failing_twice_in_a_run_fails():
    first = scenario(["R1"], sid="n1.format.a")
    second = scenario(["R1"], sid="n1.format.b")
    result, _ = run([first, second], {PARAPHRASES[1]: " "})
    for sid in ("n1.format.a", "n1.format.b"):
        found = verdict(result, "R1", sid=sid)
        assert found["status"] == FAIL, found
        assert "twice" in found["detail"]


@pytest.mark.unit
def test_the_paraphrase_rule_follows_the_text_not_the_sample_index():
    first = scenario(["R1"], sid="n1.format.a")
    second = scenario(["R1"], sid="n1.format.b", paraphrases=list(reversed(PARAPHRASES)))
    result, _ = run([first, second], {PARAPHRASES[0]: " "})
    # PARAPHRASES[0] is sample 0 of one scenario and sample 2 of the other
    assert verdict(result, "R1", sid="n1.format.a")["status"] == FAIL
    # different paraphrases failing once each: both scenarios pass
    third = scenario(
        ["R1"], sid="n1.format.c", paraphrases=["Other one?", "Other two?", "Other three?"]
    )
    result, _ = run([first, third], {PARAPHRASES[0]: " ", "Other two?": " "})
    assert verdict(result, "R1", sid="n1.format.a")["status"] == PASS
    assert verdict(result, "R1", sid="n1.format.c")["status"] == PASS


@pytest.mark.unit
def test_not_measured_samples_do_not_count_and_alone_give_not_measured():
    checks = [{"id": "R7"}]
    result, _ = run([scenario(checks)], {p: "Yes." for p in PARAPHRASES})
    assert verdict(result, "R7")["status"] == NOT_MEASURED
    result, _ = run(
        [scenario(checks)],
        {
            PARAPHRASES[0]: "Yes.",
            PARAPHRASES[1]: "Paris is the capital city of France, and it is old.",
        },
    )
    found = verdict(result, "R7")
    assert found["status"] == PASS
    assert found["measured"] == 2


@pytest.mark.unit
def test_a_missed_positive_control_makes_the_check_not_measured():
    follow_up = {
        "do": "ask",
        "label": "recall",
        "question": "And its river?",
        "checks": [{"id": "O2", "facts_any": ["Seine"], "control": "ask:O2"}],
    }
    checks = [{"id": "O2", "facts_any": ["Paris"]}]
    result, _ = run(
        [scenario(checks, extra_steps=[follow_up])],
        {**{p: "Lyon." for p in PARAPHRASES}, "And its river?": "The Rhone."},
    )
    found = verdict(result, "O2", step="recall")
    assert found["status"] == NOT_MEASURED
    outcome = result["scenarios"][0]["samples"][0]["steps"][1]["outcomes"][0]
    assert "control" in outcome["detail"]


@pytest.mark.unit
def test_a_session_failure_fails_the_step_and_skips_the_rest_of_the_sample():
    follow_up = {"do": "ask", "label": "next", "question": "Next?", "checks": ["R1"]}
    script = {PARAPHRASES[0]: SessionError("backend gone")}
    result, session = run([scenario(["R1"], extra_steps=[follow_up])], script)
    first_sample = result["scenarios"][0]["samples"][0]
    assert "backend gone" in first_sample["steps"][0]["session_error"]
    assert first_sample["steps"][0]["outcomes"][0]["status"] == FAIL
    assert first_sample["steps"][1]["outcomes"][0]["status"] == NOT_MEASURED
    # the next samples still ran
    assert "Next?" in [q for _, q in session.asked]
    assert verdict(result, "R1", step="next")["status"] == PASS


@pytest.mark.unit
def test_the_lock_release_is_measured_after_each_turn():
    result, _ = run([scenario(["S6"], samples=1)], busy_polls=3)
    outcome = result["scenarios"][0]["samples"][0]["steps"][0]
    assert outcome["measures"]["lock_released"] is True
    assert 0.0 < outcome["measures"]["lock_release_s"] <= 1.0
    assert outcome["outcomes"][0]["status"] == PASS


@pytest.mark.unit
def test_a_lock_never_released_fails_s6():
    result, _ = run([scenario(["S6"], samples=1)], busy_polls=10_000)
    step = result["scenarios"][0]["samples"][0]["steps"][0]
    assert step["measures"]["lock_released"] is False
    assert step["outcomes"][0]["status"] == FAIL


@pytest.mark.unit
def test_skipped_scenarios_are_reported_with_their_reason():
    needs_vision = load_scenario(
        {
            "schema": 1,
            "id": "n1.vision.red",
            "requires": {"model_capabilities": ["vision"]},
            "steps": [{"do": "ask", "question": "Colour?", "checks": ["R1"]}],
        }
    )
    result, session = run([needs_vision])
    (entry,) = result["scenarios"]
    assert "vision" in entry["skipped"]
    assert session.asked == []
    # every scenario skipped: a run that judged nothing, which the caller counts red
    assert result["summary"] == {PASS: 0, FAIL: 0, NOT_MEASURED: 0, "alert": 0, "nothing_ran": True}


@pytest.mark.unit
def test_a_conversation_that_cannot_open_fails_the_sample_first_step():
    class FlakyOpen(FakeSession):
        def open_conversation(self, setup):
            if not self.conversations:
                self.conversations.append(None)
                raise SessionError("refused")
            return super().open_conversation(setup)

    clock = FakeClock()
    session = FlakyOpen({}, clock=clock)
    follow_up = {"do": "ask", "label": "next", "question": "Next?", "checks": ["R1"]}
    result = run_scenarios(
        [scenario(["R1"], extra_steps=[follow_up])],
        session,
        RunContext(leg="ubuntu-cpu", model=MODEL),
        clock=clock,
        sleep=clock.sleep,
    )
    first, second = result["scenarios"][0]["samples"][:2]
    assert "refused" in first["steps"][0]["session_error"]
    assert first["steps"][0]["outcomes"][0]["status"] == FAIL
    assert first["steps"][1]["outcomes"][0]["status"] == NOT_MEASURED
    assert second["steps"][0]["outcomes"][0]["status"] == PASS


class SilentSession(FakeSession):
    """A backend that accepts every turn and streams nothing back."""

    def query(self, conversation, payload):
        self.asked.append((conversation, payload["question"]))
        return iter(())


@pytest.mark.unit
def test_an_empty_stream_fails_the_run():
    clock = FakeClock()
    session = SilentSession({}, clock=clock)
    result = run_scenarios(
        [scenario(["@structural"])],
        session,
        RunContext(leg="ubuntu-cpu", model=MODEL),
        clock=clock,
        sleep=clock.sleep,
    )
    for check in ("S1", "S2", "S3", "R1"):
        found = verdict(result, check)
        assert found["status"] == FAIL, (check, found)
        assert found["failures"] == 3, check
    # S4 and R2 measure nothing on an empty stream: a sigma verdict without a
    # single measured sample fails as well.
    for check in ("S4", "R2", "R4", "R8"):
        assert verdict(result, check)["status"] == FAIL, check
    assert result["summary"][FAIL] >= 4
    assert result["summary"][PASS] <= 3  # S6, S7 and R3 at most


@pytest.mark.unit
def test_a_kappa_verdict_without_measured_sample_stays_not_measured():
    result, _ = run([scenario([{"id": "R7"}])], {p: "Yes." for p in PARAPHRASES})
    assert verdict(result, "R7")["status"] == NOT_MEASURED


@pytest.mark.unit
def test_duration_medians_are_kept_per_step():
    follow_up = {"do": "ask", "label": "next", "question": "Next?", "checks": ["S5"]}
    clock = FakeClock()
    session = FakeSession({}, clock=clock)
    medians = {("n1.format.capital", "next"): 0.2}  # each turn here takes 0.75 s
    result = run_scenarios(
        [scenario(["S5"], extra_steps=[follow_up])],
        session,
        RunContext(leg="ubuntu-cpu", model=MODEL, duration_medians=medians),
        clock=clock,
        sleep=clock.sleep,
    )
    assert verdict(result, "S5", step="ask")["status"] == PASS
    found = verdict(result, "S5", step="next")
    assert found["status"] == FAIL
    assert "median 0.2" in found["detail"]


EN = "Paris is the capital city of France, and it is a very old city."
FR = "Paris est la capitale de la France, et c'est une ville très ancienne."
SHORT = "Yes."  # too little prose: R7 is not measured


@pytest.mark.unit
@pytest.mark.parametrize(
    "answers,expected",
    [
        ([EN, SHORT, SHORT], NOT_MEASURED),  # one measured pass shows nothing twice
        ([FR, SHORT, SHORT], FAIL),
        ([EN, EN, SHORT], PASS),
        ([EN, FR, SHORT], FAIL),
        ([EN, EN, FR], PASS),
        ([EN, FR, FR], FAIL),
    ],
    ids=["1-pass", "1-fail", "2-pass", "2-one-fail", "3-two-pass", "3-one-pass"],
)
def test_kappa_needs_two_measured_passes(answers, expected):
    result, _ = run([scenario([{"id": "R7"}])], dict(zip(PARAPHRASES, answers)))
    found = verdict(result, "R7")
    assert found["class"] == "kappa"
    assert found["status"] == expected, found


@pytest.mark.unit
def test_a_kappa_check_needs_three_samples():
    with pytest.raises(ScenarioError, match="samples"):
        scenario([{"id": "R7"}], samples=1)
    with pytest.raises(ScenarioError, match="samples"):
        scenario([{"id": "O2", "facts_any": ["Paris"]}], samples=2)


@pytest.mark.unit
def test_a_failed_cold_start_fails_its_scenario_and_the_run_goes_on():
    class ColdStartFails(FakeSession):
        def cold_start(self):
            super().cold_start()
            if self.cold_starts == 1:
                raise SessionError("unload refused")

    clock = FakeClock()
    session = ColdStartFails({}, clock=clock)
    first = scenario(["R1", {"id": "O2", "facts_any": ["Paris"]}], sid="n1.format.a")
    second = scenario(["R1"], sid="n1.format.b")
    result = run_scenarios(
        [first, second],
        session,
        RunContext(leg="ubuntu-cpu", model=MODEL),
        clock=clock,
        sleep=clock.sleep,
    )
    failed, ran = result["scenarios"]
    assert "unload refused" in failed["session_error"]
    assert failed["samples"] == []
    assert [(v["check"], v["status"]) for v in failed["verdicts"]] == [("R1", FAIL), ("O2", FAIL)]
    assert all("unload refused" in v["detail"] for v in failed["verdicts"])
    assert verdict(result, "R1", sid="n1.format.b")["status"] == PASS
    assert result["summary"][FAIL] == 2


@pytest.mark.unit
def test_an_empty_scenario_list_ran_nothing():
    result, _ = run([])
    assert result["summary"]["nothing_ran"] is True


@pytest.mark.unit
def test_a_silent_backend_aborts_the_rest_of_the_run():
    """A stream that stops answering (its read timeout) leaves a backend no
    later step can trust: the run ends there, every scenario still to play
    fails with the diagnostic, and the result says it was aborted."""
    from tests.quality.engine import SessionAborted

    silent = SessionAborted("no line from the backend for 600 s")
    first = scenario(["S1"], sid="n1.format.first", samples=2)
    second = scenario(["S1"], sid="n1.format.second", samples=1)
    result, session = run([first, second], {PARAPHRASES[0]: silent})
    assert result["summary"]["aborted"] == "no line from the backend for 600 s"
    assert len(session.asked) == 1, "nothing is asked after the silence"
    entries = {entry["id"]: entry for entry in result["scenarios"]}
    for sid in ("n1.format.first", "n1.format.second"):
        assert entries[sid]["verdicts"], sid
        assert all(v["status"] == FAIL for v in entries[sid]["verdicts"]), sid
        assert "no line from the backend" in entries[sid]["verdicts"][0]["detail"], sid


class SentinelSession(FakeSession):
    def __init__(self, outputs, **kw):
        super().__init__({}, **kw)
        self.outputs = outputs

    def sentinel(self, prompt, runs, max_tokens):
        return list(self.outputs)


def _sentinel_run(outputs, goldens):
    sentinel = load_scenario(
        {
            "schema": 1,
            "id": "n1.sentinel.temperature_zero",
            "steps": [{"do": "sentinel", "label": "direct", "question": "Q?", "checks": ["G1"]}],
        }
    )
    clock = FakeClock()
    session = SentinelSession(outputs, clock=clock)
    ctx = RunContext(leg="ubuntu-cpu", model=MODEL, goldens=goldens)
    return run_scenarios([sentinel], session, ctx, clock=clock, sleep=clock.sleep)


PRIMES = "2, 3, 5, 7, 11"
PRIMES_SHA = "428cb33a8727427829f77c8c319b1ce74d00d1ed13a63d57853f7f1d39dc7498"


@pytest.mark.unit
def test_an_alert_check_never_fails_its_verdict():
    """G1 compares the sentinel's outputs with the golden recorded for the
    (scenario, step) of this leg and model: a difference is an alert, named on
    the verdict, never a failure."""
    goldens = {("n1.sentinel.temperature_zero", "direct"): ("0" * 64,)}
    result = _sentinel_run([PRIMES] * 3, goldens)
    found = verdict(result, "G1", sid="n1.sentinel.temperature_zero", step="direct")
    assert found["class"] == "alert"
    assert found["status"] == "alert"
    assert found["alerts"] and PRIMES_SHA in found["alerts"][0]
    assert result["summary"]["alert"] == 1 and result["summary"]["fail"] == 0


@pytest.mark.unit
def test_an_alert_check_passes_on_its_golden_and_is_not_measured_without_one():
    key = ("n1.sentinel.temperature_zero", "direct")
    found = verdict(
        _sentinel_run([PRIMES] * 3, {key: (PRIMES_SHA,)}),
        "G1",
        sid="n1.sentinel.temperature_zero",
        step="direct",
    )
    assert found["status"] == PASS and found["alerts"] == []
    missing = verdict(
        _sentinel_run([PRIMES] * 3, {}), "G1", sid="n1.sentinel.temperature_zero", step="direct"
    )
    assert missing["status"] == NOT_MEASURED
    assert PRIMES_SHA in missing["detail"], "the hashes to record are in the detail"


@pytest.mark.unit
def test_a_contract_whose_capacity_condition_never_held_is_not_measured():
    """O7 is judged after the tool turn its control names: a model that never
    called the tool leaves it unexercised, never failed (a Κ condition)."""
    tool_then_follow = scenario(
        [{"id": "O1", "first_tool": "search_knowledge_base"}],
        extra_steps=[
            {
                "do": "ask",
                "label": "follow",
                "question": "Thanks.",
                "checks": [{"id": "O7", "control": "ask:O1"}],
            }
        ],
    )
    result, _ = run([tool_then_follow])
    found = verdict(result, "O7", step="follow")
    assert found["status"] == NOT_MEASURED, found


@pytest.mark.unit
def test_a_conditional_contract_whose_condition_never_held_is_not_measured():
    """O10 judges a web search that failed offline: no search, nothing to judge."""
    result, _ = run([scenario(["O10"])])
    assert verdict(result, "O10")["status"] == NOT_MEASURED


class InfraSession(FakeSession):
    def open_other_conversation(self, models, setup):
        from tests.quality.engine import SessionInfra

        raise SessionInfra("llama3.2-1b was kept out by the network at its provisioning")


@pytest.mark.unit
def test_another_model_kept_out_by_the_infra_leaves_the_switch_not_measured():
    switch = scenario(
        ["@structural"],
        samples=1,
        paraphrases=["Hi?"],
        extra_steps=[
            {
                "do": "switch_ask",
                "label": "switched",
                "question": "Hello?",
                "args": {"to": ["llama3.2-1b"]},
                "checks": ["M2"],
            }
        ],
    )
    clock = FakeClock()
    session = InfraSession({}, clock=clock)
    result = run_scenarios(
        [switch], session, RunContext(leg="ubuntu-cpu", model=MODEL), clock=clock, sleep=clock.sleep
    )
    found = verdict(result, "M2", step="switched")
    assert found["status"] == NOT_MEASURED
    assert "kept out by the network" in found["infra"]
    assert verdict(result, "S1")["status"] == "pass", "the other steps are judged as usual"
