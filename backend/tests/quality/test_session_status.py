"""The leg's status (`n1-status-<leg>.json`): PASS, GATE_RED or INFRA, decided
by the code from what the session recorded, never by a person.

- a failing verdict of an armed gate is GATE_RED, and so is an armed gate
  that did not run or measured nothing; a failing verdict not armed is
  reported (probation) and does not block;
- INFRA only for the classified causes (the network or Hugging Face during the
  pinned download), and it excuses only the absences of the models it names;
  anything else red beside it makes the leg GATE_RED;
- a session where nothing was judged is never a pass: no run, a run started
  without its result, a result whose `summary.nothing_ran` is true, a run
  whose every scenario ended in a session error, a run whose every verdict is
  `not_measured`, a (model, profile) pair of the matrix no run covered;
- a backend that did not start, pinned weights that do not match their
  sha256, a model lost across a restart, a stop that was forced, exited with
  a code other than 0, without its `shutdown` event, cut short by the
  launcher's hard limit, or that left a process behind, or no stop at all,
  are GATE_RED;
- a missing status file is GATE_RED, unless the runner was explicitly lost.
"""

import json

import pytest

from tests.quality.session.status import (
    GATE_RED,
    INFRA,
    PASS,
    PASS_RESTRICTED,
    armed_gates,
    compute_status,
    read_status,
    write_status,
)

LEG = "ubuntu-cpu"
CLEAN_STOP = {
    "how": "graceful",
    "returncode": 0,
    "shutdown_event": True,
    "cut_short": False,
    "orphans": [],
    "unrequested_exit": False,
}


def _start(index=0, profile="default", stop=CLEAN_STOP, state="stopped"):
    return {"index": index, "profile": profile, "state": state, "stop": stop}


def _state(**changes):
    state = {
        "schema": 1,
        "leg": LEG,
        "runs": [_start()],
        "models": {"qwen3-0.6b": {"row_id": 2}},
        "infra": [],
        "defects": [],
    }
    state.update(changes)
    return state


def _verdict(step, check, status, cls="sigma"):
    return {"step": step, "check": check, "class": cls, "status": status, "detail": "..."}


def _result(verdicts=(), nothing_ran=False, model="qwen3-0.6b", entries=None):
    if entries is None:
        entries = [{"id": "n1.format.hello", "source": "format.json", "verdicts": list(verdicts)}]
    if nothing_ran:
        entries = [{"id": "n1.format.hello", "source": "format.json", "skipped": "leg"}]
    counts = {"pass": 0, "fail": 0, "not_measured": 0}
    for entry in entries:
        for verdict in entry.get("verdicts", []):
            counts[verdict["status"]] += 1
    return {
        "schema": 1,
        "leg": LEG,
        "profile": "default",
        "model": {"id": model},
        "scenarios": entries,
        "summary": {**counts, "nothing_ran": nothing_ran},
    }


def _run(result, profile="default", model="qwen3-0.6b", started=True, error=None, run_id="r1"):
    return {
        "profile": profile,
        "model": model,
        "run_id": run_id,
        "started": started,
        "result": result,
        "error": error,
    }


PASSING = _result([_verdict("s0", "R2", "pass")])
GATE = (LEG, "qwen3-0.6b", "n1.format.hello", "s0", "R2")


def _status(state=None, runs=None, armed=frozenset(), applied=True):
    return compute_status(
        _state() if state is None else state,
        [_run(PASSING)] if runs is None else runs,
        set(armed),
        ledger_applied=applied,
    )


@pytest.mark.unit
def test_a_clean_run_passes():
    status = _status()
    assert status["status"] == PASS
    assert status["leg"] == LEG


@pytest.mark.unit
def test_the_status_says_which_ledger_it_applied():
    status = _status(armed={GATE, ("windows-cpu", "m", "s", "s0", "R2")})
    assert status["ledger"] == {"applied": True, "armed": 1}  # this leg's triplets only
    assert _status(applied=False)["ledger"] == {"applied": False, "armed": 0}


@pytest.mark.unit
def test_a_failing_armed_gate_is_gate_red():
    runs = [_run(_result([_verdict("s0", "R2", "fail")]))]
    status = _status(runs=runs, armed={GATE})
    assert status["status"] == GATE_RED
    assert status["gates_red"] == [
        {
            "model": "qwen3-0.6b",
            "scenario": "n1.format.hello",
            "step": "s0",
            "check": "R2",
            "why": "fail",
        }
    ]


@pytest.mark.unit
def test_an_armed_gate_that_did_not_run_is_gate_red():
    runs = [_run(_result([_verdict("s0", "R1", "pass")]))]
    status = _status(runs=runs, armed={GATE})
    assert status["status"] == GATE_RED
    assert status["gates_red"][0]["why"] == "did not run"


@pytest.mark.unit
def test_an_armed_gate_that_measured_nothing_is_gate_red():
    runs = [_run(_result([_verdict("s0", "R2", "not_measured"), _verdict("s0", "R1", "pass")]))]
    status = _status(runs=runs, armed={GATE})
    assert status["status"] == GATE_RED
    assert status["gates_red"][0]["why"] == "not_measured"


@pytest.mark.unit
def test_an_armed_gate_of_a_model_infra_kept_out_is_infra():
    state = _state(
        models={"qwen3-0.6b": {"row_id": 2}},
        infra=[{"stage": "provision", "model": "gemma3-1b", "detail": "connection reset"}],
    )
    gemma_gate = (LEG, "gemma3-1b", "n1.format.hello", "s0", "R2")
    assert _status(state=state, armed={gemma_gate})["status"] == INFRA


@pytest.mark.unit
def test_a_failing_verdict_not_armed_is_reported_without_blocking():
    runs = [_run(_result([_verdict("s0", "R2", "fail"), _verdict("s0", "R1", "pass")]))]
    status = _status(runs=runs)
    assert status["status"] == PASS
    assert status["probation_red"][0]["check"] == "R2"


@pytest.mark.unit
def test_infra_alone_is_infra():
    state = _state(
        models={}, infra=[{"stage": "provision", "model": "qwen3-0.6b", "detail": "HTTP 503"}]
    )
    assert _status(state=state, runs=[])["status"] == INFRA


@pytest.mark.unit
def test_infra_excuses_only_the_models_it_names():
    """Infra on c; a and b were provisioned and never ran: their absence is not
    the infra's doing, so the leg is GATE_RED, which no waiver covers."""
    state = _state(
        models={"a": {"row_id": 1}, "b": {"row_id": 2}},
        infra=[{"stage": "provision", "model": "c", "detail": "connection reset"}],
    )
    status = _status(state=state, runs=[])
    assert status["status"] == GATE_RED
    assert any("a" in reason and "default" in reason for reason in status["reasons"])


@pytest.mark.unit
def test_infra_on_one_model_while_the_others_ran_is_infra():
    state = _state(infra=[{"stage": "provision", "model": "gemma3-1b", "detail": "reset"}])
    assert _status(state=state)["status"] == INFRA


@pytest.mark.unit
def test_infra_and_a_gate_red_together_are_gate_red():
    state = _state(infra=[{"stage": "provision", "model": "gemma3-1b", "detail": "HTTP 503"}])
    runs = [_run(_result([_verdict("s0", "R2", "fail")]))]
    assert _status(state=state, runs=runs, armed={GATE})["status"] == GATE_RED


@pytest.mark.unit
def test_infra_and_a_defect_together_are_gate_red():
    state = _state(
        infra=[{"stage": "provision", "model": "gemma3-1b", "detail": "HTTP 503"}],
        defects=[{"stage": "provision", "kind": "pinned_weights_invalid", "detail": "sha256"}],
    )
    assert _status(state=state)["status"] == GATE_RED


@pytest.mark.unit
@pytest.mark.parametrize(
    "kind", ["startup_error", "pinned_weights_invalid", "model_lost_on_restart"]
)
def test_a_recorded_defect_is_gate_red(kind):
    state = _state(defects=[{"stage": "start", "kind": kind, "detail": "..."}])
    status = _status(state=state)
    assert status["status"] == GATE_RED
    assert any(kind in reason for reason in status["reasons"])


@pytest.mark.unit
def test_nothing_ran_is_never_a_pass():
    status = _status(runs=[_run(_result(nothing_ran=True))])
    assert status["status"] == GATE_RED
    assert any("nothing ran" in reason for reason in status["reasons"])


@pytest.mark.unit
def test_a_run_whose_every_verdict_is_not_measured_is_gate_red():
    runs = [_run(_result([_verdict("s0", "R7", "not_measured", "kappa")]))]
    status = _status(runs=runs)
    assert status["status"] == GATE_RED
    assert any("nothing was measured" in reason for reason in status["reasons"])


@pytest.mark.unit
def test_a_run_whose_every_scenario_ended_in_a_session_error_is_gate_red():
    entries = [
        {
            "id": "n1.a",
            "source": "a.json",
            "session_error": "backend gone",
            "samples": [],
            "verdicts": [_verdict("s0", "S1", "fail")],
        },
        {
            "id": "n1.b",
            "source": "b.json",
            "samples": [{"index": 0, "steps": [{"label": "s0", "session_error": "reset"}]}],
            "verdicts": [_verdict("s0", "S1", "fail")],
        },
        {"id": "n1.c", "source": "c.json", "skipped": "leg"},
    ]
    status = _status(runs=[_run(_result(entries=entries))])
    assert status["status"] == GATE_RED
    assert any("session error" in reason for reason in status["reasons"])


@pytest.mark.unit
def test_one_scenario_with_a_session_error_among_others_is_not_the_run_s_fault():
    entries = [
        {
            "id": "n1.a",
            "source": "a.json",
            "session_error": "gone",
            "samples": [],
            "verdicts": [_verdict("s0", "S1", "fail")],
        },
        {
            "id": "n1.b",
            "source": "b.json",
            "samples": [{"index": 0, "steps": [{"label": "s0"}]}],
            "verdicts": [_verdict("s0", "S1", "pass")],
        },
    ]
    assert _status(runs=[_run(_result(entries=entries))])["status"] == PASS


@pytest.mark.unit
def test_no_run_at_all_is_gate_red():
    assert _status(runs=[])["status"] == GATE_RED


@pytest.mark.unit
def test_a_run_started_without_its_result_is_gate_red():
    assert _status(runs=[_run(None)])["status"] == GATE_RED


@pytest.mark.unit
def test_every_run_of_a_pair_counts_and_a_lost_one_stays_red():
    runs = [_run(PASSING, run_id="r1"), _run(None, run_id="r2")]
    status = _status(runs=runs)
    assert status["status"] == GATE_RED
    assert any("r2" in reason for reason in status["reasons"])


@pytest.mark.unit
def test_a_failing_gate_in_any_run_of_a_pair_is_gate_red():
    runs = [_run(PASSING, run_id="r1"), _run(_result([_verdict("s0", "R2", "fail")]), run_id="r2")]
    assert _status(runs=runs, armed={GATE})["status"] == GATE_RED


@pytest.mark.unit
def test_an_unreadable_result_is_gate_red():
    assert _status(runs=[_run(None, error="not JSON")])["status"] == GATE_RED


@pytest.mark.unit
def test_coverage_is_the_model_by_profile_matrix():
    state = _state(
        models={"a": {"row_id": 1}, "b": {"row_id": 2}},
        runs=[_start(0, "default"), _start(1, "ctx4096")],
    )
    runs = [
        _run(_result([_verdict("s0", "R2", "pass")], model="a"), model="a"),
        _run(_result([_verdict("s0", "R2", "pass")], model="b"), model="b"),
        _run(_result([_verdict("s0", "R2", "pass")], model="a"), model="a", profile="ctx4096"),
    ]
    status = _status(state=state, runs=runs)
    assert status["status"] == GATE_RED
    assert status["reasons"] == ["no run of the model b under the profile ctx4096"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "changes",
    [
        {"how": "forced", "returncode": -9},
        {"orphans": [{"pid": 7, "command": "postgres -D /root"}]},
        {"unrequested_exit": True, "returncode": 4},
        {"returncode": 1},
        {"shutdown_event": False},
        {"cut_short": True},
        {"how": "already_exited", "shutdown_event": False},
        {"how": "already_exited", "returncode": 3},
    ],
    ids=[
        "forced",
        "orphan",
        "died-on-its-own",
        "exit-code",
        "no-shutdown-event",
        "cut-short",
        "exited-silently",
        "exited-with-a-code",
    ],
)
def test_a_backend_not_stopped_cleanly_is_gate_red(changes):
    state = _state(runs=[_start(stop={**CLEAN_STOP, **changes})])
    assert _status(state=state)["status"] == GATE_RED


@pytest.mark.unit
def test_a_backend_already_gone_when_asked_to_stop_exited_on_its_own():
    """Even with code 0 and its `shutdown` event: nobody asked it to stop."""
    state = _state(runs=[_start(stop={**CLEAN_STOP, "how": "already_exited"})])
    status = _status(state=state)
    assert status["status"] == GATE_RED
    assert any("exited on its own" in reason for reason in status["reasons"])


@pytest.mark.unit
def test_orphans_that_cannot_be_ruled_out_are_gate_red():
    doubt = {
        "pid": None,
        "command": "orphans cannot be ruled out: the backend's start time is unknown",
    }
    state = _state(runs=[_start(stop={**CLEAN_STOP, "orphans": [doubt]})])
    status = _status(state=state)
    assert status["status"] == GATE_RED
    assert any("cannot be ruled out" in reason for reason in status["reasons"])


@pytest.mark.unit
def test_a_backend_never_stopped_is_gate_red():
    state = _state(runs=[{"index": 0, "profile": "default", "state": "ready"}])
    assert _status(state=state)["status"] == GATE_RED


@pytest.mark.unit
def test_armed_gates_reads_only_the_triplets_marked_gate():
    ledger = {
        "schema": 1,
        "triplets": [
            {
                "leg": LEG,
                "model": "qwen3-0.6b",
                "scenario": "n1.format.hello",
                "step": "s0",
                "check": "R2",
                "gate": True,
            },
            {
                "leg": LEG,
                "model": "qwen3-0.6b",
                "scenario": "n1.format.hello",
                "step": "s0",
                "check": "R7",
                "gate": False,
            },
        ],
    }
    assert armed_gates(ledger) == {GATE}


@pytest.mark.unit
@pytest.mark.parametrize(
    "ledger", [None, [], {"schema": 1}, {"schema": 1, "triplets": [{"leg": LEG, "gate": True}]}]
)
def test_armed_gates_refuses_a_malformed_ledger(ledger):
    with pytest.raises(ValueError):
        armed_gates(ledger)


@pytest.mark.unit
def test_a_missing_status_is_gate_red(tmp_path):
    status = read_status(tmp_path / "n1-status-ubuntu-cpu.json", leg=LEG)
    assert status["status"] == GATE_RED
    assert "missing" in status["reasons"][0]


@pytest.mark.unit
def test_a_missing_status_is_infra_only_when_the_runner_was_lost(tmp_path):
    status = read_status(tmp_path / "n1-status-ubuntu-cpu.json", leg=LEG, runner_lost=True)
    assert status["status"] == INFRA


@pytest.mark.unit
@pytest.mark.parametrize(
    "content",
    ["{not json", json.dumps({"schema": 1, "leg": LEG, "status": "GREEN"}), json.dumps([1])],
)
def test_an_unreadable_status_is_gate_red(tmp_path, content):
    path = tmp_path / "n1-status-ubuntu-cpu.json"
    path.write_text(content, encoding="utf-8")
    assert read_status(path, leg=LEG)["status"] == GATE_RED


@pytest.mark.unit
def test_a_status_for_another_leg_is_gate_red(tmp_path):
    path = tmp_path / "n1-status-ubuntu-cpu.json"
    write_status(_status(state=_state(leg="windows-cpu")), path)
    assert read_status(path, leg=LEG)["status"] == GATE_RED


@pytest.mark.unit
def test_a_written_status_reads_back(tmp_path):
    path = tmp_path / "n1-status-ubuntu-cpu.json"
    status = _status()
    write_status(status, path)
    assert read_status(path, leg=LEG) == status


# ---- the leg's matrix, and an upstream drift -------------------------------------


def _matrix_status(state=None, runs=None, matrix=(("qwen3-0.6b", "default"),), restricted=False):
    return compute_status(
        _state() if state is None else state,
        [_run(PASSING)] if runs is None else runs,
        set(),
        ledger_applied=True,
        matrix=list(matrix),
        restricted=restricted,
    )


@pytest.mark.unit
def test_a_model_of_the_legs_matrix_never_provisioned_is_red():
    """The matrix is the leg's (models.json), not what the session happened to
    provision: a model left out of the provisioning is a red, never a pass."""
    status = _matrix_status(matrix=[("qwen3-0.6b", "default"), ("gemma3-1b", "default")])
    assert status["status"] == GATE_RED
    assert any("gemma3-1b" in r and "default" in r for r in status["reasons"])
    assert status["matrix"] == {
        "pairs": [["qwen3-0.6b", "default"], ["gemma3-1b", "default"]],
        "restricted": False,
    }


@pytest.mark.unit
def test_a_profile_of_the_matrix_never_started_is_red():
    status = _matrix_status(matrix=[("qwen3-0.6b", "default"), ("qwen3-0.6b", "ctx4096")])
    assert status["status"] == GATE_RED
    assert any("ctx4096" in r for r in status["reasons"])


@pytest.mark.unit
def test_an_absence_the_infra_names_is_excused():
    state = _state(infra=[{"stage": "provision", "model": "gemma3-1b", "detail": "HTTP 503"}])
    status = _matrix_status(state, matrix=[("qwen3-0.6b", "default"), ("gemma3-1b", "default")])
    assert status["status"] == INFRA


@pytest.mark.unit
def test_an_upstream_drift_is_red_and_named():
    """D1b: the repository moved on since the pin. Running again changes
    nothing and re-pinning needs a new tag: not infrastructure, a red that
    names its remedy (promotion over it needs an explicit waiver)."""
    drift = [{"model": "gemma3-1b", "files": ["gemma-3-1b-it-Q4_K_M.gguf"], "detail": "moved on"}]
    state = _state(drift=drift)
    status = _matrix_status(state, matrix=[("qwen3-0.6b", "default"), ("gemma3-1b", "default")])
    assert status["status"] == GATE_RED
    assert "D1b upstream drift: refresh the pin for gemma3-1b" in status["reasons"]
    assert status["alerts"] == [
        {
            "check": "D1b",
            "model": "gemma3-1b",
            "detail": "moved on",
            "files": ["gemma-3-1b-it-Q4_K_M.gguf"],
            "action": "refresh the pin",
        }
    ]


@pytest.mark.unit
def test_a_drift_never_excuses_an_armed_gate_of_its_model():
    drift = [{"model": "qwen3-0.6b", "files": ["w.gguf"], "detail": "moved on"}]
    status = compute_status(_state(drift=drift), [], {GATE}, ledger_applied=True)
    assert status["status"] == GATE_RED
    assert status["gates_red"] and status["gates_red"][0]["why"] == "did not run"


@pytest.mark.unit
def test_a_restricted_matrix_is_never_a_pass(tmp_path):
    """A status over part of the leg's matrix (a local run) is at best
    PASS_RESTRICTED: a value no reader takes for a pass."""
    status = _matrix_status(restricted=True)
    assert status["status"] == PASS_RESTRICTED != PASS
    assert status["matrix"]["restricted"] is True
    write_status(status, tmp_path / "s.json")
    assert read_status(tmp_path / "s.json", leg=LEG)["status"] == PASS_RESTRICTED


@pytest.mark.unit
def test_a_restricted_matrix_keeps_its_reds():
    state = _state(defects=[{"stage": "start", "kind": "x", "detail": "y"}])
    assert _matrix_status(state, restricted=True)["status"] == GATE_RED


@pytest.mark.unit
def test_a_run_aborted_on_a_silent_backend_is_red():
    state = _state(aborted="no line from the backend for 600 s (n1.format.plain)")
    status = _matrix_status(state)
    assert status["status"] == GATE_RED
    assert any("aborted" in r and "no line" in r for r in status["reasons"])


def _sentinel_result(status, alerts):
    verdict = {
        **_verdict("direct", "G1", status, cls="alert"),
        "alerts": alerts,
    }
    sentinel = {"id": "n1.sentinel.temperature_zero", "source": "sentinels.json"}
    entries = [
        {**sentinel, "verdicts": [verdict, _verdict("direct", "G2", "pass")]},
    ]
    result = _result(entries=[])
    result["scenarios"] = entries
    result["summary"] = {"pass": 1, "fail": 0, "not_measured": 0, "alert": 1, "nothing_ran": False}
    return result


@pytest.mark.unit
def test_a_golden_that_moved_is_an_alert_never_a_red():
    """G1 (class alert): the sentinel's outputs are no longer the recorded
    ones. The status names it under `alerts`, beside D1b's, and stays PASS."""
    runs = [_run(_sentinel_result("alert", ["outputs ['ab12'] are not the recorded ['cd34']"]))]
    status = _status(runs=runs)
    assert status["status"] == PASS
    assert status["probation_red"] == []
    assert status["alerts"] == [
        {
            "check": "G1",
            "model": "qwen3-0.6b",
            "scenario": "n1.sentinel.temperature_zero",
            "step": "direct",
            "detail": "outputs ['ab12'] are not the recorded ['cd34']",
        }
    ]


@pytest.mark.unit
def test_an_armed_gate_left_unmeasured_by_the_infra_is_infra_not_red():
    """M2 on qwen3-0.6b needs llama3.2-1b, which the network kept out at its
    provisioning: the switch is not measured because of the infra, and the
    leg is INFRA, never GATE_RED for it."""
    verdict = {**_verdict("switched", "M2", "not_measured"), "infra": "llama3.2-1b kept out"}
    gate = (LEG, "qwen3-0.6b", "n1.format.hello", "switched", "M2")
    state = _state(infra=[{"stage": "provision", "model": "llama3.2-1b", "detail": "HTTP 503"}])
    status = _status(
        state=state, runs=[_run(_result([verdict, _verdict("s0", "R1", "pass")]))], armed={gate}
    )
    assert status["status"] == INFRA, status
    assert status["gates_red"] == []


@pytest.mark.unit
def test_a_capacity_that_fails_before_it_is_armed_is_reported_never_red():
    """A Κ verdict counts only once calibration arms it (P8): until then a
    failing one is listed under `probation_red`, with its class."""
    runs = [_run(_result([_verdict("notice", "O1", "fail", cls="kappa")]))]
    status = _status(runs=runs)
    assert status["status"] == PASS
    assert status["probation_red"][0]["check"] == "O1"
    assert status["probation_red"][0]["class"] == "kappa"
