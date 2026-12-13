"""The leg's status (`n1-status-<leg>.json`): PASS, GATE_RED or INFRA, decided
by the code from what the session recorded, never by a person.

- a failing verdict of an armed gate is GATE_RED; one not armed is reported
  (probation) and does not block;
- INFRA only for the classified causes (the network or Hugging Face during the
  pinned download), and an INFRA leg that also has a gate red is GATE_RED;
- a session where nothing ran is never a pass: no run, a run started without
  its result, a result whose `summary.nothing_ran` is true, a provisioned
  model or a started profile that no run covered, are all GATE_RED;
- a backend that did not start, pinned weights that do not match their
  sha256, a model lost across a restart, a stop that was forced or left a
  process behind, or no stop at all, are GATE_RED;
- a missing status file is GATE_RED, unless the runner was explicitly lost.
"""

import json

import pytest

from tests.quality.session.status import (
    GATE_RED,
    INFRA,
    PASS,
    armed_gates,
    compute_status,
    read_status,
    write_status,
)

LEG = "ubuntu-cpu"
CLEAN_STOP = {"how": "graceful", "returncode": 0, "orphans": [], "unrequested_exit": False}


def _state(**changes):
    state = {
        "schema": 1,
        "leg": LEG,
        "runs": [{"index": 0, "profile": "default", "state": "stopped", "stop": CLEAN_STOP}],
        "models": {"qwen3-0.6b": {"row_id": 2}},
        "infra": [],
        "defects": [],
    }
    state.update(changes)
    return state


def _verdict(step, check, status, cls="sigma"):
    return {"step": step, "check": check, "class": cls, "status": status, "detail": "..."}


def _result(verdicts=(), nothing_ran=False, model="qwen3-0.6b"):
    entries = [{"id": "n1.format.hello", "source": "format.json", "verdicts": list(verdicts)}]
    if nothing_ran:
        entries = [{"id": "n1.format.hello", "source": "format.json", "skipped": "leg"}]
    counts = {PASS_: 0 for PASS_ in ("pass", "fail", "not_measured")}
    for verdict in verdicts:
        counts[verdict["status"]] += 1
    return {
        "schema": 1,
        "leg": LEG,
        "profile": "default",
        "model": {"id": model},
        "scenarios": entries,
        "summary": {**counts, "nothing_ran": nothing_ran},
    }


def _run(result, profile="default", model="qwen3-0.6b", started=True, error=None):
    return {
        "profile": profile,
        "model": model,
        "started": started,
        "result": result,
        "error": error,
    }


GATE = (LEG, "qwen3-0.6b", "n1.format.hello", "s0", "R2")


@pytest.mark.unit
def test_a_clean_run_passes():
    status = compute_status(_state(), [_run(_result([_verdict("s0", "R2", "pass")]))], set())
    assert status["status"] == PASS
    assert status["leg"] == LEG


@pytest.mark.unit
def test_a_failing_armed_gate_is_gate_red():
    runs = [_run(_result([_verdict("s0", "R2", "fail")]))]
    status = compute_status(_state(), runs, {GATE})
    assert status["status"] == GATE_RED
    assert status["gates_red"] == [
        {"model": "qwen3-0.6b", "scenario": "n1.format.hello", "step": "s0", "check": "R2"}
    ]


@pytest.mark.unit
def test_a_failing_verdict_not_armed_is_reported_without_blocking():
    runs = [_run(_result([_verdict("s0", "R2", "fail")]))]
    status = compute_status(_state(), runs, set())
    assert status["status"] == PASS
    assert status["probation_red"][0]["check"] == "R2"


@pytest.mark.unit
def test_infra_alone_is_infra():
    state = _state(infra=[{"stage": "provision", "detail": "HTTP 503 from the hub"}])
    status = compute_status(state, [], set())
    assert status["status"] == INFRA


@pytest.mark.unit
def test_infra_and_a_gate_red_together_are_gate_red():
    state = _state(infra=[{"stage": "provision", "detail": "HTTP 503 from the hub"}])
    runs = [_run(_result([_verdict("s0", "R2", "fail")]))]
    status = compute_status(state, runs, {GATE})
    assert status["status"] == GATE_RED


@pytest.mark.unit
def test_infra_and_a_defect_together_are_gate_red():
    state = _state(
        infra=[{"stage": "provision", "detail": "HTTP 503 from the hub"}],
        defects=[{"stage": "provision", "kind": "pinned_weights_invalid", "detail": "sha256"}],
    )
    assert compute_status(state, [], set())["status"] == GATE_RED


@pytest.mark.unit
@pytest.mark.parametrize(
    "kind", ["startup_error", "pinned_weights_invalid", "model_lost_on_restart"]
)
def test_a_recorded_defect_is_gate_red(kind):
    state = _state(defects=[{"stage": "start", "kind": kind, "detail": "..."}])
    runs = [_run(_result([_verdict("s0", "R2", "pass")]))]
    status = compute_status(state, runs, set())
    assert status["status"] == GATE_RED
    assert any(kind in reason for reason in status["reasons"])


@pytest.mark.unit
def test_nothing_ran_is_never_a_pass():
    status = compute_status(_state(), [_run(_result(nothing_ran=True))], set())
    assert status["status"] == GATE_RED
    assert any("nothing" in reason for reason in status["reasons"])


@pytest.mark.unit
def test_no_run_at_all_is_gate_red():
    assert compute_status(_state(), [], set())["status"] == GATE_RED


@pytest.mark.unit
def test_a_run_started_without_its_result_is_gate_red():
    status = compute_status(_state(), [_run(None)], set())
    assert status["status"] == GATE_RED


@pytest.mark.unit
def test_an_unreadable_result_is_gate_red():
    status = compute_status(_state(), [_run(None, error="not JSON")], set())
    assert status["status"] == GATE_RED


@pytest.mark.unit
def test_a_provisioned_model_no_run_covered_is_gate_red():
    state = _state(models={"qwen3-0.6b": {"row_id": 2}, "gemma3-1b": {"row_id": 3}})
    runs = [_run(_result([_verdict("s0", "R2", "pass")]))]
    status = compute_status(state, runs, set())
    assert status["status"] == GATE_RED
    assert any("gemma3-1b" in reason for reason in status["reasons"])


@pytest.mark.unit
def test_a_started_profile_no_run_covered_is_gate_red():
    state = _state(
        runs=[
            {"index": 0, "profile": "default", "state": "stopped", "stop": CLEAN_STOP},
            {"index": 1, "profile": "ctx4096", "state": "stopped", "stop": CLEAN_STOP},
        ]
    )
    runs = [_run(_result([_verdict("s0", "R2", "pass")]))]
    status = compute_status(state, runs, set())
    assert status["status"] == GATE_RED
    assert any("ctx4096" in reason for reason in status["reasons"])


@pytest.mark.unit
def test_the_absence_infra_explains_is_not_counted_twice():
    """The pinned download of the second model failed on the network: its
    missing run is the infra's doing, and the leg is INFRA, not GATE_RED."""
    state = _state(
        models={"qwen3-0.6b": {"row_id": 2}},
        infra=[{"stage": "provision", "model": "gemma3-1b", "detail": "connection reset"}],
    )
    runs = [_run(_result([_verdict("s0", "R2", "pass")]))]
    assert compute_status(state, runs, set())["status"] == INFRA


@pytest.mark.unit
@pytest.mark.parametrize(
    "stop",
    [
        {"how": "forced", "returncode": -9, "orphans": [], "unrequested_exit": False},
        {"how": "graceful", "returncode": 0, "orphans": [{"pid": 7, "command": "postgres"}]},
        {"how": "graceful", "returncode": 4, "orphans": [], "unrequested_exit": True},
        None,
    ],
    ids=["forced", "orphan", "died-on-its-own", "never-stopped"],
)
def test_a_backend_not_stopped_cleanly_is_gate_red(stop):
    run = {"index": 0, "profile": "default", "state": "stopped", "stop": stop}
    if stop is None:
        run = {"index": 0, "profile": "default", "state": "ready"}
    runs = [_run(_result([_verdict("s0", "R2", "pass")]))]
    status = compute_status(_state(runs=[run]), runs, set())
    assert status["status"] == GATE_RED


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
    assert armed_gates(None) == set()


@pytest.mark.unit
def test_armed_gates_refuses_a_malformed_ledger():
    with pytest.raises(ValueError):
        armed_gates({"schema": 1, "triplets": [{"leg": LEG, "gate": True}]})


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
    write_status(compute_status(_state(leg="windows-cpu"), [], set()), path)
    assert read_status(path, leg=LEG)["status"] == GATE_RED


@pytest.mark.unit
def test_a_written_status_reads_back(tmp_path):
    path = tmp_path / "n1-status-ubuntu-cpu.json"
    status = compute_status(_state(), [_run(_result([_verdict("s0", "R2", "pass")]))], set())
    write_status(status, path)
    assert read_status(path, leg=LEG) == status
