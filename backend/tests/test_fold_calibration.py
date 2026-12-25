"""`scripts/ci/fold_calibration.py`: the calibration record of a leg, the
fold of the last runs into what may be armed, and the fetch of the earlier
runs' records.

Every input is built here: a session folder with its results, records of
calibration and tag runs, the ledger, the models file and the scenarios.
"""

import importlib.util
import io
import json
import math
import zipfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(relative):
    spec = importlib.util.spec_from_file_location(Path(relative).stem, REPO_ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fold = _load("scripts/ci/fold_calibration.py")

LEG = "ubuntu-cpu"
MODELS = {
    "schema": 1,
    "models": [
        {
            "key": "qwen3-1.7b",
            "repo": "unsloth/Qwen3-1.7B-GGUF",
            "revision": "d" * 40,
            "files": [{"name": "Qwen3-1.7B-Q4_K_M.gguf", "sha256": "1" * 64, "size": 10}],
            "params_b": 1.7,
            "capabilities": ["thinking", "tools"],
            "catalog_link": "Qwen/Qwen3-1.7B-GGUF",
            "legs": ["ubuntu-cpu", "windows-cpu"],
        },
        {
            "key": "qwen3-1.7b-mlx",
            "repo": "Qwen/Qwen3-1.7B-MLX-4bit",
            "revision": "e" * 40,
            "files": [{"name": "model.safetensors", "sha256": "2" * 64, "size": 10}],
            "params_b": 1.7,
            "capabilities": ["thinking", "tools"],
            "catalog_link": "Qwen/Qwen3-1.7B-MLX-4bit",
            "legs": ["macos-mlx"],
        },
    ],
}
CONTRACT = {
    "schema": 1,
    "id": "n1.t.contract",
    "samples": 3,
    "steps": [
        {
            "do": "ask",
            "label": "answer",
            "lang": "en",
            "paraphrases": ["p1", "p2", "p3"],
            "checks": ["R2"],
        },
    ],
}
CAPACITY = {
    "schema": 1,
    "id": "n1.t.capacity",
    "samples": 3,
    "steps": [
        {"do": "ask", "lang": "en", "paraphrases": ["k1", "k2", "k3"], "checks": ["O1"]},
    ],
}
SCENARIOS = [CONTRACT, CAPACITY]


@pytest.fixture
def inputs(tmp_path):
    """The models file, the scenarios and an empty ledger, as on main."""
    models = tmp_path / "models.json"
    models.write_text(json.dumps(MODELS), encoding="utf-8")
    scenarios = tmp_path / "scenarios"
    scenarios.mkdir()
    (scenarios / "t.json").write_text(json.dumps(SCENARIOS), encoding="utf-8")
    ledger = tmp_path / "calibration.json"
    ledger.write_text(json.dumps({"schema": 1, "triplets": []}), encoding="utf-8")
    return {"models": models, "scenarios": scenarios, "ledger": ledger}


# ---------------- results, as the engine writes them ----------------


def _scenario_entry(scenario, step, check, cls, outcomes, questions=None):
    """One scenario of a result: `outcomes` per sample (pass, fail,
    not_measured), the verdict derived from its class."""
    questions = questions or [f"{scenario[-8:]}-q{i}" for i in range(len(outcomes))]
    samples = [
        {
            "index": i,
            "steps": [
                {
                    "label": step,
                    "question": questions[i],
                    "outcomes": [{"check": check, "class": cls, "status": status, "detail": ""}],
                }
            ],
        }
        for i, status in enumerate(outcomes)
    ]
    measured = sum(1 for s in outcomes if s != "not_measured")
    failures = outcomes.count("fail")
    if measured == 0:
        verdict = "fail" if cls.startswith("sigma") else "not_measured"
    elif cls == "sigma":
        verdict = "fail" if failures else "pass"
    else:
        verdict = "fail" if failures > (0 if measured < 3 else 1) else "pass"
    return {
        "id": scenario,
        "source": "t.json",
        "samples": samples,
        "verdicts": [
            {
                "step": step,
                "check": check,
                "class": cls,
                "status": verdict,
                "detail": "",
                "samples": len(outcomes),
                "measured": measured,
                "failures": failures,
                "failed_samples": [],
                "attention": [],
            }
        ],
    }


def _result(model, entries, aborted=None):
    summary = {"pass": 0, "fail": 0, "not_measured": 0, "nothing_ran": False}
    if aborted:
        summary["aborted"] = aborted
    return {
        "schema": 1,
        "leg": LEG,
        "profile": "default",
        "model": {"id": model, "params_b": 1.7, "capabilities": []},
        "app_capabilities": [],
        "scenarios": entries,
        "summary": summary,
    }


def _session(tmp_path, results):
    """A session folder: {(model, run id): result or None (started only)}."""
    session = tmp_path / "session"
    for (model, run), result in results.items():
        folder = session / "results" / "default" / model
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{run}.started").write_text("", encoding="utf-8")
        if result is not None:
            (folder / f"{run}.json").write_text(json.dumps(result), encoding="utf-8")
    status = tmp_path / f"n1-status-{LEG}.json"
    status.write_text(
        json.dumps({"schema": 1, "leg": LEG, "status": "PASS", "matrix": {"restricted": False}}),
        encoding="utf-8",
    )
    return session, status


def _record(tmp_path, inputs, session, status, *extra, kind="calibrate", run_id="101"):
    out = tmp_path / f"record-{run_id}.json"
    code = fold.main(
        [
            "record",
            "--session",
            str(session),
            "--status",
            str(status),
            "--leg",
            LEG,
            "--kind",
            kind,
            "--models",
            str(inputs["models"]),
            "--scenarios",
            str(inputs["scenarios"]),
            "--out",
            str(out),
            "--run-id",
            run_id,
            "--run-attempt",
            "1",
            "--commit",
            "c" * 40,
            "--ref",
            "refs/heads/main",
            "--created",
            "2026-12-14T10:00:00Z",
            *extra,
        ]
    )
    return code, out


# ---------------- record ----------------


def test_a_record_carries_every_verdict_with_its_paraphrases(tmp_path, inputs):
    entry = _scenario_entry(
        "n1.t.contract",
        "answer",
        "R2",
        "sigma",
        ["pass", "fail", "not_measured"],
        questions=["p1", "p2", "p3"],
    )
    session, status = _session(tmp_path, {("qwen3-1.7b", "r1"): _result("qwen3-1.7b", [entry])})
    code, out = _record(tmp_path, inputs, session, status)
    assert code == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["schema"] == 1
    assert (record["kind"], record["leg"], record["run_id"], record["run_attempt"]) == (
        "calibrate",
        LEG,
        "101",
        1,
    )
    assert record["ref"] == "refs/heads/main" and record["commit"] == "c" * 40
    assert record["status"] == "PASS" and record["restricted"] is False
    # Only the leg's models are pinned in the record; every scenario is hashed.
    assert set(record["models"]) == {"qwen3-1.7b"}
    assert set(record["scenarios"]) == {"n1.t.contract", "n1.t.capacity"}
    (triplet,) = record["triplets"]
    assert triplet == {
        "model": "qwen3-1.7b",
        "profile": "default",
        "scenario": "n1.t.contract",
        "step": "answer",
        "check": "R2",
        "class": "sigma",
        "status": "fail",
        "measured": 2,
        "failures": 1,
        "paraphrases": {"p1": {"measured": 1, "failed": 0}, "p2": {"measured": 1, "failed": 1}},
    }
    assert "stack" in record


def test_a_record_leaves_out_aborted_and_unfinished_runs_and_says_why(tmp_path, inputs):
    entry = _scenario_entry("n1.t.contract", "answer", "R2", "sigma", ["pass"] * 3)
    session, status = _session(
        tmp_path,
        {
            ("qwen3-1.7b", "r1"): _result("qwen3-1.7b", [entry], aborted="silent backend"),
            ("qwen3-1.7b", "r2"): None,
        },
    )
    code, out = _record(tmp_path, inputs, session, status)
    assert code == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["triplets"] == []
    whys = sorted(item["why"] for item in record["excluded"])
    assert whys[0].startswith("aborted")
    assert "no result" in whys[1]


def test_a_record_of_a_restricted_or_missing_status_says_so(tmp_path, inputs):
    session, status = _session(tmp_path, {})
    status.write_text(
        json.dumps(
            {"schema": 1, "leg": LEG, "status": "PASS_RESTRICTED", "matrix": {"restricted": True}}
        ),
        encoding="utf-8",
    )
    _, out = _record(tmp_path, inputs, session, status)
    assert json.loads(out.read_text(encoding="utf-8"))["restricted"] is True
    status.unlink()
    _, out = _record(tmp_path, inputs, session, status, run_id="102")
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "missing"


def test_a_record_refuses_an_unknown_kind(tmp_path, inputs):
    session, status = _session(tmp_path, {})
    code, out = _record(tmp_path, inputs, session, status, kind="run")
    assert code == 2
    assert not out.exists()


# ---------------- fold ----------------


def _pins(inputs):
    models = json.loads(inputs["models"].read_text(encoding="utf-8"))
    return {m["key"]: fold.model_pin(m) for m in models["models"]}


def _hashes():
    return {s["id"]: fold.scenario_hash(s) for s in SCENARIOS}


def _triplet(
    scenario, step, check, cls, status, measured, failures, paraphrases, model="qwen3-1.7b"
):
    return {
        "model": model,
        "profile": "default",
        "scenario": scenario,
        "step": step,
        "check": check,
        "class": cls,
        "status": status,
        "measured": measured,
        "failures": failures,
        "paraphrases": paraphrases,
    }


def _contract(status="pass", failures=0, measured=3, questions=("p1", "p2", "p3")):
    paraphrases = {q: {"measured": 1, "failed": 0} for q in questions}
    if failures:
        paraphrases[questions[0]]["failed"] = failures
    return _triplet(
        "n1.t.contract", "answer", "R2", "sigma", status, measured, failures, paraphrases
    )


def _capacity(status="pass", failures=0, measured=3, model="qwen3-1.7b"):
    paraphrases = {q: {"measured": 1, "failed": 0} for q in ("k1", "k2", "k3")[:measured]}
    if failures:
        paraphrases["k1"]["failed"] = failures
    return _triplet(
        "n1.t.capacity", "s0", "O1", "kappa", status, measured, failures, paraphrases, model=model
    )


def _write_record(
    folder,
    inputs,
    run_id,
    day,
    triplets,
    *,
    kind="calibrate",
    ref="refs/heads/main",
    attempt=1,
    restricted=False,
    leg=LEG,
    models=None,
    scenarios=None,
):
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "schema": 1,
        "kind": kind,
        "leg": leg,
        "run_id": str(run_id),
        "run_attempt": attempt,
        "commit": "c" * 40,
        "ref": ref,
        "created": f"2026-12-{day:02d}T10:00:00Z",
        "stack": {},
        "status": "PASS",
        "restricted": restricted,
        "models": models if models is not None else _pins(inputs),
        "scenarios": scenarios if scenarios is not None else _hashes(),
        "excluded": [],
        "triplets": triplets,
    }
    path = folder / f"{run_id}-{attempt}-{leg}.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _fold(tmp_path, inputs, *extra, records=None):
    out = tmp_path / "fold.json"
    summary = tmp_path / "summary.md"
    code = fold.main(
        [
            "fold",
            "--records",
            str(records or tmp_path / "records"),
            "--ledger",
            str(inputs["ledger"]),
            "--models",
            str(inputs["models"]),
            "--scenarios",
            str(inputs["scenarios"]),
            "--out",
            str(out),
            "--summary",
            str(summary),
            "--ledger-commit",
            "b" * 40,
            *extra,
        ]
    )
    result = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
    return code, result, summary.read_text(encoding="utf-8") if summary.exists() else ""


def _find(result, check, leg=LEG):
    (entry,) = [t for t in result["legs"][leg]["triplets"] if t["check"] == check]
    return entry


def _runs(tmp_path, inputs, count, triplets_of, start_day=1, **kwargs):
    for i in range(count):
        _write_record(
            tmp_path / "records", inputs, 1000 + i, start_day + i, triplets_of(i), **kwargs
        )


def test_five_clean_runs_arm_a_contract(tmp_path, inputs):
    _runs(tmp_path, inputs, 5, lambda i: [_contract()])
    code, result, summary = _fold(tmp_path, inputs)
    assert code == 0
    entry = _find(result, "R2")
    assert entry["runs"] == 5 and entry["measured"] == 15 and entry["failures"] == 0
    assert entry["armable"] is True and entry["armed"] is False
    assert result["legs"][LEG]["candidates"] == [
        {
            "leg": LEG,
            "model": "qwen3-1.7b",
            "scenario": "n1.t.contract",
            "step": "answer",
            "check": "R2",
            "gate": True,
        }
    ]
    assert result["ledger_commit"] == "b" * 40
    assert "n1.t.contract" in summary


def test_four_runs_do_not_arm(tmp_path, inputs):
    _runs(tmp_path, inputs, 4, lambda i: [_contract()])
    _, result, _ = _fold(tmp_path, inputs)
    entry = _find(result, "R2")
    assert entry["armable"] is False
    assert "4 runs" in entry["why"]


def test_one_failing_sample_does_not_arm(tmp_path, inputs):
    _runs(tmp_path, inputs, 6, lambda i: [_contract("fail", failures=1) if i == 2 else _contract()])
    _, result, _ = _fold(tmp_path, inputs)
    entry = _find(result, "R2")
    assert entry["failures"] == 1 and entry["armable"] is False
    assert "fail" in entry["why"]


def test_a_not_measured_verdict_does_not_arm(tmp_path, inputs):
    # An armed gate whose verdict is not_measured is red at the tag.
    _runs(
        tmp_path,
        inputs,
        6,
        lambda i: [_contract("not_measured", measured=0, questions=()) if i == 0 else _contract()],
    )
    _, result, _ = _fold(tmp_path, inputs)
    entry = _find(result, "R2")
    assert entry["armable"] is False
    assert "not_measured" in entry["why"]


def test_a_paraphrase_never_measured_does_not_arm(tmp_path, inputs):
    _runs(tmp_path, inputs, 5, lambda i: [_contract(measured=2, questions=("p1", "p2"))])
    _, result, _ = _fold(tmp_path, inputs)
    entry = _find(result, "R2")
    assert entry["armable"] is False
    assert "p3" in entry["why"]


def test_a_capacity_arms_only_on_every_sample_of_five_runs(tmp_path, inputs):
    _runs(tmp_path, inputs, 5, lambda i: [_capacity()])
    _, result, _ = _fold(tmp_path, inputs)
    assert _find(result, "O1")["armable"] is True
    # The verdict passes with one sample unmeasured, but a capacity is armed
    # on every sample: 14 of 15 is not enough.
    for path in (tmp_path / "records").iterdir():
        path.unlink()
    _runs(tmp_path, inputs, 5, lambda i: [_capacity(measured=2) if i == 4 else _capacity()])
    _, result, _ = _fold(tmp_path, inputs)
    entry = _find(result, "O1")
    assert entry["measured"] == 14 and entry["armable"] is False
    assert "15" in entry["why"]


def test_the_window_is_the_last_runs(tmp_path, inputs):
    # The failure is in the oldest run, outside a window of the last 5.
    _runs(tmp_path, inputs, 7, lambda i: [_contract("fail", failures=1) if i == 0 else _contract()])
    _, result, _ = _fold(tmp_path, inputs, "--window", "5")
    entry = _find(result, "R2")
    assert entry["runs"] == 5 and entry["failures"] == 0 and entry["armable"] is True
    assert [r["run_id"] for r in result["legs"][LEG]["records"]] == [
        "1006",
        "1005",
        "1004",
        "1003",
        "1002",
    ]


def test_runs_that_are_not_main_calibration_or_tag_runs_are_ignored(tmp_path, inputs):
    records = tmp_path / "records"
    _runs(tmp_path, inputs, 5, lambda i: [_contract()])
    _write_record(
        records, inputs, 2001, 20, [_contract("fail", failures=1)], ref="refs/heads/feature"
    )
    _write_record(records, inputs, 2002, 21, [_contract("fail", failures=1)], kind="run")
    _write_record(records, inputs, 2003, 22, [_contract("fail", failures=1)], restricted=True)
    (records / "broken.json").write_text("{nope", encoding="utf-8")
    _, result, _ = _fold(tmp_path, inputs)
    assert _find(result, "R2")["armable"] is True
    whys = " | ".join(item["why"] for item in result["ignored"])
    assert "refs/heads/feature" in whys
    assert "kind" in whys
    assert "restricted" in whys
    assert "broken.json" in whys


def test_a_tag_run_counts_and_a_rerun_replaces_its_first_attempt(tmp_path, inputs):
    records = tmp_path / "records"
    _runs(tmp_path, inputs, 4, lambda i: [_contract()])
    _write_record(
        records,
        inputs,
        3000,
        20,
        [_contract("fail", failures=1)],
        kind="tag",
        ref="refs/tags/v1.5.0",
    )
    _write_record(
        records, inputs, 3000, 21, [_contract()], kind="tag", ref="refs/tags/v1.5.0", attempt=2
    )
    _, result, _ = _fold(tmp_path, inputs)
    entry = _find(result, "R2")
    assert entry["runs"] == 5 and entry["failures"] == 0


def test_a_run_that_recorded_no_verdict_takes_no_place_in_the_window(tmp_path, inputs):
    # A leg that never got to play (a failed install, a backend that did not
    # start) records nothing; the window is the last runs that did.
    records = tmp_path / "records"
    _runs(tmp_path, inputs, 5, lambda i: [_contract()])
    for i in range(3):
        _write_record(records, inputs, 5000 + i, 20 + i, [])
    _, result, _ = _fold(tmp_path, inputs, "--window", "5")
    assert _find(result, "R2")["runs"] == 5
    assert result["legs"][LEG]["crashed_runs"] == ["5000", "5001", "5002"]


def test_a_crashed_run_is_a_disarm_signal_for_the_armed_gates(tmp_path, inputs):
    # At a tag, an armed gate that did not run is red: a leg that crashes in
    # the window would have failed the tag.
    inputs["ledger"].write_text(
        json.dumps(
            {
                "schema": 1,
                "triplets": [
                    {
                        "leg": LEG,
                        "model": "qwen3-1.7b",
                        "scenario": "n1.t.contract",
                        "step": "answer",
                        "check": "R2",
                        "gate": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    records = tmp_path / "records"
    _runs(tmp_path, inputs, 5, lambda i: [_contract()])
    _write_record(records, inputs, 6000, 3, [])  # inside the window's span
    _, result, summary = _fold(tmp_path, inputs)
    (disarm,) = result["legs"][LEG]["disarm"]
    assert disarm["check"] == "R2" and disarm["why"].startswith("crashed")
    assert "crashed" in summary


def test_a_crash_older_than_the_window_is_no_signal(tmp_path, inputs):
    records = tmp_path / "records"
    _write_record(records, inputs, 6001, 1, [])
    _runs(tmp_path, inputs, 5, lambda i: [_contract()], start_day=5)
    _, result, _ = _fold(tmp_path, inputs, "--window", "5")
    assert result["legs"][LEG]["crashed_runs"] == []


def test_an_armed_gate_no_run_observed_is_named(tmp_path, inputs):
    inputs["ledger"].write_text(
        json.dumps(
            {
                "schema": 1,
                "triplets": [
                    {
                        "leg": LEG,
                        "model": "qwen3-1.7b",
                        "scenario": "n1.t.capacity",
                        "step": "s0",
                        "check": "O1",
                        "gate": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _runs(tmp_path, inputs, 5, lambda i: [_contract()])
    _, result, summary = _fold(tmp_path, inputs)
    assert result["legs"][LEG]["armed_unobserved"] == [
        {"model": "qwen3-1.7b", "scenario": "n1.t.capacity", "step": "s0", "check": "O1"}
    ]
    assert "armed but not observed" in summary.lower()


def test_runs_on_another_pin_or_scenario_do_not_count(tmp_path, inputs):
    stale_pins = {**_pins(inputs), "qwen3-1.7b": "0" * 64}
    stale_scenarios = {**_hashes(), "n1.t.contract": "0" * 64}
    records = tmp_path / "records"
    _runs(tmp_path, inputs, 3, lambda i: [_contract()])
    _write_record(records, inputs, 4001, 20, [_contract()], models=stale_pins)
    _write_record(records, inputs, 4002, 21, [_contract()], scenarios=stale_scenarios)
    _, result, _ = _fold(tmp_path, inputs)
    entry = _find(result, "R2")
    assert entry["runs"] == 3 and entry["stale_runs"] == 2
    assert entry["armable"] is False


def test_an_armed_gate_that_failed_is_a_disarm_candidate(tmp_path, inputs):
    inputs["ledger"].write_text(
        json.dumps(
            {
                "schema": 1,
                "triplets": [
                    {
                        "leg": LEG,
                        "model": "qwen3-1.7b",
                        "scenario": "n1.t.contract",
                        "step": "answer",
                        "check": "R2",
                        "gate": True,
                    },
                    {
                        "leg": LEG,
                        "model": "qwen3-1.7b",
                        "scenario": "n1.t.capacity",
                        "step": "s0",
                        "check": "O1",
                        "gate": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    _runs(
        tmp_path,
        inputs,
        5,
        lambda i: [
            _contract("fail", failures=1) if i == 1 else _contract(),
            # 1 failing sample in 15: the verdict still passes (one in three), but
            # the capacity's rate falls under 0.98.
            _capacity(failures=1) if i == 3 else _capacity(),
        ],
    )
    _, result, summary = _fold(tmp_path, inputs)
    leg = result["legs"][LEG]
    assert leg["candidates"] == []
    disarm = {(d["check"], d["why"].split(":")[0]) for d in leg["disarm"]}
    assert ("R2", "fail") in disarm
    assert any(check == "O1" for check, _ in disarm)
    assert _find(result, "O1")["rate"] == pytest.approx(14 / 15)
    assert "disarm" in summary.lower()


def test_the_risk_bounds_follow_the_rule_of_three():
    assert fold.upper_failure_rate(0, 15) == pytest.approx(0.2)
    assert fold.upper_failure_rate(0, 400) == pytest.approx(0.0075)
    # One failure in 100: the Wilson score bound at 95 %.
    assert fold.upper_failure_rate(1, 100) == pytest.approx(0.05449, abs=1e-4)
    assert fold.upper_failure_rate(0, 0) == 1.0
    # A sigma verdict fails on any failing sample of its k.
    assert fold.verdict_failure("sigma", 0.2, 3) == pytest.approx(1 - 0.8**3)
    # A capacity (and a sigma_capacity) tolerates one in three: two must fail.
    assert fold.verdict_failure("kappa", 0.2, 3) == pytest.approx(1 - 0.8**3 - 3 * 0.2 * 0.8**2)
    assert fold.verdict_failure("sigma_capacity", 0.0075, 3) == pytest.approx(
        3 * 0.0075**2, rel=0.02
    )
    # Under three samples no failure is tolerated.
    assert fold.verdict_failure("kappa", 0.2, 2) == pytest.approx(1 - 0.8**2)
    assert fold.family_risk([0.1, 0.2]) == pytest.approx(1 - 0.9 * 0.8)
    assert fold.family_risk([]) == 0.0


def test_the_fold_publishes_the_family_risks_per_leg(tmp_path, inputs):
    _runs(tmp_path, inputs, 5, lambda i: [_contract(), _capacity()])
    _, result, summary = _fold(tmp_path, inputs)
    risk = result["legs"][LEG]["risk"]
    q = fold.upper_failure_rate(0, 15)
    assert risk["proposed"]["sigma"] == pytest.approx(fold.verdict_failure("sigma", q, 3))
    assert risk["proposed"]["kappa"] == pytest.approx(fold.verdict_failure("kappa", q, 3))
    assert risk["armed"] == {"sigma": 0.0, "kappa": 0.0}
    # Five runs are far from enough to bound a contract under 2 % per leg.
    assert result["legs"][LEG]["sigma_over_budget"] is True
    assert "2 %" in summary or "2%" in summary


def test_more_than_eight_capacity_gates_on_a_leg_are_flagged(tmp_path, inputs):
    models = json.loads(inputs["models"].read_text(encoding="utf-8"))
    keys = []
    for i in range(9):
        entry = dict(models["models"][0], key=f"m{i}")
        models["models"].append(entry)
        keys.append(f"m{i}")
    inputs["models"].write_text(json.dumps(models), encoding="utf-8")
    _runs(tmp_path, inputs, 5, lambda i: [_capacity(model=k) for k in keys])
    _, result, _ = _fold(tmp_path, inputs)
    leg = result["legs"][LEG]
    assert leg["kappa_gates"] == 9
    assert leg["kappa_over_cap"] is True


def test_an_unreadable_ledger_or_models_file_is_an_input_error(tmp_path, inputs):
    _runs(tmp_path, inputs, 1, lambda i: [_contract()])
    inputs["ledger"].write_text("{nope", encoding="utf-8")
    assert _fold(tmp_path, inputs)[0] == 2
    inputs["ledger"].write_text(json.dumps({"schema": 1, "triplets": []}), encoding="utf-8")
    inputs["models"].write_text("[]", encoding="utf-8")
    assert _fold(tmp_path, inputs)[0] == 2


def test_no_record_at_all_still_writes_an_empty_fold(tmp_path, inputs):
    (tmp_path / "records").mkdir()
    code, result, summary = _fold(tmp_path, inputs)
    assert code == 0
    assert all(not leg["records"] for leg in result["legs"].values())
    assert "no calibration run" in summary


def test_a_record_written_by_record_folds(tmp_path, inputs):
    """The record command's output is what the fold reads."""
    for i in range(5):
        entry = _scenario_entry(
            "n1.t.contract", "answer", "R2", "sigma", ["pass"] * 3, questions=["p1", "p2", "p3"]
        )
        session, status = _session(
            tmp_path / f"s{i}", {("qwen3-1.7b", "r1"): _result("qwen3-1.7b", [entry])}
        )
        records = tmp_path / "records"
        records.mkdir(exist_ok=True)
        out = records / f"{i}.json"
        assert (
            fold.main(
                [
                    "record",
                    "--session",
                    str(session),
                    "--status",
                    str(status),
                    "--leg",
                    LEG,
                    "--kind",
                    "calibrate",
                    "--models",
                    str(inputs["models"]),
                    "--scenarios",
                    str(inputs["scenarios"]),
                    "--out",
                    str(out),
                    "--run-id",
                    str(500 + i),
                    "--run-attempt",
                    "1",
                    "--commit",
                    "c" * 40,
                    "--ref",
                    "refs/heads/main",
                    "--created",
                    f"2026-12-{i + 1:02d}T10:00:00Z",
                ]
            )
            == 0
        )
    _, result, _ = _fold(tmp_path, inputs)
    assert _find(result, "R2")["armable"] is True


# ---------------- fetch: the earlier runs' records ----------------


REPO_ID = 4242


def _dispatch():
    return fold.SOURCES[0]


def _tag():
    return fold.SOURCES[1]


def _run(id_, event="workflow_dispatch", branch="main", repo=REPO_ID, attempt=1, title=""):
    return {
        "id": id_,
        "event": event,
        "head_branch": branch,
        "display_title": title,
        "head_sha": f"{id_:040d}",
        "run_attempt": attempt,
        "created_at": f"2026-12-{id_ % 28 + 1:02d}T08:00:00Z",
        "repository": {"id": REPO_ID},
        "head_repository": {"id": repo},
    }


def test_the_sources_are_main_dispatches_and_release_tag_pushes():
    assert _dispatch() == {
        "workflow": "quality.yml",
        "event": "workflow_dispatch",
        "branch": "main",
        "kind": "calibrate",
    }
    # The release stages run in release-quality.yml after a release run
    # (`workflow_run`, on main's definition); the run's name carries the tag.
    assert _tag() == {
        "workflow": "release-quality.yml",
        "event": "workflow_run",
        "branch": "main",
        "kind": "tag",
        "title": "Release quality ",
    }


def test_only_runs_of_the_repository_from_main_or_a_release_tag_are_read():
    runs = [
        _run(1),
        _run(2, event="pull_request"),  # a pull request uploads what it likes
        _run(3, repo=99),  # a fork's run
        _run(4, branch="feature/x"),  # a dispatch on a branch runs the branch's workflow
        _run(5),
    ]
    assert [r["id"] for r in fold.select_runs(runs, _dispatch(), REPO_ID)] == [1, 5]
    tags = [
        _run(6, "workflow_run", title="Release quality v1.5.0"),
        _run(7, "workflow_run", title="Release quality main"),  # no tag: the gate skipped
        _run(8, "workflow_run", branch="feature/x", title="Release quality v1.5.0"),
        _run(9, "push", "v1.5.0", title="Release quality v1.5.0"),
        _run(10, "workflow_run", title="Release quality v1.5.0\nv2"),
        _run(11, "workflow_run", repo=99, title="Release quality v1.5.0"),
    ]
    assert [r["id"] for r in fold.select_runs(tags, _tag(), REPO_ID)] == [6]


def test_a_record_is_stamped_with_its_runs_metadata():
    claimed = {
        "schema": 1,
        "kind": "calibrate",
        "leg": "windows-cpu",
        "run_id": "1",
        "run_attempt": 9,
        "commit": "f" * 40,
        "ref": "refs/heads/main",
        "created": "2099-01-01T00:00:00Z",
        "triplets": [],
    }
    run = _run(706, event="workflow_run", attempt=2, title="Release quality v1.5.0")
    stamped = fold.stamp(claimed, run, _tag(), LEG)
    assert stamped["run_id"] == "706" and stamped["run_attempt"] == 2
    assert stamped["leg"] == LEG and stamped["kind"] == "tag"
    assert stamped["ref"] == "refs/tags/v1.5.0"
    assert stamped["commit"] == f"{706:040d}"
    assert stamped["created"] == _run(706)["created_at"]
    assert fold.stamp(claimed, _run(5), _dispatch(), LEG)["ref"] == "refs/heads/main"


def _zip(members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_only_the_record_is_taken_from_an_artifact():
    record = b'{"schema": 1}'
    data = _zip({f"n1-calibration-{LEG}.json": record, "../evil.json": b"x", "other.txt": b"y"})
    assert fold.extract_record(data, LEG) == record
    assert fold.extract_record(_zip({"../evil.json": b"x"}), LEG) is None


def _record_bytes(triplets):
    return json.dumps(
        {"schema": 1, "kind": "calibrate", "leg": LEG, "restricted": False, "triplets": triplets}
    ).encode()


def test_fetch_counts_usable_records_and_reads_past_the_others(tmp_path):
    """Newest first: a run whose leg recorded no verdict (written, a crash),
    a `run` dispatch with no record, a pull request (never listed by event),
    then a usable run. The limit counts usable records only."""
    import urllib.error

    runs = [_run(906), _run(905), _run(904), _run(903), _run(902), _run(901)]
    not_run = json.dumps({**json.loads(_record_bytes([])), "not_run": "no installer"}).encode()
    artifacts = {
        906: {"n1-calibration-" + LEG: not_run},
        905: {"n1-calibration-" + LEG: _record_bytes([])},
        904: {},
        903: {"n1-calibration-" + LEG: _record_bytes([{"check": "R2"}])},
        902: {"n1-calibration-" + LEG: _record_bytes([{"check": "R2"}])},
        901: {"n1-calibration-" + LEG: _record_bytes([{"check": "R2"}])},
    }
    ids = {}
    calls = []

    def open_url(url):
        calls.append(url)
        if "/workflows/release-quality.yml/" in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        if "/workflows/quality.yml/runs" in url:
            assert "event=workflow_dispatch" in url
            return json.dumps({"total_count": len(runs), "workflow_runs": runs}).encode()
        if "/runs/" in url and "/artifacts" in url:
            run = int(url.split("/runs/")[1].split("/")[0])
            listing = []
            for name in artifacts[run]:
                ids[len(ids) + 1] = (run, name)
                listing.append({"id": len(ids), "name": name, "expired": False})
            return json.dumps({"total_count": len(listing), "artifacts": listing}).encode()
        assert url.endswith("/zip")
        run, name = ids[int(url.split("/artifacts/")[1].split("/")[0])]
        return _zip({f"{name}.json": artifacts[run][name]})

    out = tmp_path / "records"
    counts = fold.fetch("erudi-app/erudi", REPO_ID, [LEG], 2, out, open_url=open_url)
    # A leg that did not run is counted apart, never as a crash.
    assert counts == {LEG: {"usable": 2, "crashed": 1, "not_run": 1}}
    assert sorted(p.name for p in out.iterdir()) == [
        f"902-{LEG}.json",
        f"903-{LEG}.json",
        f"905-{LEG}.json",
        f"906-{LEG}.json",
    ]
    # The window was full at 902: the older run was never downloaded.
    assert not any("/runs/901/" in url for url in calls)
    written = json.loads((out / f"903-{LEG}.json").read_text(encoding="utf-8"))
    assert written["run_id"] == "903" and written["ref"] == "refs/heads/main"


def test_a_record_that_is_not_one_is_skipped(tmp_path):
    runs = [_run(910)]

    def open_url(url):
        if "/workflows/release-quality.yml/" in url:
            return json.dumps({"total_count": 0, "workflow_runs": []}).encode()
        if "/workflows/" in url:
            return json.dumps({"total_count": 1, "workflow_runs": runs}).encode()
        if "/artifacts?" in url:
            item = {"id": 1, "name": f"n1-calibration-{LEG}", "expired": False}
            return json.dumps({"total_count": 1, "artifacts": [item]}).encode()
        return _zip({f"n1-calibration-{LEG}.json": b"{not json"})

    out = tmp_path / "records"
    counts = fold.fetch("erudi-app/erudi", REPO_ID, [LEG], 5, out, open_url=open_url)
    assert counts == {LEG: {"usable": 0, "crashed": 0, "not_run": 0}}
    assert not list(out.iterdir())


def test_the_token_never_follows_a_redirect():
    # The artifact download redirects to blob storage: the token must stay
    # with the API host.
    request = fold.api_request("https://api.github.com/x", "secret")
    assert request.unredirected_hdrs.get("Authorization") == "Bearer secret"
    assert "Authorization" not in request.headers


def test_math_is_finite_for_every_leg_size():
    for n in (1, 3, 15, 45, 400, 10_000):
        assert math.isfinite(fold.upper_failure_rate(0, n))


# ---------------- a leg whose installer is not on the release ----------------

fetch_draft = _load("scripts/ci/fetch_draft_backend.py")

TAG = "v1.5.0"


class _Release:
    """A release holding `assets`, as `fetch` asks the API for it."""

    def __init__(self, assets):
        self.assets = assets

    def find(self, tag):
        return {"id": 1, "draft": True, "html_url": "u", "assets": self.assets}


def _not_run_of_a_frozen_leg(tmp_path, assets, leg="macos-mlx"):
    """The real fetch then extract of a leg: the `not_run` the extraction
    hands the record step (empty when it names none)."""
    fetch_draft.fetch(_Release(assets), TAG, leg, "draft", tmp_path / "asset")
    output = tmp_path / "github-output"
    code = fetch_draft.main(
        [
            "extract",
            "--leg",
            leg,
            "--tag",
            TAG,
            "--asset-dir",
            str(tmp_path / "asset"),
            "--out",
            str(tmp_path / "app"),
            "--github-output",
            str(output),
        ]
    )
    assert code == 1  # red either way: the release lacks what the leg tests
    lines = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    return lines.get("not_run", "")


def _record_of_a_leg_that_played_nothing(tmp_path, inputs, not_run, run_id):
    session, status = _session(tmp_path, {})
    status.write_text(json.dumps({"schema": 1, "status": "GATE_RED"}), encoding="utf-8")
    code, record = _record(
        tmp_path, inputs, session, status, "--not-run", not_run, kind="tag", run_id=run_id
    )
    assert code == 0
    # As fetched: of this leg, inside the window's span.
    data = json.loads(record.read_text(encoding="utf-8"))
    return {**data, "created": "2026-12-03T10:00:00Z"}


def test_a_leg_whose_installer_is_not_on_the_release_did_not_run(tmp_path, inputs):
    # Its build job never got a runner (or failed): the draft has no installer,
    # the leg plays no gate. That is no crash of the leg.
    not_run = _not_run_of_a_frozen_leg(tmp_path, [])
    assert not_run
    records = tmp_path / "records"
    _runs(tmp_path, inputs, 5, lambda i: [_contract()])
    record = _record_of_a_leg_that_played_nothing(tmp_path, inputs, not_run, "7000")
    (records / "7000.json").write_text(json.dumps(record), encoding="utf-8")
    _, result, summary = _fold(tmp_path, inputs)
    assert result["legs"][LEG]["crashed_runs"] == []
    assert [r["run_id"] for r in result["legs"][LEG]["records"]].count("7000") == 0
    (ignored,) = result["ignored"]
    assert "7000" in ignored["why"] and "did not run" in ignored["why"]
    assert "did not run" in summary


def test_an_installer_unlike_its_digest_is_still_a_crash(tmp_path, inputs, monkeypatch):
    # An installer that is there and wrong is the release's defect: only a
    # missing one means the leg did not run.
    def download(api, asset, dest, sleep):
        dest.write_bytes(b"x")
        return "0" * 64

    monkeypatch.setattr(fetch_draft, "_download", download)
    name = fetch_draft.asset_name("macos-mlx", TAG)
    assets = [{"name": name, "size": 1, "digest": "sha256:" + "1" * 64}]
    assert _not_run_of_a_frozen_leg(tmp_path, assets) == ""
    records = tmp_path / "records"
    _runs(tmp_path, inputs, 5, lambda i: [_contract()])
    record = _record_of_a_leg_that_played_nothing(tmp_path, inputs, "", "7001")
    (records / "7001.json").write_text(json.dumps(record), encoding="utf-8")
    _, result, _ = _fold(tmp_path, inputs)
    assert result["legs"][LEG]["crashed_runs"] == ["7001"]


def test_a_record_with_verdicts_counts_whatever_it_says_of_not_running(tmp_path, inputs):
    records = tmp_path / "records"
    _runs(tmp_path, inputs, 5, lambda i: [_contract()])
    for path in records.glob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**data, "not_run": "x"}), encoding="utf-8")
    _, result, _ = _fold(tmp_path, inputs)
    assert _find(result, "R2")["runs"] == 5
