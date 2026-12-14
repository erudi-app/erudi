"""The leg's status, `n1-status-<leg>.json`: PASS, GATE_RED or INFRA.

The code decides, from what the session recorded:

- GATE_RED when an armed gate did not pass: a triplet (leg, model, scenario
  step, check) marked `gate` in the calibration ledger whose verdict is
  `fail` in any run, or `not_measured`, or that no run produced (an armed gate
  that did not run never reads green). A failing verdict that is not armed is
  listed under `probation_red` and does not block;
- GATE_RED when the session itself went wrong: a backend that did not start
  (`startup_error` and the like), pinned weights that do not match their pin,
  a catalog row missing, a model lost across a restart, a provisioning that
  failed otherwise; a stop that is not clean (forced, an exit code other than
  0, no `shutdown` event, the launcher's own shutdown cut short, a process
  left behind, a backend that exited on its own or was never stopped);
- GATE_RED when nothing was judged, since a session where nothing ran is
  never a pass: a run started without its result, a result unreadable, whose
  `summary.nothing_ran` is true, whose every verdict is `not_measured`, or
  whose every scenario ended in a session error; and coverage, checked as a
  matrix: every (model, profile) pair of the leg's matrix (its models.json
  entries, `matrix`) must have a result, a model never provisioned included;
- GATE_RED on an upstream drift (the repository moved on since the pin, D1b:
  named among the reasons and under `alerts`; running again changes nothing)
  and on a run aborted on a silent backend;
- never red for an alert check (G1, the sentinel's golden outputs): a verdict
  `alert` is named under `alerts` and blocks nothing;
- INFRA only for the classified causes (the network or the hub during the
  provisioning, the session's own probe agreeing) when nothing above is red:
  they excuse the absences of the models they name, and nothing else;
- PASS_RESTRICTED, never PASS, for a status over part of the leg's matrix;
- PASS otherwise.

`read_status` is how a reader (the release annotation, the promotion) takes
a status: a missing or unreadable file is GATE_RED, never dispensable, unless
the caller knows the runner was explicitly lost (INFRA).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

PASS = "PASS"
GATE_RED = "GATE_RED"
INFRA = "INFRA"
# A pass over part of the leg's matrix (`status --model`, a local run): never
# PASS, so no reader of the statuses (the release annotation, the promotion)
# takes it for one.
PASS_RESTRICTED = "PASS_RESTRICTED"
STATUSES = frozenset({PASS, GATE_RED, INFRA, PASS_RESTRICTED})
# The verdict of an alert check whose samples differed (`engine/report.py`).
ALERT = "alert"
SCHEMA = 1
_TRIPLET_KEYS = ("leg", "model", "scenario", "step", "check")

GateKey = tuple[str, str, str, str, str]


def armed_gates(ledger: Any) -> set[GateKey]:
    """The armed triplets of a calibration ledger:
    `{"schema": 1, "triplets": [{"leg", "model", "scenario", "step", "check",
    "gate": true|false, ...}]}`; other keys are the calibration's own."""
    if not isinstance(ledger, dict) or not isinstance(ledger.get("triplets"), list):
        raise ValueError("a ledger is an object with a list of triplets")
    armed = set()
    for triplet in ledger["triplets"]:
        if not isinstance(triplet, dict) or not all(
            isinstance(triplet.get(k), str) for k in _TRIPLET_KEYS
        ):
            raise ValueError(f"a triplet names {list(_TRIPLET_KEYS)}: {triplet!r}")
        if triplet.get("gate") is True:
            armed.add(tuple(triplet[k] for k in _TRIPLET_KEYS))
    return armed


def stop_reasons(run: dict[str, Any]) -> list[str]:
    """Why a backend start did not end cleanly (empty when it did)."""
    name = f"start {run.get('index')} ({run.get('profile')})"
    stop = run.get("stop")
    failed = run.get("state") == "failed"  # the failed start is its own defect
    if stop is None:
        return [] if failed else [f"{name}: the backend was never stopped"]
    reasons = []
    if not failed:
        if stop.get("how") == "forced":
            reasons.append(f"{name}: the backend did not stop within the grace and was killed")
        elif stop.get("unrequested_exit") or stop.get("how") == "already_exited":
            reasons.append(f"{name}: the backend exited on its own (code {stop.get('returncode')})")
        else:
            if stop.get("returncode") != 0:
                reasons.append(f"{name}: the backend exited with code {stop.get('returncode')}")
            if not stop.get("shutdown_event"):
                reasons.append(f"{name}: the backend ended without its `shutdown` event")
        if stop.get("cut_short"):
            reasons.append(f"{name}: the launcher cut its own shutdown short (hard limit)")
    for orphan in stop.get("orphans") or []:
        if orphan.get("pid") is None:  # "orphans cannot be ruled out: ..."
            reasons.append(f"{name}: {orphan.get('command')}")
            continue
        why = f" ({orphan['why']})" if orphan.get("why") else ""
        reasons.append(f"{name}: left behind pid {orphan.get('pid')}{why}: {orphan.get('command')}")
    return reasons


def _errored(entry: dict[str, Any]) -> bool:
    """A scenario that ended in a session error: at its cold start, or in
    every sample it played."""
    if entry.get("session_error"):
        return True
    samples = entry.get("samples") or []
    return bool(samples) and all(
        any("session_error" in step for step in sample.get("steps") or []) for sample in samples
    )


def _run_name(run: dict[str, Any]) -> str:
    return f"{run['model']} under {run['profile']} (run {run.get('run_id')})"


def _run_summary(run: dict[str, Any]) -> dict[str, Any]:
    summary = (run.get("result") or {}).get("summary") or {}
    return {
        "profile": run["profile"],
        "model": run["model"],
        "run_id": run.get("run_id"),
        **{k: summary.get(k) for k in ("pass", "fail", "not_measured", "alert", "nothing_ran")},
    }


def compute_status(
    state: dict[str, Any] | None,
    runs: Iterable[dict[str, Any]],
    armed: set[GateKey],
    *,
    ledger_applied: bool,
    matrix: list[tuple[str, str]] | None = None,
    restricted: bool = False,
) -> dict[str, Any]:
    """`matrix`: the (model, profile) pairs the leg must cover (its models.json
    entries; `restricted` when a local run named only some of them). Without
    one, every provisioned model under every profile started."""
    runs = list(runs)
    leg = state["leg"] if state else None
    leg_armed = sorted(key for key in armed if key[0] == leg)
    ledger = {"applied": ledger_applied, "armed": len(leg_armed)}
    if state is None:
        return _red(None, "no quality session was started", ledger)
    infra = list(state.get("infra") or [])
    drift = list(state.get("drift") or [])
    infra_models = {cause["model"] for cause in infra if cause.get("model")}
    # An upstream drift (D1b): the model was kept out, and running again
    # changes nothing: GATE_RED, naming the remedy, and its absence excuses
    # nothing (promotion over it needs an explicit waiver).
    alerts = [
        {
            "check": "D1b",
            "model": entry["model"],
            "detail": entry.get("detail"),
            "files": entry.get("files"),
            "action": "refresh the pin",
        }
        for entry in drift
    ]
    reasons: list[str] = []
    for defect in state.get("defects") or []:
        reasons.append(
            f"{defect.get('stage')}: {defect.get('kind')}"
            + (f" {defect['code']}" if defect.get("code") else "")
            + f": {defect.get('detail')}"
        )
    for start in state.get("runs") or []:
        reasons.extend(stop_reasons(start))
    for entry in drift:
        reasons.append(f"D1b upstream drift: refresh the pin for {entry['model']}")
    if state.get("aborted"):
        reasons.append(f"the run was aborted: {state['aborted']}")

    observed: dict[GateKey, list[str]] = {}
    # Verdicts the infrastructure left unmeasured (another model kept out).
    infra_verdicts: dict[GateKey, str] = {}
    probation_red = []
    covered: set[tuple[str, str]] = set()
    for run in runs:
        if run.get("error"):
            reasons.append(f"{_run_name(run)}: {run['error']}")
            continue
        result = run.get("result")
        if result is None:
            reasons.append(f"{_run_name(run)}: started, but no result was recorded")
            continue
        covered.add((run["model"], run["profile"]))
        if (result.get("summary") or {}).get("nothing_ran", True):
            reasons.append(f"{_run_name(run)}: nothing ran (every scenario skipped, or none given)")
            continue
        played = [entry for entry in result.get("scenarios") or [] if "verdicts" in entry]
        verdicts = [v for entry in played for v in entry.get("verdicts") or []]
        if played and all(_errored(entry) for entry in played):
            reasons.append(f"{_run_name(run)}: every scenario ended in a session error")
        elif all(v.get("status") == "not_measured" for v in verdicts):
            reasons.append(f"{_run_name(run)}: nothing was measured (no verdict but not_measured)")
        for entry in played:
            for verdict in entry.get("verdicts") or []:
                key = (
                    leg,
                    run["model"],
                    entry.get("id"),
                    verdict.get("step"),
                    verdict.get("check"),
                )
                observed.setdefault(key, []).append(verdict.get("status"))
                if verdict.get("infra"):
                    infra_verdicts[key] = str(verdict["infra"])
                if verdict.get("status") == "fail" and key not in armed:
                    probation_red.append(
                        {
                            "model": key[1],
                            "scenario": key[2],
                            "step": key[3],
                            "check": key[4],
                            "class": verdict.get("class"),
                            "detail": verdict.get("detail"),
                        }
                    )
                if verdict.get("status") == ALERT:
                    # An alert check (G1) never blocks: it is named, like D1b.
                    for detail in verdict.get("alerts") or [verdict.get("detail")]:
                        alerts.append(
                            {
                                "check": key[4],
                                "model": key[1],
                                "scenario": key[2],
                                "step": key[3],
                                "detail": detail,
                            }
                        )

    gates_red = []
    for key in leg_armed:
        seen = observed.get(key)
        if not seen:
            if key[1] in infra_models:
                continue  # the infra kept that model out: the absence is the infra's
            why = "did not run"
        elif "fail" in seen:
            why = "fail"
        elif "not_measured" in seen and key in infra_verdicts:
            # The infra kept out what the step needed: INFRA, not a red.
            infra.append({"stage": "run", "model": key[1], "detail": infra_verdicts[key]})
            continue
        elif "not_measured" in seen:
            why = "not_measured"
        else:
            continue
        gates_red.append(
            {"model": key[1], "scenario": key[2], "step": key[3], "check": key[4], "why": why}
        )

    models = sorted(state.get("models") or {})
    if matrix is None:
        profiles: list[str] = []
        for start in state.get("runs") or []:
            if start.get("state") != "failed" and start.get("profile") not in profiles:
                profiles.append(start["profile"])
        matrix = [(model, profile) for model in models for profile in profiles]
    for model, profile in matrix:
        if (model, profile) not in covered and model not in infra_models:
            reasons.append(f"no run of the model {model} under the profile {profile}")
    if not runs and not models and not infra and not drift:
        reasons.append("no run was recorded")

    if gates_red or reasons:
        status = GATE_RED
    elif infra:
        status = INFRA
    elif restricted:
        status = PASS_RESTRICTED
    else:
        status = PASS
    return {
        "schema": SCHEMA,
        "leg": leg,
        "status": status,
        "reasons": reasons,
        "gates_red": gates_red,
        "probation_red": probation_red,
        "infra": infra,
        "alerts": alerts,
        "ledger": ledger,
        "matrix": {"pairs": [list(pair) for pair in matrix], "restricted": restricted},
        "runs": [_run_summary(run) for run in runs],
    }


def write_status(status: dict[str, Any], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _red(leg: str | None, reason: str, ledger: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "leg": leg,
        "status": GATE_RED,
        "reasons": [reason],
        "gates_red": [],
        "probation_red": [],
        "infra": [],
        "alerts": [],
        "ledger": ledger or {"applied": False, "armed": 0},
        "runs": [],
    }


def read_status(path: Path | str, *, leg: str | None, runner_lost: bool = False) -> dict[str, Any]:
    """The status a leg wrote, or the status its absence stands for: GATE_RED
    (a timeout, a crash) unless the runner was explicitly lost (INFRA)."""
    path = Path(path)
    if not path.is_file():
        if runner_lost:
            return {**_red(leg, f"{path.name}: missing, the runner was lost"), "status": INFRA}
        return _red(leg, f"{path.name}: missing (a leg that ended without a status)")
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return _red(leg, f"{path.name}: unreadable: {exc}")
    if (
        not isinstance(status, dict)
        or status.get("schema") != SCHEMA
        or status.get("status") not in STATUSES
    ):
        return _red(leg, f"{path.name}: not a status (schema {SCHEMA})")
    if leg is not None and status.get("leg") != leg:
        return _red(leg, f"{path.name}: the status of leg {status.get('leg')}, not {leg}")
    return status
