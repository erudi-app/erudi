"""The leg's status, `n1-status-<leg>.json`: PASS, GATE_RED or INFRA.

The code decides, from what the session recorded:

- GATE_RED when an armed gate failed: a triplet (leg, model, scenario step,
  check) marked `gate` in the calibration ledger whose verdict is `fail`. A
  failing verdict that is not armed is listed under `probation_red` and does
  not block;
- GATE_RED when the session itself went wrong: a backend that did not start
  (`startup_error` and the like), pinned weights that do not match their pin,
  a catalog row missing, a model lost across a restart, a backend stopped by
  force, one that exited on its own, one never stopped, a process left behind;
- GATE_RED when nothing was judged, since a session where nothing ran is
  never a pass: no run recorded, a run started without its result, a result
  unreadable or whose `summary.nothing_ran` is true, a provisioned model or a
  started profile that no run covered;
- INFRA only for the classified causes (the network or the hub during the
  pinned download) and nothing red: an absence they explain (a model they
  kept from being provisioned, so from running) is theirs, not a defect;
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
STATUSES = frozenset({PASS, GATE_RED, INFRA})
SCHEMA = 1
_TRIPLET_KEYS = ("leg", "model", "scenario", "step", "check")

GateKey = tuple[str, str, str, str, str]


def armed_gates(ledger: dict[str, Any] | None) -> set[GateKey]:
    """The armed triplets of a calibration ledger:
    `{"schema": 1, "triplets": [{"leg", "model", "scenario", "step", "check",
    "gate": true|false, ...}]}`; other keys are the calibration's own."""
    if ledger is None:
        return set()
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


def _stop_reasons(run: dict[str, Any]) -> list[str]:
    name = f"start {run.get('index')} ({run.get('profile')})"
    stop = run.get("stop")
    if stop is None:
        if run.get("state") == "failed":
            return []  # the failed start is its own defect
        return [f"{name}: the backend was never stopped"]
    reasons = []
    if stop.get("how") == "forced":
        reasons.append(f"{name}: the backend did not stop within the grace and was killed")
    if stop.get("unrequested_exit"):
        reasons.append(f"{name}: the backend exited on its own (code {stop.get('returncode')})")
    for orphan in stop.get("orphans") or []:
        reasons.append(f"{name}: left behind pid {orphan.get('pid')}: {orphan.get('command')}")
    return reasons


def _run_summary(run: dict[str, Any]) -> dict[str, Any]:
    summary = (run.get("result") or {}).get("summary") or {}
    return {
        "profile": run["profile"],
        "model": run["model"],
        **{k: summary.get(k) for k in ("pass", "fail", "not_measured", "nothing_ran")},
    }


def compute_status(
    state: dict[str, Any] | None, runs: Iterable[dict[str, Any]], armed: set[GateKey]
) -> dict[str, Any]:
    runs = list(runs)
    if state is None:
        return {
            "schema": SCHEMA,
            "leg": None,
            "status": GATE_RED,
            "reasons": ["no quality session was started"],
            "gates_red": [],
            "probation_red": [],
            "infra": [],
            "runs": [],
        }
    leg = state["leg"]
    infra = list(state.get("infra") or [])
    reasons: list[str] = []
    absences: list[str] = []  # red unless an infra cause explains them
    for defect in state.get("defects") or []:
        reasons.append(
            f"{defect.get('stage')}: {defect.get('kind')}"
            + (f" {defect['code']}" if defect.get("code") else "")
            + f": {defect.get('detail')}"
        )
    for run in state.get("runs") or []:
        reasons.extend(_stop_reasons(run))

    gates_red, probation_red = [], []
    covered_models, covered_profiles = set(), set()
    for run in runs:
        name = f"{run['model']} under {run['profile']}"
        if run.get("error"):
            reasons.append(f"{name}: {run['error']}")
            continue
        result = run.get("result")
        if result is None:
            reasons.append(f"{name}: started, but no result was recorded")
            continue
        covered_models.add(run["model"])
        covered_profiles.add(run["profile"])
        if (result.get("summary") or {}).get("nothing_ran", True):
            reasons.append(f"{name}: nothing ran (every scenario skipped, or none given)")
        for entry in result.get("scenarios") or []:
            for verdict in entry.get("verdicts") or []:
                if verdict.get("status") != "fail":
                    continue
                triplet = {
                    "model": run["model"],
                    "scenario": entry.get("id"),
                    "step": verdict.get("step"),
                    "check": verdict.get("check"),
                }
                key = (leg, *(triplet[k] for k in _TRIPLET_KEYS[1:]))
                listed = {**triplet, "detail": verdict.get("detail")}
                (gates_red if key in armed else probation_red).append(
                    triplet if key in armed else listed
                )

    if not runs:
        absences.append("no run was recorded")
    for model in sorted(set(state.get("models") or {}) - covered_models):
        absences.append(f"the provisioned model {model} was not run")
    profiles = {
        run.get("profile") for run in state.get("runs") or [] if run.get("state") != "failed"
    }
    for profile in sorted(p for p in profiles - covered_profiles if p):
        absences.append(f"the profile {profile} was started but no run covered it")
    if not infra:
        reasons.extend(absences)

    if gates_red or reasons:
        status = GATE_RED
    elif infra:
        status = INFRA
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
        "unexplained_absences": absences if infra else [],
        "runs": [_run_summary(run) for run in runs],
    }


def write_status(status: dict[str, Any], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _red(leg: str | None, reason: str) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "leg": leg,
        "status": GATE_RED,
        "reasons": [reason],
        "gates_red": [],
        "probation_red": [],
        "infra": [],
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
