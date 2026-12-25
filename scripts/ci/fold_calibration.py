"""The N1 calibration: each calibration run's record, and the fold of the last
runs into what the ledger may arm.

    python scripts/ci/fold_calibration.py record --session <dir> --status <n1-status-<leg>.json> \\
        --leg <leg> --kind calibrate|tag --models <models.json> --scenarios <dir> --out <file>
    python scripts/ci/fold_calibration.py fetch --repo <owner/name> --repository-id <id> \\
        --leg <leg> [--leg ...] --limit <N> --out <dir>
    python scripts/ci/fold_calibration.py fold --records <dir> [<dir> ...] --ledger <calibration.json> \\
        --models <models.json> --scenarios <dir> --out <file> [--window N] [--ledger-commit <sha>]

**record** turns a leg's session (its results, `results/<profile>/<model>/<run>.json`)
into the record of one calibration run (schema 1): the run (kind, leg, run id
and attempt, commit, ref, time), the runner's stack (reported, never
compared), the leg's status, the pin of each model of the leg and the hash of
each scenario as they were in that run, and one entry per verdict of each
result: its status, its measured samples and failures, and per paraphrase
(the question asked) the samples measured and failed. A result of a run
aborted on a silent backend, or a run started without a result, is left out
and named under `excluded`. ``--not-run <why>`` (a frozen leg whose
installer is not on the release) is recorded as ``not_run``. Run by the `n1` job of `quality.yml` on a
calibration dispatch and on a release stage; the record is uploaded as the
artifact `n1-calibration-<leg>`, kept 90 days.

**fetch** downloads the records the fold reads, the folding run's own
included, through the runs the Actions API lists (`SOURCES`): the
`workflow_dispatch` runs of `quality.yml` on `main`, and the `workflow_run`
runs of `release-quality.yml` (the release stages, on `main`'s definition)
whose run name carries a `v*` tag, of this repository (`--repository-id`, the
run and its head both), newest first; a stage's record takes its tag from that
run name (`refs/tags/<tag>`). A run's `n1-calibration-<leg>` artifact is
downloaded and stamped with the run's own metadata (`stamp`: run id,
attempt, commit, ref, time, kind, leg), whatever the record claims: a pull
request, a fork or a branch can upload an artifact of that name, never be
listed. Per leg and source it reads on until `--limit` records hold verdicts;
one without any (a leg that crashed, or one that did not run and says
``not_run``) is written too, for the fold, and fills no place. Needs `actions: read` (`GH_TOKEN` or `GITHUB_TOKEN`); the token is
never sent to the storage the download redirects to.

**fold** reads every record under `--records` and, per leg, keeps the last
`--window` runs (newest first; a run's latest attempt) among the calibration
and tag runs of `main` or a release tag whose status covers the whole leg
and that recorded a verdict. A record that says `not_run` and holds no verdict
is ignored, with why: its leg had nothing to play, as a job no runner took,
which leaves no record. Any other run whose leg recorded no verdict takes no
place, but one within the window's span is a crash (`crashed_runs`), a
disarm signal for every armed gate of the leg: at a tag, an armed gate that
does not run is red.
A record entry counts only when the model's pin and the scenario's hash are
those of the models file and scenarios given (`main`'s): a run on other
weights or another scenario tested something else (`stale_runs`). Per triplet
(leg, model, scenario, step, check) it publishes the runs, the verdicts, the
samples measured, the failures, the paraphrases measured, the pass rate, the
upper bound of the failure rate per sample at 95 % (the rule of three, 3/n,
with no failure; Wilson's score bound otherwise) and the probability that the
verdict fails at a tag (`p_verdict`: any failing sample for a pure contract;
two failing samples of three for a capacity or a contract a small model can
miss, one when fewer than three are measured). Then:

- `armable`: at least `MIN_RUNS` runs in the window, every verdict a pass
  (a gate whose verdict is `not_measured` is red at a tag), no failing
  sample, every paraphrase of the step measured; a capacity (`kappa`) needs
  every sample of every run measured (`MIN_RUNS` x the scenario's samples at
  least). `why` says what is missing;
- `candidates`: the armable triplets not yet armed, as ledger triplets;
- `disarm`: armed triplets the window contradicts: a crash, a failing or
  `not_measured` verdict, or for a capacity a pass rate under
  `KAPPA_MIN_RATE`;
- `armed_unobserved`: armed triplets no run of the window produced;
- per leg, the family risk (1 - product of (1 - p_verdict)) of the armed
  triplets and of the armed and the candidates together, for the contracts
  (`sigma`, `sigma_capacity`) and the capacities (`kappa`), with
  `sigma_over_budget` above `SIGMA_RISK_BUDGET` per leg, and the number of
  capacity gates with `kappa_over_cap` above `KAPPA_CAP`.

The fold decides nothing: arming is a pull request on `main`'s
`calibration.json`. Exit 0 when written; 2 when the ledger, the models file
or the scenarios cannot be read (a record that cannot be read is ignored,
with why). The job summary (``--summary``, default ``$GITHUB_STEP_SUMMARY``)
gets the per-leg view.

Standard library only.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import json
import math
import os
import platform
import re
import sys
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

SCHEMA = 1
KINDS = ("calibrate", "tag")
# Every N1 leg (scripts/ci/n1_leg.py): the source legs, and the CUDA
# installers' legs, which record at release tags only.
LEGS = ("ubuntu-cpu", "windows-cpu", "macos-mlx", "cudabundle-win", "cudabundle-linux")
REFS = ("refs/heads/main", "refs/tags/v*")
WINDOW = 10
MIN_RUNS = 5
KAPPA_MIN_RATE = 0.98
SIGMA_RISK_BUDGET = 0.02
KAPPA_CAP = 8
Z95 = 1.96
SIGMA_CLASSES = ("sigma", "sigma_capacity")
API_URL = "https://api.github.com"
PER_PAGE = 100
DONE, INPUT_ERROR = 0, 2


def _say(message: str) -> None:
    print(f"fold_calibration: {message}", file=sys.stderr)


def _canonical(data: Any) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def model_pin(entry: dict) -> str:
    """What a model is, for the calibration: its repository, revision and files."""
    return _canonical({k: entry.get(k) for k in ("repo", "revision", "files")})


def scenario_hash(scenario: dict) -> str:
    return _canonical(scenario)


def read_models(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise ValueError(f"{path}: a models file is {{'schema': 1, 'models': [...]}}")
    for entry in data["models"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("key"), str):
            raise ValueError(f"{path}: a model is an object with a key")
    return data["models"]


def read_scenarios(folder: Path) -> list[dict]:
    """Every scenario object of the folder's `*.json` files, as written."""
    files = sorted(Path(folder).glob("*.json"))
    if not files:
        raise ValueError(f"{folder}: no scenario file")
    scenarios = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for entry in data if isinstance(data, list) else [data]:
            if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
                raise ValueError(f"{path.name}: a scenario is an object with an id")
            scenarios.append(entry)
    return scenarios


def _steps(scenario: dict) -> dict[str, dict]:
    """The scenario's steps by label (`s<index>` when it names none)."""
    return {
        step.get("label", f"s{index}"): step
        for index, step in enumerate(scenario.get("steps") or [])
        if isinstance(step, dict)
    }


def _questions(step: dict) -> list[str]:
    if step.get("paraphrases"):
        return list(step["paraphrases"])
    return [step["question"]] if step.get("question") else []


# ---------------------------------------------------------------- record


def _stack() -> dict:
    return {
        "runner_os": os.environ.get("RUNNER_OS"),
        "runner_arch": os.environ.get("RUNNER_ARCH"),
        "image": os.environ.get("ImageOS"),
        "image_version": os.environ.get("ImageVersion"),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }


def _entries(model: str, profile: str, result: dict) -> list[dict]:
    entries = []
    for scenario in result.get("scenarios") or []:
        for verdict in scenario.get("verdicts") or []:
            step, check = verdict.get("step"), verdict.get("check")
            paraphrases: dict[str, dict] = {}
            for sample in scenario.get("samples") or []:
                for recorded in sample.get("steps") or []:
                    if recorded.get("label") != step:
                        continue
                    for outcome in recorded.get("outcomes") or []:
                        if outcome.get("check") != check or outcome.get("status") == "not_measured":
                            continue
                        cell = paraphrases.setdefault(
                            recorded.get("question"), {"measured": 0, "failed": 0}
                        )
                        cell["measured"] += 1
                        cell["failed"] += outcome.get("status") == "fail"
            entries.append(
                {
                    "model": model,
                    "profile": profile,
                    "scenario": scenario.get("id"),
                    "step": step,
                    "check": check,
                    "class": verdict.get("class"),
                    "status": verdict.get("status"),
                    "measured": verdict.get("measured", 0),
                    "failures": verdict.get("failures", 0),
                    "paraphrases": paraphrases,
                }
            )
    return entries


def build_record(args) -> dict:
    models = read_models(Path(args.models))
    scenarios = read_scenarios(Path(args.scenarios))
    try:
        status = json.loads(Path(args.status).read_text(encoding="utf-8"))
        if not isinstance(status, dict):
            raise ValueError("not an object")
    except (OSError, ValueError):
        status = {"status": "missing"}
    record = {
        "schema": SCHEMA,
        "kind": args.kind,
        "leg": args.leg,
        "run_id": str(args.run_id),
        "run_attempt": int(args.run_attempt or 1),
        "commit": args.commit,
        "ref": args.ref,
        "created": args.created or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stack": _stack(),
        "status": status.get("status", "missing"),
        "restricted": bool((status.get("matrix") or {}).get("restricted")),
        "models": {m["key"]: model_pin(m) for m in models if args.leg in (m.get("legs") or LEGS)},
        "scenarios": {s["id"]: scenario_hash(s) for s in scenarios},
        "excluded": [],
        "triplets": [],
    }
    if args.not_run:
        record["not_run"] = args.not_run
    results = Path(args.session) / "results"
    for started in sorted(results.glob("*/*/*.started")):
        profile, model, run = started.parent.parent.name, started.parent.name, started.stem
        path = started.with_suffix(".json")
        where = {"model": model, "profile": profile, "run": run}
        if not path.is_file():
            record["excluded"].append({**where, "why": "started, no result recorded"})
            continue
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            record["excluded"].append({**where, "why": f"unreadable result: {exc}"})
            continue
        aborted = (result.get("summary") or {}).get("aborted")
        if aborted:
            record["excluded"].append({**where, "why": f"aborted: {aborted}"})
            continue
        record["triplets"].extend(_entries(model, profile, result))
    return record


def cmd_record(args) -> int:
    if args.kind not in KINDS:
        _say(f"--kind must be one of {KINDS}")
        return INPUT_ERROR
    try:
        record = build_record(args)
    except (OSError, ValueError) as exc:
        _say(f"cannot record: {exc}")
        return INPUT_ERROR
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"recorded {len(record['triplets'])} verdicts of {args.leg} ({args.kind}),"
        f" {len(record['excluded'])} excluded, in {out}"
    )
    return DONE


# ------------------------------------------------------------------ risk


def upper_failure_rate(failures: int, n: int) -> float:
    """The upper bound at 95 % of a per-sample failure rate: 3/n with no
    failure (the rule of three), Wilson's score bound otherwise."""
    if n <= 0:
        return 1.0
    if failures == 0:
        return min(1.0, 3.0 / n)
    p = failures / n
    z2 = Z95 * Z95
    centre = p + z2 / (2 * n)
    margin = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return min(1.0, (centre + margin) / (1 + z2 / n))


def verdict_failure(cls: str, q: float, k: int) -> float:
    """The probability that a verdict over `k` samples fails when each sample
    fails with probability `q`: any failure for a pure contract, two for a
    check that tolerates one in three (none tolerated under three samples)."""
    k = max(1, int(k))
    none = (1 - q) ** k
    if cls == "sigma" or k < 3:
        return 1 - none
    return 1 - none - k * q * (1 - q) ** (k - 1)


def family_risk(probabilities: Iterable[float]) -> float:
    survive = 1.0
    for p in probabilities:
        survive *= 1 - p
    return 1 - survive


# ------------------------------------------------------------------ fold


def _ref_ok(ref: str) -> bool:
    return any(fnmatch.fnmatchcase(ref or "", pattern) for pattern in REFS)


def _read_records(folders: list[Path]) -> tuple[list[dict], list[dict]]:
    records, ignored = [], []
    for folder in folders:
        for path in sorted(Path(folder).rglob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                ignored.append({"file": path.name, "why": f"{path.name}: unreadable: {exc}"})
                continue
            name = f"{path.name} (run {record.get('run_id') if isinstance(record, dict) else '?'})"
            if not isinstance(record, dict) or record.get("schema") != SCHEMA:
                ignored.append(
                    {"file": path.name, "why": f"{name}: not a record (schema {SCHEMA})"}
                )
            elif record.get("kind") not in KINDS:
                ignored.append({"file": path.name, "why": f"{name}: kind {record.get('kind')!r}"})
            elif record.get("leg") not in LEGS:
                ignored.append({"file": path.name, "why": f"{name}: leg {record.get('leg')!r}"})
            elif not _ref_ok(record.get("ref")):
                ignored.append({"file": path.name, "why": f"{name}: ran on {record.get('ref')}"})
            elif record.get("not_run") and not record.get("triplets"):
                ignored.append(
                    {"file": path.name, "why": f"{name}: did not run: {record['not_run']}"}
                )
            elif record.get("restricted"):
                ignored.append({"file": path.name, "why": f"{name}: a restricted status"})
            else:
                records.append(record)
    # A re-run attempt replaces the first: one record per (leg, run).
    latest: dict[tuple, dict] = {}
    for record in records:
        key = (record["leg"], str(record.get("run_id")))
        if key not in latest or int(record.get("run_attempt") or 1) > int(
            latest[key].get("run_attempt") or 1
        ):
            latest[key] = record
    return list(latest.values()), ignored


def _armed(ledger: dict) -> set[tuple]:
    keys = ("leg", "model", "scenario", "step", "check")
    return {
        tuple(t.get(k) for k in keys)
        for t in ledger.get("triplets") or []
        if isinstance(t, dict) and t.get("gate") is True
    }


def _fold_leg(leg, records, window, armed, pins, scenarios) -> dict:
    newest = sorted(records, key=lambda r: str(r.get("created")), reverse=True)
    # A run whose leg recorded no verdict (it never got to play) takes no
    # place in the window, but within the window's span it is a crash: at a
    # tag, an armed gate that does not run is red.
    chosen = [r for r in newest if r.get("triplets")][:window]
    since = str(chosen[-1].get("created")) if len(chosen) >= window else ""
    crashed = sorted(
        (r for r in newest if not r.get("triplets") and str(r.get("created")) >= since),
        key=lambda r: (str(r.get("created")), str(r.get("run_id"))),
    )
    stats: dict[tuple, dict] = {}
    for record in chosen:
        for entry in record.get("triplets") or []:
            key = (
                leg,
                entry.get("model"),
                entry.get("scenario"),
                entry.get("step"),
                entry.get("check"),
            )
            cell = stats.setdefault(
                key,
                {
                    "runs": set(),
                    "stale": set(),
                    "verdicts": {"pass": 0, "fail": 0, "not_measured": 0},
                    "measured": 0,
                    "failures": 0,
                    "paraphrases": {},
                    "class": entry.get("class"),
                },
            )
            current = pins.get(entry.get("model")) == (record.get("models") or {}).get(
                entry.get("model")
            ) and scenarios.get(entry.get("scenario"), {}).get("hash") == (
                record.get("scenarios") or {}
            ).get(entry.get("scenario"))
            run = str(record.get("run_id"))
            if not current:
                cell["stale"].add(run)
                continue
            cell["runs"].add(run)
            cell["class"] = entry.get("class") or cell["class"]
            status = entry.get("status")
            cell["verdicts"][status if status in cell["verdicts"] else "not_measured"] += 1
            cell["measured"] += int(entry.get("measured") or 0)
            cell["failures"] += int(entry.get("failures") or 0)
            for question, counts in (entry.get("paraphrases") or {}).items():
                total = cell["paraphrases"].setdefault(question, {"measured": 0, "failed": 0})
                total["measured"] += int(counts.get("measured") or 0)
                total["failed"] += int(counts.get("failed") or 0)

    triplets, candidates, disarm = [], [], []
    crash_reason = (
        f"crashed: {len(crashed)} runs of the window recorded no verdict"
        " (an armed gate that does not run is red)"
        if crashed
        else ""
    )
    for key in sorted(stats, key=lambda k: tuple(str(x) for x in k)):
        cell = stats[key]
        _, model, scenario_id, step_label, check = key
        scenario = scenarios.get(scenario_id) or {}
        samples = int(scenario.get("samples") or 1)
        step = _steps(scenario.get("object") or {}).get(step_label) or {}
        questions = _questions(step)
        runs, measured, failures = len(cell["runs"]), cell["measured"], cell["failures"]
        cls = cell["class"]
        missing = [q for q in questions if not cell["paraphrases"].get(q, {}).get("measured")]
        q = upper_failure_rate(failures, measured)
        p = verdict_failure(cls, q, samples)
        why = []
        if runs < MIN_RUNS:
            why.append(f"{runs} runs of the {MIN_RUNS} needed")
        if cell["verdicts"]["fail"]:
            why.append(f"{cell['verdicts']['fail']} failing verdicts")
        if cell["verdicts"]["not_measured"]:
            why.append(f"{cell['verdicts']['not_measured']} not_measured verdicts")
        if failures:
            why.append(f"{failures} failing samples")
        if missing:
            why.append(f"paraphrases never measured: {missing}")
        if cls == "kappa" and measured < MIN_RUNS * samples:
            why.append(f"{measured} samples measured of the {MIN_RUNS * samples} a capacity needs")
        is_armed = key in armed
        entry = {
            "model": model,
            "scenario": scenario_id,
            "step": step_label,
            "check": check,
            "class": cls,
            "runs": runs,
            "stale_runs": len(cell["stale"] - cell["runs"]),
            "verdicts": cell["verdicts"],
            "measured": measured,
            "failures": failures,
            "paraphrases_measured": len(cell["paraphrases"]),
            "rate": (measured - failures) / measured if measured else None,
            "q_upper": q,
            "p_verdict": p,
            "armed": is_armed,
            "armable": not why,
            "why": "; ".join(why) or "armable",
        }
        triplets.append(entry)
        triplet = {
            "leg": leg,
            "model": model,
            "scenario": scenario_id,
            "step": step_label,
            "check": check,
        }
        if entry["armable"] and not is_armed:
            candidates.append({**triplet, "gate": True})
        if is_armed:
            reasons = [crash_reason] if crash_reason else []
            if cell["verdicts"]["fail"]:
                reasons.append(f"fail: {cell['verdicts']['fail']} failing verdicts")
            if cell["verdicts"]["not_measured"]:
                reasons.append(f"not_measured: {cell['verdicts']['not_measured']} verdicts")
            if cls == "kappa" and measured and entry["rate"] < KAPPA_MIN_RATE:
                reasons.append(f"rate: {entry['rate']:.3f} under {KAPPA_MIN_RATE}")
            if reasons:
                disarm.append({**triplet, "why": "; ".join(reasons)})

    def risks(selected):
        return {
            "sigma": family_risk(t["p_verdict"] for t in selected if t["class"] in SIGMA_CLASSES),
            "kappa": family_risk(t["p_verdict"] for t in selected if t["class"] == "kappa"),
        }

    armed_rows = [t for t in triplets if t["armed"]]
    proposed = [t for t in triplets if t["armed"] or t["armable"]]
    risk = {"armed": risks(armed_rows), "proposed": risks(proposed)}
    kappa_gates = sum(1 for t in proposed if t["class"] == "kappa")
    unobserved = [
        {"model": k[1], "scenario": k[2], "step": k[3], "check": k[4]}
        for k in sorted(armed, key=lambda k: tuple(str(x) for x in k))
        if k[0] == leg and k not in stats
    ]
    if crash_reason:
        disarm += [{"leg": leg, **u, "why": crash_reason} for u in unobserved]
    return {
        "crashed_runs": [str(r.get("run_id")) for r in crashed],
        "records": [
            {
                "run_id": str(r.get("run_id")),
                "run_attempt": r.get("run_attempt"),
                "kind": r.get("kind"),
                "created": r.get("created"),
                "commit": r.get("commit"),
                "status": r.get("status"),
            }
            for r in chosen
        ],
        "triplets": triplets,
        "candidates": candidates,
        "disarm": disarm,
        "armed_unobserved": unobserved,
        "risk": risk,
        "sigma_over_budget": risk["proposed"]["sigma"] > SIGMA_RISK_BUDGET,
        "kappa_gates": kappa_gates,
        "kappa_over_cap": kappa_gates > KAPPA_CAP,
    }


def fold_records(folders, ledger, models, scenarios, window, ledger_commit=None) -> dict:
    records, ignored = _read_records(folders)
    armed = _armed(ledger)
    pins = {m["key"]: model_pin(m) for m in models}
    by_id = {
        s["id"]: {"hash": scenario_hash(s), "samples": s.get("samples"), "object": s}
        for s in scenarios
    }
    return {
        "schema": SCHEMA,
        "window": window,
        "min_runs": MIN_RUNS,
        "ledger_commit": ledger_commit,
        "ignored": ignored,
        "legs": {
            leg: _fold_leg(leg, [r for r in records if r["leg"] == leg], window, armed, pins, by_id)
            for leg in LEGS
        },
    }


def _summary(result: dict) -> str:
    lines = [
        f"### N1 calibration fold (window: the last {result['window']} calibration and tag runs)",
        "",
    ]
    if result.get("ledger_commit"):
        lines.append(f"Ledger: main @ {str(result['ledger_commit'])[:12]}.")
    for leg, data in result["legs"].items():
        lines += ["", f"#### {leg}", ""]
        if not data["records"]:
            lines.append("no calibration run in the window.")
            continue
        risk = data["risk"]
        lines.append(
            f"{len(data['records'])} runs; {len(data['candidates'])} armable not armed;"
            f" {len(data['disarm'])} to disarm; {data['kappa_gates']} capacity gates"
            f" (at most {KAPPA_CAP})."
        )
        lines.append(
            f"Family risk per tag, armed: contracts {risk['armed']['sigma']:.2%},"
            f" capacities {risk['armed']['kappa']:.2%}; with the candidates: contracts"
            f" {risk['proposed']['sigma']:.2%}, capacities {risk['proposed']['kappa']:.2%}"
            f" (contract budget: 2 % per leg"
            + (", exceeded" if data["sigma_over_budget"] else "")
            + ")."
        )
        if data["disarm"]:
            lines += ["", "To disarm:"]
            lines += [
                f"- {d['model']} {d['scenario']}:{d['step']}:{d['check']} ({d['why']})"
                for d in data["disarm"]
            ]
        if data["crashed_runs"]:
            lines += [
                "",
                f"Crashed in the window (no verdict recorded): runs {', '.join(data['crashed_runs'])}.",
            ]
        if data["armed_unobserved"]:
            lines += ["", "Armed but not observed in the window (no run produced them):"]
            lines += [
                f"- {u['model']} {u['scenario']}:{u['step']}:{u['check']}"
                for u in data["armed_unobserved"]
            ]
        if data["candidates"]:
            lines += ["", "Armable:"]
            lines += [
                f"- {c['model']} {c['scenario']}:{c['step']}:{c['check']}"
                for c in data["candidates"][:50]
            ]
            if len(data["candidates"]) > 50:
                lines.append(f"- ... and {len(data['candidates']) - 50} more (the artifact)")
    if result["ignored"]:
        lines += ["", f"{len(result['ignored'])} records ignored:"]
        lines += [f"- {item['why']}" for item in result["ignored"][:20]]
    return "\n".join(lines) + "\n"


def cmd_fold(args) -> int:
    try:
        ledger = json.loads(Path(args.ledger).read_text(encoding="utf-8"))
        if not isinstance(ledger, dict) or ledger.get("schema") != 1:
            raise ValueError('a ledger is {"schema": 1, "triplets": [...]}')
        models = read_models(Path(args.models))
        scenarios = read_scenarios(Path(args.scenarios))
    except (OSError, ValueError) as exc:
        _say(f"cannot fold: {exc}")
        return INPUT_ERROR
    folders = [Path(folder) for folder in args.records]
    result = fold_records(folders, ledger, models, scenarios, args.window, args.ledger_commit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    text = _summary(result)
    print(text)
    summary = args.summary or os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text)
    return DONE


# ----------------------------------------------------------------- fetch


def api_request(url: str, token: str | None) -> urllib.request.Request:
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json"})
    if token:
        # Unredirected: the artifact download answers with a redirect to blob
        # storage, which must never receive the token.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return request


def _opener(token: str | None) -> Callable[[str], bytes]:
    def open_url(url: str) -> bytes:
        with urllib.request.urlopen(api_request(url, token), timeout=60) as response:
            return response.read()

    return open_url


# Where the calibration records come from: the runs, never what a record says
# of itself. A dispatch of this workflow on `main` (it runs `main`'s workflow
# file, so `main`'s rules decide whether it records), and the release stages
# that follow a release run (release-quality.yml, `workflow_run`: it runs
# `main`'s definition, and its run name, "Release quality <tag>", carries the
# tag its gate checked). A pull request, a fork or a dispatch on another
# branch can upload an artifact of the same name: none of them is listed.
SOURCES = (
    {
        "workflow": "quality.yml",
        "event": "workflow_dispatch",
        "branch": "main",
        "kind": "calibrate",
    },
    {
        "workflow": "release-quality.yml",
        "event": "workflow_run",
        "branch": "main",
        "kind": "tag",
        "title": "Release quality ",
    },
)
MAX_RUNS = 200  # per source: how far back the fetch looks for a full window
TAG_RE = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?")


def _title_tag(run: dict, source: dict) -> str | None:
    """The tag a release stage's run name carries, or None."""
    title = str(run.get("display_title") or "")
    prefix = source.get("title", "")
    if not title.startswith(prefix):
        return None
    tag = title[len(prefix) :]
    return tag if TAG_RE.fullmatch(tag) else None


def _selected(run: dict, source: dict, repository_id: int) -> bool:
    return (
        run.get("event") == source["event"]
        and (run.get("repository") or {}).get("id") == repository_id
        and (run.get("head_repository") or {}).get("id") == repository_id
        and fnmatch.fnmatchcase(run.get("head_branch") or "", source["branch"])
        and ("title" not in source or _title_tag(run, source) is not None)
    )


def select_runs(runs: Iterable[dict], source: dict, repository_id: int) -> list[dict]:
    """The runs of a source a record may come from: its event, this
    repository's own code, its branch (`main`) or tag (`v*`)."""
    return [run for run in runs if _selected(run, source, repository_id)]


def stamp(record: dict, run: dict, source: dict, leg: str) -> dict:
    """The record as its run says: the run, the attempt, the commit, the ref,
    the time and the kind come from the Actions API, whatever it claims."""
    branch = run.get("head_branch") or ""
    tag = _title_tag(run, source) if "title" in source else None
    ref = f"refs/tags/{tag}" if tag else f"refs/heads/{branch}"
    return {
        **record,
        "kind": source["kind"],
        "leg": leg,
        "run_id": str(run["id"]),
        "run_attempt": int(run.get("run_attempt") or 1),
        "commit": run.get("head_sha"),
        "ref": ref,
        "created": run.get("created_at"),
    }


def extract_record(data: bytes, leg: str) -> bytes | None:
    """The record a `n1-calibration-<leg>` artifact holds: only the member of
    that exact name, at the archive's top."""
    wanted = f"n1-calibration-{leg}.json"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in archive.namelist():
            if name == wanted:
                return archive.read(name)
    return None


def _runs(repo: str, source: dict, open_url, api: str) -> Iterable[dict]:
    """The source's runs, newest first, page by page, at most MAX_RUNS."""
    seen = 0
    for page in range(1, MAX_RUNS // PER_PAGE + 1):
        url = (
            f"{api}/repos/{repo}/actions/workflows/{source['workflow']}/runs"
            f"?event={source['event']}&per_page={PER_PAGE}&page={page}"
        )
        runs = json.loads(open_url(url)).get("workflow_runs") or []
        for run in runs:
            seen += 1
            yield run
        if len(runs) < PER_PAGE or seen >= MAX_RUNS:
            return


def fetch(repo, repository_id, legs, limit, out, open_url=None, api=API_URL) -> dict:
    """Download, per leg and per source, the newest records until `limit` of
    them are usable (they hold verdicts); a record without any (a leg that
    crashed, or one that did not run and says ``not_run``) is written too, for
    the fold, but fills no place. Returns, per leg, the usable, the crashed and
    the not-run records written."""
    open_url = open_url or _opener(os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    counts = {leg: {"usable": 0, "crashed": 0, "not_run": 0} for leg in legs}
    for source in SOURCES:
        usable = {leg: 0 for leg in legs}
        try:
            for run in _runs(repo, source, open_url, api):
                pending = [leg for leg in legs if usable[leg] < limit]
                if not pending:
                    break
                if not _selected(run, source, repository_id):
                    continue
                listing = (
                    json.loads(
                        open_url(
                            f"{api}/repos/{repo}/actions/runs/{run['id']}/artifacts?per_page=100"
                        )
                    ).get("artifacts")
                    or []
                )
                names = {a.get("name"): a for a in listing if not a.get("expired")}
                for leg in pending:
                    artifact = names.get(f"n1-calibration-{leg}")
                    if artifact is None:
                        continue  # not a calibration run, or the leg did not run
                    zipped = open_url(f"{api}/repos/{repo}/actions/artifacts/{artifact['id']}/zip")
                    data = extract_record(zipped, leg)
                    try:
                        record = json.loads(data) if data is not None else None
                    except ValueError:
                        record = None
                    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
                        _say(f"run {run['id']}: no readable record of {leg}")
                        continue
                    record = stamp(record, run, source, leg)
                    (out / f"{run['id']}-{leg}.json").write_text(
                        json.dumps(record, ensure_ascii=False), encoding="utf-8"
                    )
                    if record.get("triplets") and not record.get("restricted"):
                        usable[leg] += 1
                        counts[leg]["usable"] += 1
                    elif record.get("not_run") and not record.get("triplets"):
                        counts[leg]["not_run"] += 1
                    else:
                        counts[leg]["crashed"] += 1
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise
            _say(f"{source['workflow']}: no such workflow, no record from it")
    return counts


def cmd_fetch(args) -> int:
    api = os.environ.get("GITHUB_API_URL", API_URL)
    try:
        counts = fetch(args.repo, args.repository_id, args.leg, args.limit, args.out, api=api)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print(
            f"::warning title=N1 calibration::the calibration records could not be fetched: {exc}"
        )
        return 1
    for leg, count in counts.items():
        print(
            f"{leg}: {count['usable']} usable records, {count['crashed']} without a verdict,"
            f" {count['not_run']} not run"
        )
    return DONE


# ------------------------------------------------------------------ main


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fold_calibration.py")
    commands = parser.add_subparsers(dest="command", required=True)

    record = commands.add_parser("record", help="a calibration run's record of one leg")
    record.add_argument("--session", required=True)
    record.add_argument("--status", required=True)
    record.add_argument("--leg", required=True, choices=LEGS)
    record.add_argument("--kind", required=True)
    record.add_argument("--models", required=True)
    record.add_argument("--scenarios", required=True)
    record.add_argument("--out", required=True)
    record.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", ""))
    record.add_argument("--run-attempt", default=os.environ.get("GITHUB_RUN_ATTEMPT", "1"))
    record.add_argument("--commit", default=os.environ.get("GITHUB_SHA", ""))
    record.add_argument("--ref", default=os.environ.get("GITHUB_REF", ""))
    record.add_argument("--created", default="")
    record.add_argument("--not-run", default="", help="why the leg had nothing to play")
    record.set_defaults(handler=cmd_record)

    fetch_ = commands.add_parser("fetch", help="the records of earlier runs")
    fetch_.add_argument("--repo", required=True)
    fetch_.add_argument("--leg", required=True, action="append", choices=LEGS)
    fetch_.add_argument(
        "--repository-id",
        type=int,
        default=int(os.environ.get("GITHUB_REPOSITORY_ID") or 0),
        help="the repository's numeric id (default: $GITHUB_REPOSITORY_ID)",
    )
    fetch_.add_argument("--limit", type=int, default=WINDOW)
    fetch_.add_argument("--out", required=True)
    fetch_.set_defaults(handler=cmd_fetch)

    fold = commands.add_parser("fold", help="fold the last runs into what may be armed")
    fold.add_argument("--records", required=True, nargs="+")
    fold.add_argument("--ledger", required=True)
    fold.add_argument("--models", required=True)
    fold.add_argument("--scenarios", required=True)
    fold.add_argument("--out", required=True)
    fold.add_argument("--window", type=int, default=WINDOW)
    fold.add_argument("--ledger-commit")
    fold.add_argument("--summary")
    fold.set_defaults(handler=cmd_fold)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return INPUT_ERROR if exc.code else DONE
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
