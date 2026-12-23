"""Run scenarios through a session, apply their checks, aggregate the samples.

Per scenario: one cold start (no model child running), then `samples`
conversations, each with its own paraphrase of every step. Each step's checks
give one outcome per sample; the outcomes of a (step, check) pair aggregate
into one verdict by the check's class:

- `sigma`: fails as soon as one measured sample fails;
- `sigma_capacity`: fails beyond one failing sample in three measured; a single
  failing sample is quoted verbatim under `attention`; and a paraphrase that
  fails twice in the run fails every verdict it failed in, across scenarios;
- `kappa`: passes with at least two measured passes and at most one failing
  sample in three measured; a single measured pass and no failure is
  `not_measured`;
- `alert`: never fails. A measured sample that failed raises an alert: the
  verdict's status is `alert` and its `alerts` say why (G1); otherwise it
  passes.

`not_measured` samples are left out of the count. A verdict with no measured
sample fails for the sigma classes (the scenario never exercised a contract it
declares) and is `not_measured` for `kappa` and `alert`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Any

from .actions import ACTIONS
from .checks import (
    ALERT,
    CHECKS,
    FAIL,
    KAPPA,
    NOT_MEASURED,
    PASS,
    SIGMA,
    SIGMA_CAPACITY,
    Outcome,
    check_class,
    run_check,
)
from .context import CheckContext, RunContext
from .report import ALERT_STATUS, build_result
from .scenario import CheckSpec, Scenario, question_for, skip_reason
from .session_api import Session, SessionAborted, SessionError, SessionInfra
from .turn import Turn

KAPPA_MIN_PASSES = 2
# The detail of an outcome whose positive control did not pass (a Κ
# condition): the check was never exercised in that sample.
CONTROL_MISSED = "positive control"
INFRA_PREFIX = "infra: "


def _evaluate(
    spec: CheckSpec, turn: Turn, ctx: CheckContext, by_label: dict[str, dict[str, str]]
) -> Outcome:
    if spec.control is not None:
        label, check_id = spec.control
        status = by_label.get(label, {}).get(check_id)
        if status != PASS:
            return Outcome(
                NOT_MEASURED, f"{CONTROL_MISSED} {label}:{check_id} did not pass ({status})"
            )
    return run_check(spec.id, turn, spec.params, ctx)


def _outcome_dict(check_id: str, cls: str, outcome: Outcome) -> dict[str, Any]:
    return {
        "check": check_id,
        "class": cls,
        "status": outcome.status,
        "detail": outcome.detail,
        "alerts": list(outcome.alerts),
    }


def _run_sample(
    scenario: Scenario,
    index: int,
    session: Session,
    run: RunContext,
    first_load: bool,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> tuple[dict[str, Any], bool]:
    steps: list[dict[str, Any]] = []
    by_label: dict[str, dict[str, str]] = {}
    broken: str | None = None
    try:
        conversation = session.open_conversation(dict(scenario.setup))
    except SessionError as exc:
        conversation, broken = None, f"could not open a conversation: {exc}"
        first_load = False
    for step_number, step in enumerate(scenario.steps):
        question = question_for(step, index)
        record: dict[str, Any] = {"label": step.label, "question": question}
        if broken is not None:
            # The step that hit the failure fails; the ones after it never ran.
            failing = step_number == 0 and conversation is None
            status = FAIL if failing else NOT_MEASURED
            why = f"session error: {broken}" if failing else "an earlier step of the sample failed"
            if failing:
                record["session_error"] = broken
            outcomes = [Outcome(status, why) for _ in step.checks]
        else:
            try:
                turn = ACTIONS[step.do](
                    session,
                    conversation,
                    step,
                    question,
                    clock=clock,
                    sleep=sleep,
                    first_load=first_load,
                )
            except SessionAborted:
                raise  # the run ends: _run_scenario and run_scenarios record it
            except SessionInfra as exc:
                # A model the network kept out of the session: this step is
                # not measured, and says why; the sample goes on.
                record["session_infra"] = str(exc)
                outcomes = [Outcome(NOT_MEASURED, f"{INFRA_PREFIX}{exc}") for _ in step.checks]
            except SessionError as exc:
                broken = str(exc)
                record["session_error"] = broken
                outcomes = [Outcome(FAIL, f"session error: {broken}") for _ in step.checks]
            else:
                record["turn"] = turn.summary()
                record["measures"] = dict(turn.measures)
                ctx = CheckContext(
                    model=run.model,
                    step_lang=step.lang,
                    known_events=run.known_events,
                    duration_median_s=run.duration_medians.get((scenario.id, step.label)),
                    leg=run.leg,
                    golden=run.goldens.get((scenario.id, step.label)),
                )
                outcomes = [_evaluate(spec, turn, ctx, by_label) for spec in step.checks]
            first_load = False
        record["outcomes"] = [
            _outcome_dict(spec.id, check_class(spec.id, run.model), outcome)
            for spec, outcome in zip(step.checks, outcomes)
        ]
        by_label[step.label] = {o["check"]: o["status"] for o in record["outcomes"]}
        steps.append(record)
    return {"index": index, "steps": steps}, first_load


def _is_infra(outcome: dict[str, Any]) -> bool:
    return outcome["status"] == NOT_MEASURED and outcome["detail"].startswith(INFRA_PREFIX)


def _verdict(step_number: int, label: str, check_id: str, samples: list[dict]) -> dict[str, Any]:
    rows = []
    for sample in samples:
        step = sample["steps"][step_number]
        (outcome,) = [o for o in step["outcomes"] if o["check"] == check_id]
        rows.append((sample["index"], step, outcome))
    cls = rows[0][2]["class"]
    measured = [r for r in rows if r[2]["status"] != NOT_MEASURED]
    failed = [r for r in measured if r[2]["status"] == FAIL]
    infra = [r[2]["detail"][len(INFRA_PREFIX) :] for r in rows if _is_infra(r[2])]
    unmet = all(_is_infra(r[2]) or r[2]["detail"].startswith(CONTROL_MISSED) for r in rows)
    if not measured:
        # A sigma contract the scenario never exercised is a failure, not an
        # absence; unless its occasion is a capacity that never showed (a
        # positive control missed, a conditional contract such as O10) or the
        # infrastructure kept the step out.
        excused = cls in (KAPPA, ALERT) or CHECKS[check_id].conditional or unmet
        status = NOT_MEASURED if excused else FAIL
    elif cls == ALERT:
        status = ALERT_STATUS if failed else PASS
    elif cls == SIGMA:
        status = FAIL if failed else PASS
    elif len(failed) > len(measured) // 3:  # at most one failing sample in three
        status = FAIL
    elif cls == KAPPA and len(measured) - len(failed) < KAPPA_MIN_PASSES:
        # One passing sample shows a capacity once, not two times in three.
        status = NOT_MEASURED
    else:
        status = PASS
    if not measured:
        detail = rows[0][2]["detail"]
    elif failed:
        detail = f"{len(measured) - len(failed)}/{len(measured)} passed; {failed[0][2]['detail']}"
    else:
        detail = f"{len(measured)}/{len(measured)} passed"
    verdict = {
        "step": label,
        "check": check_id,
        "class": cls,
        "status": status,
        "detail": detail,
        "samples": len(rows),
        "measured": len(measured),
        "failures": len(failed),
        "failed_samples": [
            {"sample": i, "question": step["question"], "detail": o["detail"]}
            for i, step, o in failed
        ],
        "attention": [],
        "alerts": [o["detail"] for _, _, o in failed] if cls == ALERT else [],
    }
    if infra and not measured:
        verdict["infra"] = infra[0]
    if cls == SIGMA_CAPACITY and status == PASS:
        verdict["attention"] = [
            {
                "sample": i,
                "question": step["question"],
                "answer": step.get("turn", {}).get("answer"),
                "detail": o["detail"],
            }
            for i, step, o in failed
        ]
    return verdict


class _Aborted(Exception):
    def __init__(self, entry: dict[str, Any], detail: str):
        super().__init__(detail)
        self.entry = entry
        self.detail = detail


def _failed_start(scenario: Scenario, run: RunContext, error: str) -> dict[str, Any]:
    """A scenario whose cold start failed: no sample ran, every verdict fails."""
    verdicts = [
        {
            "step": step.label,
            "check": spec.id,
            "class": check_class(spec.id, run.model),
            "status": FAIL,
            "detail": f"session error before the first sample: {error}",
            "samples": 0,
            "measured": 0,
            "failures": 0,
            "failed_samples": [],
            "attention": [],
            "alerts": [],
        }
        for step in scenario.steps
        for spec in step.checks
    ]
    return {
        "id": scenario.id,
        "source": scenario.source,
        "covers": list(scenario.covers),
        "session_error": error,
        "samples": [],
        "verdicts": verdicts,
    }


def _run_scenario(scenario, session, run, clock, sleep) -> dict[str, Any]:
    try:
        session.cold_start()
    except SessionError as exc:
        return _failed_start(scenario, run, str(exc))
    first_load = True
    samples = []
    for index in range(scenario.samples):
        try:
            sample, first_load = _run_sample(
                scenario, index, session, run, first_load, clock, sleep
            )
        except SessionAborted as exc:
            raise _Aborted(_failed_start(scenario, run, f"run aborted: {exc}"), str(exc)) from exc
        samples.append(sample)
    verdicts = [
        _verdict(number, step.label, spec.id, samples)
        for number, step in enumerate(scenario.steps)
        for spec in step.checks
    ]
    return {
        "id": scenario.id,
        "source": scenario.source,
        "covers": list(scenario.covers),
        "samples": samples,
        "verdicts": verdicts,
    }


def _apply_paraphrase_rule(entries: list[dict[str, Any]]) -> None:
    """A `sigma_capacity` check may fail a given paraphrase once per run, not twice."""
    seen: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in entries:
        for verdict in entry.get("verdicts", []):
            if verdict["class"] != SIGMA_CAPACITY:
                continue
            for failure in verdict["failed_samples"]:
                seen.setdefault((verdict["check"], failure["question"]), []).append(verdict)
    for (check_id, question), verdicts in seen.items():
        if len(verdicts) < 2:
            continue
        for verdict in verdicts:
            verdict["status"] = FAIL
            verdict["attention"] = []
            verdict["detail"] = (
                f"{check_id} failed the paraphrase {question!r} twice in this run; "
                + verdict["detail"]
            )


def run_scenarios(
    scenarios: Iterable[Scenario],
    session: Session,
    run: RunContext,
    *,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run every scenario that applies to this run; return the result (report.py)."""
    entries: list[dict[str, Any]] = []
    aborted = None
    for scenario in scenarios:
        reason = skip_reason(scenario, run)
        if reason is not None:
            entries.append({"id": scenario.id, "source": scenario.source, "skipped": reason})
            continue
        if aborted is not None:
            entries.append(_failed_start(scenario, run, f"run aborted: {aborted}"))
            continue
        try:
            entries.append(_run_scenario(scenario, session, run, clock, sleep))
        except _Aborted as exc:
            entries.append(exc.entry)
            aborted = exc.detail
    _apply_paraphrase_rule(entries)
    result = build_result(run, entries)
    if aborted is not None:
        result["summary"]["aborted"] = aborted
    return result
