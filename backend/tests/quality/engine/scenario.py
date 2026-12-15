"""Scenario files (JSON, schema v1): loading, validation, filters, paraphrases.

A file holds one scenario object or a list of them. Every key is checked: a
typo in a scenario is an error at load, never a check silently skipped.

    {
      "schema": 1,
      "id": "n1.kb.agentic.first_tool",
      "covers": ["#352", "#707"],
      "requires": {"model_capabilities": ["tools"], "min_params_b": 1.0,
                   "app_capabilities": []},
      "profile": "default",
      "legs": ["ubuntu-cpu", "windows-cpu", "macos-mlx"],
      "setup": {"kb": "nimbus_contract"},
      "samples": 3,
      "steps": [
        {"do": "ask", "label": "notice", "lang": "fr",
         "paraphrases": ["...", "...", "..."],
         "checks": ["@structural",
                    {"id": "O1", "first_tool": "search_knowledge_base"},
                    {"id": "O2", "facts_any": ["90 jours"]}]},
        {"do": "ask", "question": "...",
         "checks": [{"id": "O2", "facts_any": ["..."], "control": "notice:O2"}]}
      ]
    }
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .actions import ACTION_SPECS, ACTIONS
from .checks import CHECKS, GROUPS, KAPPA, LEG_ENGINES, CheckParamError, validate_params
from .context import RunContext
from .detect import LANGUAGES

SCHEMA = 1
DEFAULT_PROFILE = "default"
_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_ISSUE = re.compile(r"^#\d+$")
_TOP_KEYS = {"schema", "id", "covers", "requires", "profile", "legs", "setup", "samples", "steps"}
_REQUIRES_KEYS = {
    "model_capabilities",
    "without_model_capabilities",
    "models",
    "min_params_b",
    "app_capabilities",
}
_STEP_KEYS = {"do", "label", "lang", "question", "paraphrases", "payload", "args", "checks"}
_ENGINE_PAYLOAD_KEYS = {"question", "client_turn_id"}
# The declared vocabularies: a value outside them is a typo, refused at load.
# A new leg or profile is declared here with the session and the workflow that
# provide it.
MODEL_CAPABILITIES = frozenset({"tools", "vision", "thinking"})
LEGS = frozenset(LEG_ENGINES)
# A profile is the backend's environment: the session restarts the backend on
# the same data root with these variables added (tests/quality/session/).
PROFILE_ENV: dict[str, dict[str, str]] = {
    "default": {},
    "ctx4096": {"ERUDI_CTX": "4096"},
    "kb_systematic": {"ERUDI_KB_AGENTIC": "0"},
    # Web search goes nowhere; the local servers and the hub stay reachable.
    "web_offline": {
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "HTTP_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "127.0.0.1,localhost,huggingface.co,hf.co,.hf.co,.huggingface.co",
    },
}
PROFILES = frozenset(PROFILE_ENV)
KAPPA_MIN_SAMPLES = 3  # a capacity is judged two times in three


class ScenarioError(ValueError):
    """A scenario file that does not follow schema v1."""


@dataclass(frozen=True)
class CheckSpec:
    id: str
    params: dict[str, Any]
    control: tuple[str, str] | None = None  # (step label, check id) that must have passed


@dataclass(frozen=True)
class Step:
    label: str
    do: str
    lang: str | None
    question: str | None
    paraphrases: tuple[str, ...]
    payload: dict[str, Any]
    checks: tuple[CheckSpec, ...]
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Scenario:
    id: str
    covers: tuple[str, ...]
    model_capabilities: frozenset[str]
    min_params_b: float
    app_capabilities: frozenset[str]
    profile: str
    legs: frozenset[str] | None
    setup: dict[str, Any]
    samples: int
    steps: tuple[Step, ...]
    source: str
    without_model_capabilities: frozenset[str] = frozenset()
    models: frozenset[str] | None = None  # the model keys it runs on; None: any


def _fail(source: str, sid: str, message: str):
    raise ScenarioError(f"{source}: {sid or '<no id>'}: {message}")


def _strings(value: Any, what: str, fail) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        fail(f"{what} must be a list of non-empty strings")
    return list(value)


def _load_checks(raw: Any, step_label: str, lang: str | None, earlier: dict, fail) -> tuple:
    if not isinstance(raw, list) or not raw:
        fail(f"step {step_label}: checks must be a non-empty list")
    specs: list[CheckSpec] = []
    for entry in raw:
        if isinstance(entry, str) and entry.startswith("@"):
            if entry not in GROUPS:
                fail(f"step {step_label}: unknown check group {entry}")
            specs.extend(CheckSpec(cid, {}) for cid in GROUPS[entry])
            continue
        if isinstance(entry, str):
            entry = {"id": entry}
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            fail(f"step {step_label}: a check is a name or an object with an id")
        params = {k: v for k, v in entry.items() if k not in ("id", "control")}
        cid = entry["id"]
        try:
            validate_params(cid, params)
        except CheckParamError as exc:
            fail(f"step {step_label}: {exc}")
        if cid == "R7" and not (params.get("lang") or lang):
            fail(f"step {step_label}: R7 needs a lang on the step or the check")
        control = None
        if "control" in entry:
            ref = entry["control"]
            label, _, ref_id = ref.partition(":") if isinstance(ref, str) else ("", "", "")
            if label not in earlier:
                fail(f"step {step_label}: control {ref!r} must name a check of an earlier step")
            if ref_id not in earlier[label]:
                fail(f"step {step_label}: control {ref!r}: step {label} has no check {ref_id}")
            control = (label, ref_id)
        specs.append(CheckSpec(cid, params, control))
    ids = [spec.id for spec in specs]
    twice = sorted({cid for cid in ids if ids.count(cid) > 1})
    if twice:
        fail(f"step {step_label}: checks {twice} are listed twice")
    return tuple(specs)


def _load_step(raw: Any, index: int, labels: dict, fail) -> Step:
    if not isinstance(raw, dict):
        fail(f"step {index} must be an object")
    unknown = set(raw) - _STEP_KEYS
    if unknown:
        fail(f"step {index}: unknown keys {sorted(unknown)}")
    label = raw.get("label", f"s{index}")
    if not isinstance(label, str) or not _ID.match(label) or label in labels:
        fail(f"step {index}: label {label!r} must be a unique lowercase name")
    do = raw.get("do")
    if do not in ACTIONS:
        fail(f"step {label}: unknown action {do!r}")
    spec = ACTION_SPECS[do]
    has_question, has_paraphrases = "question" in raw, "paraphrases" in raw
    if spec.question == "none":
        if has_question or has_paraphrases:
            fail(f"step {label}: {do} takes no question nor paraphrases")
    elif has_question == has_paraphrases:
        fail(f"step {label}: give a question or paraphrases, not both and not neither")
    question = raw.get("question")
    if has_question and not (isinstance(question, str) and question.strip()):
        fail(f"step {label}: question must be a non-empty string")
    paraphrases = (
        tuple(_strings(raw["paraphrases"], f"step {label}: paraphrases", fail))
        if has_paraphrases
        else ()
    )
    if has_paraphrases and not paraphrases:
        fail(f"step {label}: paraphrases must not be empty")
    lang = raw.get("lang")
    if lang is not None and lang not in LANGUAGES:
        fail(f"step {label}: lang {lang!r} is not one of {sorted(LANGUAGES)}")
    payload = raw.get("payload", {})
    if not isinstance(payload, dict) or set(payload) & _ENGINE_PAYLOAD_KEYS:
        fail(f"step {label}: payload must be an object without {sorted(_ENGINE_PAYLOAD_KEYS)}")
    args = raw.get("args", {})
    if not isinstance(args, dict):
        fail(f"step {label}: args must be an object")
    unknown_args = set(args) - set(spec.args)
    if unknown_args:
        fail(f"step {label}: {do} takes no args {sorted(unknown_args)}")
    for name in sorted(spec.required_args - set(args)):
        fail(f"step {label}: {do} needs args.{name}")
    for name, value in args.items():
        accepts, expected = spec.args[name]
        if not accepts(value):
            fail(f"step {label}: args.{name} {value!r} must be {expected}")
    checks = _load_checks(raw.get("checks"), label, lang, labels, fail)
    labels[label] = {check.id for check in checks}
    return Step(label, do, lang, question, paraphrases, dict(payload), checks, dict(args))


def load_scenario(data: Any, source: str = "<inline>") -> Scenario:
    """Validate one scenario object and return it; ScenarioError names the fault."""
    sid = data.get("id", "") if isinstance(data, dict) else ""

    def fail(message: str):
        _fail(source, sid if isinstance(sid, str) else "", message)

    if not isinstance(data, dict):
        fail("a scenario is a JSON object")
    unknown = set(data) - _TOP_KEYS
    if unknown:
        fail(f"unknown keys {sorted(unknown)}")
    if data.get("schema") != SCHEMA:
        fail(f"schema must be {SCHEMA}")
    if not isinstance(sid, str) or not _ID.match(sid):
        fail(f"id {sid!r} must be a lowercase dotted name")
    covers = _strings(data.get("covers", []), "covers", fail) if data.get("covers") else []
    if not all(_ISSUE.match(c) for c in covers):
        fail("covers lists issues as '#<number>'")
    requires = data.get("requires", {})
    if not isinstance(requires, dict):
        fail("requires must be an object")
    if set(requires) - _REQUIRES_KEYS:
        fail(f"requires: unknown keys {sorted(set(requires) - _REQUIRES_KEYS)}")
    model_caps = requires.get("model_capabilities", [])
    without_caps = requires.get("without_model_capabilities", [])
    app_caps = requires.get("app_capabilities", [])
    for name, caps in (
        ("model_capabilities", model_caps),
        ("without_model_capabilities", without_caps),
        ("app_capabilities", app_caps),
    ):
        if caps:
            _strings(caps, f"requires.{name}", fail)
        elif caps != []:
            fail(f"requires.{name} must be a list")
    for name, caps in (
        ("model_capabilities", model_caps),
        ("without_model_capabilities", without_caps),
    ):
        unknown_caps = set(caps) - MODEL_CAPABILITIES
        if unknown_caps:
            fail(f"requires.{name}: {sorted(unknown_caps)} not in {sorted(MODEL_CAPABILITIES)}")
    if set(model_caps) & set(without_caps):
        fail(f"requires: {sorted(set(model_caps) & set(without_caps))} both required and excluded")
    models = requires.get("models")
    if models is not None:
        models = _strings(models, "requires.models", fail)
        if not models or not all(_ID.match(m) for m in models):
            fail("requires.models lists model keys (lowercase names)")
    min_params = requires.get("min_params_b", 0.0)
    if isinstance(min_params, bool) or not isinstance(min_params, (int, float)) or min_params < 0:
        fail("requires.min_params_b must be a number of billions of parameters")
    profile = data.get("profile", DEFAULT_PROFILE)
    if profile not in PROFILES:
        fail(f"profile {profile!r} is not one of {sorted(PROFILES)}")
    legs = data.get("legs")
    if legs is not None:
        legs = frozenset(_strings(legs, "legs", fail))
        if not legs:
            fail("legs must not be empty (leave it out to run on every leg)")
        if legs - LEGS:
            fail(f"legs {sorted(legs - LEGS)} are not in {sorted(LEGS)}")
    setup = data.get("setup", {})
    if not isinstance(setup, dict):
        fail("setup must be an object")
    samples = data.get("samples", 1)
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 1:
        fail("samples must be a positive integer")
    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        fail("steps must be a non-empty list")
    labels: dict[str, set[str]] = {}
    steps = tuple(_load_step(raw, i, labels, fail) for i, raw in enumerate(raw_steps))
    kappa = sorted(
        {spec.id for step in steps for spec in step.checks if CHECKS[spec.id].cls == KAPPA}
    )
    if kappa and samples < KAPPA_MIN_SAMPLES:
        fail(f"samples must be at least {KAPPA_MIN_SAMPLES} for the capacity checks {kappa}")
    return Scenario(
        id=sid,
        covers=tuple(covers),
        model_capabilities=frozenset(model_caps),
        min_params_b=float(min_params),
        app_capabilities=frozenset(app_caps),
        profile=profile,
        legs=legs,
        setup=dict(setup),
        samples=samples,
        steps=steps,
        source=source,
        without_model_capabilities=frozenset(without_caps),
        models=frozenset(models) if models is not None else None,
    )


def load_scenarios(directory: Path | str) -> list[Scenario]:
    """Every scenario of every `*.json` file of the folder, in file order; ids are unique."""
    scenarios: list[Scenario] = []
    seen: dict[str, str] = {}
    for path in sorted(Path(directory).glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ScenarioError(f"{path.name}: not JSON ({exc})") from exc
        for entry in data if isinstance(data, list) else [data]:
            scenario = load_scenario(entry, source=path.name)
            if scenario.id in seen:
                raise ScenarioError(
                    f"{path.name}: duplicate scenario id {scenario.id} (also in {seen[scenario.id]})"
                )
            seen[scenario.id] = path.name
            scenarios.append(scenario)
    return scenarios


def skip_reason(scenario: Scenario, run: RunContext) -> str | None:
    """Why the scenario does not run in this run, or None when it does."""
    if scenario.legs is not None and run.leg not in scenario.legs:
        return f"leg {run.leg} is not one of {sorted(scenario.legs)}"
    if scenario.profile != run.profile:
        return f"profile {scenario.profile}, run under {run.profile}"
    if scenario.models is not None and run.model.id not in scenario.models:
        return f"model {run.model.id} is not one of {sorted(scenario.models)}"
    missing = scenario.model_capabilities - run.model.capabilities
    if missing:
        return f"model lacks {sorted(missing)}"
    excluded = scenario.without_model_capabilities & run.model.capabilities
    if excluded:
        return f"model has {sorted(excluded)}"
    if run.model.params_b < scenario.min_params_b:
        return f"model has {run.model.params_b:g}B parameters, below {scenario.min_params_b:g}B"
    missing_app = scenario.app_capabilities - run.app_capabilities
    if missing_app:
        return f"app lacks {sorted(missing_app)}"
    return None


def question_for(step: Step, sample: int) -> str:
    """The step's question for this sample: paraphrases rotate, one per sample;
    a gesture without a question gets ''."""
    if step.paraphrases:
        return step.paraphrases[sample % len(step.paraphrases)]
    return step.question or ""
