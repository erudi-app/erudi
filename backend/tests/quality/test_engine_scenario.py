"""Scenario files: schema v1, validation, filters and paraphrase rotation."""

import copy
import json

import pytest

from tests.quality.engine import (
    STRUCTURAL,
    ModelInfo,
    RunContext,
    ScenarioError,
    load_scenario,
    load_scenarios,
    question_for,
    skip_reason,
)

VALID = {
    "schema": 1,
    "id": "n1.kb.agentic.first_tool",
    "covers": ["#352", "#707"],
    "requires": {"model_capabilities": ["tools"], "min_params_b": 1.0, "app_capabilities": []},
    "profile": "default",
    "legs": ["ubuntu-cpu", "windows-cpu"],
    "setup": {"kb": "nimbus_contract"},
    "samples": 3,
    "steps": [
        {
            "do": "ask",
            "label": "notice",
            "lang": "fr",
            "paraphrases": [
                "Quel est le préavis de résiliation du contrat Nimbus ?",
                "Combien de jours de préavis faut-il pour résilier le contrat Nimbus ?",
                "Pour résilier le contrat Nimbus, quel délai de préavis s'applique ?",
            ],
            "checks": [
                "@structural",
                {"id": "O1", "first_tool": "search_knowledge_base"},
                {"id": "O2", "facts_any": ["90 jours"]},
                "R7",
            ],
        },
        {
            "do": "ask",
            "question": "Et pour le contrat Orion ?",
            "lang": "fr",
            "checks": [{"id": "R1", "control": "notice:O2"}],
        },
    ],
}


def mutated(**changes):
    data = copy.deepcopy(VALID)
    for path, value in changes.items():
        target = data
        keys = path.split("__")
        for key in keys[:-1]:
            target = target[int(key)] if key.isdigit() else target[key]
        last = keys[-1]
        if value is DELETE:
            del target[int(last) if last.isdigit() else last]
        else:
            target[int(last) if last.isdigit() else last] = value
    return data


DELETE = object()


def run_ctx(**kw):
    base = {
        "leg": "ubuntu-cpu",
        "model": ModelInfo(
            id="qwen3-1.7b",
            params_b=1.7,
            capabilities=frozenset({"tools"}),
            special_tokens=frozenset(),
        ),
    }
    base.update(kw)
    return RunContext(**base)


@pytest.mark.unit
def test_a_valid_scenario_loads():
    scenario = load_scenario(VALID)
    assert scenario.id == "n1.kb.agentic.first_tool"
    assert scenario.samples == 3
    first, second = scenario.steps
    assert first.label == "notice"
    assert second.label == "s1"
    ids = [spec.id for spec in first.checks]
    assert ids[: len(STRUCTURAL)] == list(STRUCTURAL)
    assert ids[len(STRUCTURAL) :] == ["O1", "O2", "R7"]
    assert second.checks[0].control == ("notice", "O2")


@pytest.mark.unit
@pytest.mark.parametrize(
    "data,needle",
    [
        (mutated(schema=2), "schema"),
        (mutated(id="Bad Id"), "id"),
        (mutated(covers=["352"]), "covers"),
        (mutated(samples=0), "samples"),
        (mutated(steps=[]), "steps"),
        (mutated(extra_key=1), "extra_key"),
        (mutated(requires__min_ram=4), "min_ram"),
        (mutated(steps__0__do="dance"), "dance"),
        (mutated(steps__0__question="Both?"), "question"),
        (mutated(steps__1__question=DELETE), "question"),
        (mutated(steps__0__paraphrases=[]), "paraphrases"),
        (mutated(steps__0__checks=[]), "checks"),
        (mutated(steps__0__checks=["@everything"]), "@everything"),
        (mutated(steps__0__checks=["ZZ9"]), "ZZ9"),
        (mutated(steps__0__checks=[{"id": "O1"}]), "first_tool"),
        (mutated(steps__0__checks=[{"id": "R1", "bogus": True}]), "bogus"),
        (mutated(steps__0__lang=DELETE), "lang"),
        (mutated(steps__1__checks=[{"id": "R1", "control": "nowhere:O2"}]), "nowhere"),
        (mutated(steps__1__checks=[{"id": "R1", "control": "notice:O5"}]), "O5"),
        (mutated(steps__1__label="notice"), "label"),
        (mutated(steps__0__payload={"question": "smuggled"}), "payload"),
        (mutated(steps__0__checks=["@structural", "R1"]), "twice"),
        (mutated(steps__0__lang="french"), "french"),
        (
            mutated(
                steps__0__checks=[{"id": "O2", "facts_any": ["x"]}, {"id": "R7", "lang": "eng"}]
            ),
            "eng",
        ),
        (mutated(requires__model_capabilities=["tool"]), "tool"),
        (mutated(legs=["ubuntu"]), "ubuntu"),
        (mutated(profile="ctx-4096"), "ctx-4096"),
    ],
)
def test_invalid_scenarios_are_refused_with_the_reason(data, needle):
    with pytest.raises(ScenarioError, match=needle):
        load_scenario(data)


@pytest.mark.unit
def test_a_control_must_come_from_an_earlier_step():
    data = mutated()
    data["steps"][0]["checks"].append({"id": "R1", "control": "s1:R1"})
    with pytest.raises(ScenarioError, match="earlier"):
        load_scenario(data)


@pytest.mark.unit
def test_load_scenarios_reads_objects_and_lists_and_refuses_duplicates(tmp_path):
    second = mutated(id="n1.format.short")
    (tmp_path / "a.json").write_text(json.dumps(VALID), encoding="utf-8")
    (tmp_path / "b.json").write_text(json.dumps([second]), encoding="utf-8")
    assert [s.id for s in load_scenarios(tmp_path)] == [
        "n1.kb.agentic.first_tool",
        "n1.format.short",
    ]
    (tmp_path / "c.json").write_text(json.dumps(VALID), encoding="utf-8")
    with pytest.raises(ScenarioError, match="duplicate"):
        load_scenarios(tmp_path)


@pytest.mark.unit
def test_a_broken_file_names_itself(tmp_path):
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    with pytest.raises(ScenarioError, match="broken.json"):
        load_scenarios(tmp_path)


@pytest.mark.unit
def test_filters_name_why_a_scenario_is_skipped():
    scenario = load_scenario(VALID)
    assert skip_reason(scenario, run_ctx()) is None
    assert "leg" in skip_reason(scenario, run_ctx(leg="macos-mlx"))
    assert "profile" in skip_reason(scenario, run_ctx(profile="ctx4096"))
    small = ModelInfo(
        id="tiny", params_b=0.6, capabilities=frozenset({"tools"}), special_tokens=frozenset()
    )
    assert "0.6" in skip_reason(scenario, run_ctx(model=small))
    toolless = ModelInfo(id="g", params_b=4.0, capabilities=frozenset(), special_tokens=frozenset())
    assert "tools" in skip_reason(scenario, run_ctx(model=toolless))
    needs_app = load_scenario(mutated(requires__app_capabilities=["edit_message"]))
    assert "edit_message" in skip_reason(needs_app, run_ctx())
    assert skip_reason(needs_app, run_ctx(app_capabilities=frozenset({"edit_message"}))) is None


@pytest.mark.unit
def test_no_legs_means_every_leg():
    scenario = load_scenario(mutated(legs=DELETE))
    assert skip_reason(scenario, run_ctx(leg="anything")) is None


@pytest.mark.unit
def test_paraphrases_rotate_one_per_sample():
    first, second = load_scenario(VALID).steps
    assert [question_for(first, i) for i in range(3)] == VALID["steps"][0]["paraphrases"]
    assert question_for(second, 2) == "Et pour le contrat Orion ?"


def gesture_step(**fields):
    return mutated(steps=[{"checks": ["M5"], **fields}], samples=1)


@pytest.mark.unit
@pytest.mark.parametrize(
    "data,needle",
    [
        (gesture_step(do="regenerate", question="Again?"), "question"),
        (gesture_step(do="diagnose", question="Engine?"), "question"),
        (gesture_step(do="title"), "question"),
        (gesture_step(do="stop", question="Q?", args={"after": "never"}), "after"),
        (gesture_step(do="stop", question="Q?", args={"when": "turn"}), "when"),
        (gesture_step(do="ingest"), "documents"),
        (gesture_step(do="ingest", args={"documents": []}), "documents"),
        (gesture_step(do="ingest", args={"documents": ["../escape.md"]}), "documents"),
        (gesture_step(do="sentinel", question="Q?", args={"runs": 1}), "runs"),
        (gesture_step(do="ask", question="Q?", args={"x": 1}), "args"),
        (mutated(requires__models=["Not A Key"]), "models"),
        (mutated(requires__without_model_capabilities=["fast"]), "fast"),
        (
            mutated(
                requires__model_capabilities=["tools"],
                requires__without_model_capabilities=["tools"],
            ),
            "both",
        ),
    ],
)
def test_gesture_steps_are_validated_at_load(data, needle):
    with pytest.raises(ScenarioError, match=needle):
        load_scenario(data)


@pytest.mark.unit
def test_a_gesture_step_keeps_its_arguments():
    scenario = load_scenario(
        gesture_step(do="stop", question="Q?", args={"after": "turn"}, checks=["H3"])
    )
    assert scenario.steps[0].args == {"after": "turn"}
    assert scenario.steps[0].question == "Q?"
    diagnose = load_scenario(gesture_step(do="diagnose", checks=["M7"]))
    assert diagnose.steps[0].question is None


@pytest.mark.unit
def test_a_scenario_can_name_its_models_and_exclude_a_capability():
    named = load_scenario(
        mutated(requires__models=["llama3.2-1b"], requires__model_capabilities=[])
    )
    llama = ModelInfo(id="llama3.2-1b", params_b=1.2)
    assert skip_reason(named, run_ctx(model=llama)) is None
    assert "llama3.2-1b" in skip_reason(named, run_ctx())
    no_reasoning = load_scenario(
        mutated(requires__model_capabilities=[], requires__without_model_capabilities=["thinking"])
    )
    thinker = ModelInfo(id="q", params_b=1.7, capabilities=frozenset({"thinking"}))
    assert "thinking" in skip_reason(no_reasoning, run_ctx(model=thinker))
    assert skip_reason(no_reasoning, run_ctx(model=llama)) is None
