"""The N1 files, checked offline in backend-ci: the model matrix
(`models.json`), the calibration ledger (`calibration.json`), the scenario
files (`scenarios/*.json`), the plan they make together per leg, and the
quality tests that play them (`n1/`).

One test reaches the Hub (metadata only, never a weight): it is opt-in, like
every `network` test (`ERUDI_TEST_NETWORK=1`)."""

import ast
import json
import os
import re
import urllib.request
from pathlib import Path

import pytest

from tests.quality.engine import (
    ALERT,
    CHECKS,
    KAPPA,
    SIGMA,
    SIGMA_CAPACITY,
    ModelInfo,
    check_class,
)
from tests.quality.engine.scenario import LEGS, PROFILES, load_scenarios
from tests.quality.n1 import plan as n1_plan
from tests.quality.session.api import CORPUS_DIR
from tests.quality.session.provision import load_model_specs
from tests.quality.session.status import armed_gates

QUALITY = Path(__file__).resolve().parent
DATABASE = QUALITY.parents[1] / "src" / "database"
SNAPSHOTS = {"gguf": "catalog_snapshot_gguf.json", "mlx": "catalog_snapshot_mlx.json"}
LEG_FORMAT = {
    "ubuntu-cpu": "gguf",
    "windows-cpu": "gguf",
    "macos-mlx": "mlx",
    "cudabundle-win": "gguf",
    "cudabundle-linux": "gguf",
}
# The CUDA installers' frozen backend, played at a release tag on a runner
# without a GPU: two small models through the CPU engine, and the scenarios
# of the stream, the answer's form, reasoning effort none, the download, the
# ingestion and the engine's lifecycle (no history gesture, no title, no
# sentinel, no reasoning effort low).
CUDA_BUNDLE_LEGS = ("cudabundle-win", "cudabundle-linux")
CUDA_BUNDLE_MODELS = {"qwen3-0.6b", "qwen3-1.7b"}
CUDA_BUNDLE_SCENARIOS = {
    "n1.format.plain",
    "n1.format.french",
    "n1.format.follow_up",
    "n1.thinking.none",
    "n1.engine.selected",
    "n1.engine.unload_reload",
    "n1.ingest.small_corpus",
}
LISTINGS = QUALITY / "fixtures" / "hub_listings.json"
# The families of checks: stream, form, reasoning, ingestion, title, lifecycle,
# history, sentinel; tools and knowledge base, compaction, vision, edit.
N1_FAMILIES = {"S", "R", "T", "K", "L", "M", "H", "G", "O", "C", "V", "B"}
# The files of the structural scenarios: contracts only (Σ).
STRUCTURAL_FILES = {
    "format.json",
    "thinking.json",
    "history.json",
    "title.json",
    "engine.json",
    "ingest.json",
    "sentinels.json",
}
# The initial capacity gates (plan #739, 6.15), per leg: (model, check).
PLANNED_CANDIDATES = {
    "ubuntu-cpu": {
        ("qwen3-1.7b", "O1"),
        ("qwen3-1.7b", "O4"),
        ("qwen3-1.7b", "O3"),
        ("qwen3-1.7b", "O9"),
        ("qwen3-1.7b", "R7"),
        ("gemma3-1b", "R6"),
        ("gemma3-1b", "R7"),
        ("qwen3-1.7b", "B4"),
    },
    "macos-mlx": {
        ("qwen3-1.7b-mlx", "O1"),
        ("qwen3-1.7b-mlx", "O4"),
        ("qwen3-1.7b-mlx", "O3"),
        ("gemma3-1b-mlx", "R6"),
        ("gemma3-1b-mlx", "R7"),
        ("llama3.2-1b-mlx", "R7"),
    },
}
PLANNED_CANDIDATES["windows-cpu"] = PLANNED_CANDIDATES["ubuntu-cpu"]
# A capacity judged by an absence or after the context was rewritten means
# nothing unless the model showed it first: these carry a positive control.
NEEDS_CONTROL = {"B4", "O8", "O7"}


def raw_models():
    return json.loads(n1_plan.MODELS_FILE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def specs():
    return load_model_specs(raw_models())


@pytest.fixture(scope="module")
def scenarios():
    return load_scenarios(n1_plan.SCENARIOS_DIR)


# ---- models.json ----------------------------------------------------------------


@pytest.mark.unit
def test_the_models_file_follows_the_schema(specs):
    assert specs, "the matrix is not empty"
    for entry in raw_models()["models"]:
        assert re.fullmatch(r"[0-9a-f]{40}", entry["revision"]), entry["key"]
        assert entry["family"].strip(), entry["key"]
        assert set(entry["legs"]) <= LEGS, entry["key"]
        assert set(entry["profiles"]) <= PROFILES and "default" in entry["profiles"]


@pytest.mark.unit
def test_every_leg_has_its_models_and_none_runs_a_cuda_engine(specs):
    from tests.quality.engine.checks import LEG_ENGINES

    for leg in LEGS:
        assert n1_plan.leg_models(specs, leg), f"no model on {leg}"
    # No runner has a GPU: the CUDA installers' legs run their CPU engine.
    assert set(LEG_ENGINES) == set(LEG_FORMAT)
    assert "CUDA_Engine" not in LEG_ENGINES.values()
    for leg in CUDA_BUNDLE_LEGS:
        assert LEG_ENGINES[leg] == "CPU_Engine"


@pytest.mark.unit
def test_the_cuda_bundles_play_the_release_subset(specs, scenarios):
    for leg in CUDA_BUNDLE_LEGS:
        assert {m.key for m in n1_plan.leg_models(specs, leg)} == CUDA_BUNDLE_MODELS
        # One backend start: the subset runs under `default` alone.
        assert n1_plan.leg_profiles(specs, leg) == ["default"]
        cells = n1_plan.build_plan(leg, n1_plan.static_models(specs, leg), scenarios)
        ran = {c.scenario for c in cells if c.status == "run"}
        assert ran == CUDA_BUNDLE_SCENARIOS, (leg, sorted(ran ^ CUDA_BUNDLE_SCENARIOS))
    # The subset is the scenario files' own: every scenario outside it lists
    # the legs it plays on, never a CUDA installer's, whatever model or
    # profile those legs gain later.
    for scenario in scenarios:
        if scenario.id not in CUDA_BUNDLE_SCENARIOS:
            assert scenario.legs is not None, scenario.id
            assert not scenario.legs & set(CUDA_BUNDLE_LEGS), scenario.id


def _format(spec):
    """The artefact format of a model's legs: one format for all of them."""
    formats = {LEG_FORMAT[leg] for leg in spec.legs}
    assert len(formats) == 1, f"{spec.key}: legs {sorted(spec.legs)} run different formats"
    return formats.pop()


@pytest.mark.unit
def test_each_model_is_downloaded_by_a_real_user_path(specs):
    """A `catalog` entry is its catalog row's repository, a row of the snapshot
    its legs' engine reads (GGUF on the CPU legs, MLX on macOS): the app's
    catalog download fetches what the pin names. A `link` entry is downloaded
    as a search hit, by its repository; its `catalog_link` is still a catalog
    row of the same base (the `pin` mode switches that row)."""
    links = {
        fmt: {row["link"] for row in json.loads((DATABASE / name).read_text(encoding="utf-8"))}
        for fmt, name in SNAPSHOTS.items()
    }
    for spec in specs.values():
        snapshot = links[_format(spec)]
        assert spec.via in ("catalog", "link"), spec.key
        assert spec.catalog_link in snapshot, spec.key
        if spec.via == "catalog":
            assert spec.catalog_link == spec.repo, spec.key
        else:
            assert spec.repo != spec.catalog_link, f"{spec.key}: a link entry names its repository"


@pytest.mark.unit
def test_every_entry_has_its_full_hub_listing_recorded(specs):
    """The listing of each repository at its revision (`fixtures/hub_listings.json`,
    compared with the Hub by the network test below): what the app picks from."""
    listings = json.loads(LISTINGS.read_text(encoding="utf-8"))
    assert set(listings) == set(specs)
    for spec in specs.values():
        listing = listings[spec.key]
        assert (listing["repo"], listing["revision"]) == (spec.repo, spec.revision), spec.key
        assert {f.name for f in spec.files} <= set(listing["files"]), spec.key


@pytest.mark.unit
def test_a_gguf_entry_pins_the_file_the_app_picks_from_the_whole_repository(specs):
    from src.domains.llms.services import pick_best_gguf

    listings = json.loads(LISTINGS.read_text(encoding="utf-8"))
    for spec in specs.values():
        names = [f.name for f in spec.files]
        ggufs = [n for n in names if n.endswith(".gguf") and not n.startswith("mmproj")]
        if _format(spec) != "gguf":
            assert not ggufs, spec.key
            assert {"config.json", "model.safetensors"} <= set(names), spec.key
            assert any(n.startswith("tokenizer") for n in names), spec.key
            continue
        assert len(ggufs) == 1, spec.key
        assert pick_best_gguf(listings[spec.key]["files"], log=False) == ggufs[0], spec.key


@pytest.mark.unit
def test_the_app_pick_is_read_over_the_whole_listing():
    """The guard can fail: over a listing with a preferred quant the pin does
    not name, the app's pick is not the pinned file."""
    from src.domains.llms.services import pick_best_gguf

    listing = ["Qwen3-1.7B-Q8_0.gguf", "Qwen3-1.7B-Q4_K_M.gguf"]
    assert pick_best_gguf(listing, log=False) != "Qwen3-1.7B-Q8_0.gguf"


@pytest.mark.unit
def test_every_file_is_pinned_by_content_and_size(specs):
    for spec in specs.values():
        for file in spec.files:
            assert (file.sha256 is None) != (file.git_blob is None), (spec.key, file.name)
            assert file.size, (spec.key, file.name)
            if file.name.endswith((".gguf", ".safetensors")):
                assert file.sha256, f"{spec.key}: {file.name} is a weight file: sha256"


@pytest.mark.network
@pytest.mark.skipif(
    not os.environ.get("ERUDI_TEST_NETWORK"), reason="hits live HF; set ERUDI_TEST_NETWORK=1"
)
def test_every_pin_exists_on_the_hub(specs):
    """Metadata only: the revision is a commit of the repository, which is
    public and ungated, its files are the recorded listing, and every pinned
    file has that content and size there."""
    listings = json.loads(LISTINGS.read_text(encoding="utf-8"))
    for spec in specs.values():
        url = f"https://huggingface.co/api/models/{spec.repo}/revision/{spec.revision}?blobs=true"
        request = urllib.request.Request(url, headers={"User-Agent": "erudi-quality-pin-check"})
        with urllib.request.urlopen(request, timeout=30) as response:
            info = json.load(response)
        assert info["sha"] == spec.revision, spec.key
        assert info.get("gated") is False and info.get("private") is False, spec.key
        siblings = {s["rfilename"]: s for s in info["siblings"]}
        assert sorted(siblings) == sorted(
            listings[spec.key]["files"]
        ), f"{spec.key}: the recorded listing is stale; refresh fixtures/hub_listings.json"
        for file in spec.files:
            hub = siblings[file.name]
            assert hub["size"] == file.size, (spec.key, file.name)
            if file.sha256:
                assert hub["lfs"]["sha256"] == file.sha256, (spec.key, file.name)
            else:
                assert hub["blobId"] == file.git_blob, (spec.key, file.name)


# ---- calibration.json -----------------------------------------------------------


@pytest.mark.unit
def test_the_calibration_ledger_starts_empty_and_reads_as_a_ledger(specs, scenarios):
    ledger = json.loads(n1_plan.CALIBRATION_FILE.read_text(encoding="utf-8"))
    assert ledger == {"schema": 1, "triplets": []}
    assert armed_gates(ledger) == set()
    assert n1_plan.ledger_problems(ledger, specs, scenarios) == []


@pytest.mark.unit
def test_a_ledger_triplet_must_name_a_cell_of_the_plan(specs, scenarios):
    scenario = next(s for s in scenarios if s.id == "n1.format.plain")
    good = {
        "leg": "ubuntu-cpu",
        "model": "qwen3-0.6b",
        "scenario": scenario.id,
        "step": scenario.steps[0].label,
        "check": "S1",
        "gate": True,
    }
    assert n1_plan.ledger_problems({"schema": 1, "triplets": [good]}, specs, scenarios) == []
    for change, needle in [
        ({"model": "qwen3-0.6b-mlx"}, "qwen3-0.6b-mlx"),
        ({"scenario": "n1.nowhere"}, "n1.nowhere"),
        ({"step": "s9"}, "s9"),
        ({"check": "O1"}, "O1"),
        ({"leg": "linux-cuda"}, "linux-cuda"),
    ]:
        problems = n1_plan.ledger_problems(
            {"schema": 1, "triplets": [{**good, **change}]}, specs, scenarios
        )
        assert problems and needle in problems[0], (change, problems)


# ---- scenarios -----------------------------------------------------------------


@pytest.mark.unit
def test_the_scenarios_cover_the_structural_families(scenarios):
    used = {spec.id for s in scenarios for step in s.steps for spec in step.checks}
    assert {check_id[0] for check_id in used} >= N1_FAMILIES
    assert {"T1", "T2", "T3", "T4", "K1", "K2", "L1", "L3", "M1", "M3", "M5", "M7", "G2"} <= used
    assert {"H1", "H2", "H3", "H4", "H5"} <= used


@pytest.mark.unit
def test_the_scenarios_hold_every_capacity_and_the_remaining_contracts(scenarios):
    """The capacities (Κ) with their controls and the contract families of P6:
    tools and knowledge base, compaction, vision, two models, the golden."""
    used = {spec.id for s in scenarios for step in s.steps for spec in step.checks}
    capacities = {
        "O1",
        "O2",
        "O3",
        "O4",
        "O5b",
        "O8",
        "O9",
        "C3",
        "C4b",
        "V3",
        "R5",
        "R6",
        "R7",
        "B4",
    }
    contracts = {"O5", "O6", "O7", "O10", "C1", "C2", "C4", "C5", "V1", "V2", "V4", "M2", "G1"}
    assert capacities | contracts | {"H6"} <= used
    assert {cid for cid in used if CHECKS[cid].cls == KAPPA} <= capacities | {"R3", "O6"}


@pytest.mark.unit
def test_an_absence_is_judged_only_after_its_positive_control(scenarios):
    """B4 (the edited fact is gone), O8 (no invented fact) and O7 (the child
    kept after a tool turn) read an absence: each names the earlier check that
    proved the model had the fact, or called the tool, in the same sample."""
    seen = set()
    for scenario in scenarios:
        for step in scenario.steps:
            for spec in step.checks:
                if spec.id in NEEDS_CONTROL:
                    seen.add(spec.id)
                    assert spec.control is not None, (scenario.id, step.label, spec.id)
    assert seen == NEEDS_CONTROL


@pytest.mark.unit
def test_a_recall_after_a_compaction_has_its_control_before(scenarios):
    """C3 after the compaction names the C3 that cited the fact before it."""
    for scenario in scenarios:
        compacted = False
        for step in scenario.steps:
            ids = {spec.id for spec in step.checks}
            compacted = compacted or "C1" in ids or step.do == "compact"
            for spec in step.checks:
                if spec.id == "C3" and compacted:
                    assert spec.control is not None, (scenario.id, step.label)
                    label, check = spec.control
                    assert check == "C3", (scenario.id, step.label)


@pytest.mark.unit
def test_every_capacity_scenario_runs_three_samples(scenarios):
    for scenario in scenarios:
        ids = {spec.id for step in scenario.steps for spec in step.checks}
        if any(CHECKS[cid].cls == KAPPA for cid in ids):
            assert scenario.samples >= 3, scenario.id


@pytest.mark.unit
def test_the_setup_and_prefix_documents_exist(scenarios):
    for scenario in scenarios:
        for name in scenario.setup.get("kb", []):
            assert (CORPUS_DIR / name).is_file(), (scenario.id, name)
        for step in scenario.steps:
            for name in step.args.get("prefix", []):
                assert (CORPUS_DIR / name).is_file(), (scenario.id, name)


@pytest.mark.unit
def test_a_vision_model_runs_on_every_source_leg(specs):
    # The CUDA installers' subset plays no vision scenario.
    for leg in LEGS - set(CUDA_BUNDLE_LEGS):
        assert any("vision" in spec.capabilities for spec in n1_plan.leg_models(specs, leg)), leg


# ---- gate candidates and goldens -------------------------------------------------


@pytest.mark.unit
def test_the_gate_candidates_are_the_planned_ones_and_none_is_armed(specs, scenarios):
    """Plan #739 6.15: at most 8 capacity gates per leg, each a cell the plan
    runs and a Κ check of its step; candidates, never armed until P8 writes
    them into the ledger."""
    candidates = n1_plan.load_candidates()
    assert n1_plan.candidate_problems(candidates, specs, scenarios) == []
    for leg, planned in PLANNED_CANDIDATES.items():
        found = {(c["model"], c["check"]) for c in candidates if c["leg"] == leg}
        assert found == planned, leg
    ledger = json.loads(n1_plan.CALIBRATION_FILE.read_text(encoding="utf-8"))
    assert armed_gates(ledger) == set()


@pytest.mark.unit
def test_a_candidate_off_the_plan_or_not_a_capacity_is_refused(specs, scenarios):
    good = {
        "leg": "ubuntu-cpu",
        "model": "qwen3-1.7b",
        "scenario": "n1.kb.agentic",
        "step": "notice",
        "check": "O1",
    }
    assert n1_plan.candidate_problems([good], specs, scenarios) == []
    for change, needle in [
        ({"check": "S1"}, "not a capacity"),
        ({"model": "qwen3-0.6b"}, "does not run"),
        ({"gate": True}, "never armed"),
    ]:
        problems = n1_plan.candidate_problems([{**good, **change}], specs, scenarios)
        assert problems and needle in " ".join(problems), (change, problems)
    nine = [{**good, "step": "notice"}] * 9
    assert any("at most 8" in p for p in n1_plan.candidate_problems(nine, specs, scenarios))


@pytest.mark.unit
def test_an_alert_is_never_armed(specs, scenarios):
    triplet = {
        "leg": "ubuntu-cpu",
        "model": "llama3.2-1b",
        "scenario": "n1.sentinel.temperature_zero",
        "step": "direct",
        "check": "G1",
        "gate": True,
    }
    problems = n1_plan.ledger_problems({"schema": 1, "triplets": [triplet]}, specs, scenarios)
    assert problems and "alert" in problems[0]


@pytest.mark.unit
def test_the_golden_file_starts_empty_and_reads_by_leg_and_model(tmp_path):
    assert json.loads(n1_plan.GOLDEN_FILE.read_text(encoding="utf-8")) == {
        "schema": 1,
        "goldens": [],
    }
    golden = tmp_path / "golden.json"
    entry = {
        "leg": "ubuntu-cpu",
        "model": "llama3.2-1b",
        "scenario": "n1.sentinel.temperature_zero",
        "step": "direct",
        "sha256": ["a" * 64],
    }
    golden.write_text(json.dumps({"schema": 1, "goldens": [entry]}), encoding="utf-8")
    assert n1_plan.load_goldens("ubuntu-cpu", "llama3.2-1b", golden) == {
        ("n1.sentinel.temperature_zero", "direct"): ("a" * 64,)
    }
    assert n1_plan.load_goldens("windows-cpu", "llama3.2-1b", golden) == {}


@pytest.mark.unit
def test_the_n1_structural_scenarios_hold_no_capacity_check(scenarios):
    """The structural files are contracts (Σ); the capacity checks (Κ) come with
    their positive controls in their own files."""
    small = ModelInfo(id="m", params_b=0.5)
    big = ModelInfo(id="m", params_b=1.7, capabilities=frozenset({"tools"}))
    for scenario in scenarios:
        if scenario.source not in STRUCTURAL_FILES:
            continue
        for step in scenario.steps:
            for spec in step.checks:
                assert CHECKS[spec.id].cls != KAPPA, (scenario.id, spec.id)
                assert check_class(spec.id, big) in (SIGMA, SIGMA_CAPACITY, ALERT)


@pytest.mark.unit
def test_a_capacity_contract_runs_three_samples_over_three_paraphrases(scenarios):
    """R1 and R3 may miss once in three (sigma_capacity): such a step runs three
    samples, each on its own paraphrase, never one sample judged alone."""
    for scenario in scenarios:
        for step in scenario.steps:
            ids = {spec.id for spec in step.checks}
            if ids & {"R1", "R3"}:
                assert scenario.samples >= 3, (scenario.id, step.label)
                assert len(step.paraphrases) >= 3, (scenario.id, step.label)


@pytest.mark.unit
def test_a_sentinel_runs_on_the_model_without_reasoning_at_temperature_zero(scenarios):
    sentinels = [s for s in scenarios if any(step.do == "sentinel" for step in s.steps)]
    assert sentinels
    for scenario in sentinels:
        assert scenario.models == frozenset({"llama3.2-1b"})
        assert scenario.legs == frozenset({"ubuntu-cpu", "windows-cpu"})
        for step in scenario.steps:
            assert step.args.get("runs", 3) >= 3


@pytest.mark.unit
def test_every_scenario_names_the_issues_it_protects(scenarios):
    for scenario in scenarios:
        assert scenario.covers, scenario.id


@pytest.mark.unit
def test_ingestion_runs_on_one_model_per_leg(specs, scenarios):
    """Ingestion does not depend on the chat model: one model per leg is enough."""
    ingest = [s for s in scenarios if any(step.do == "ingest" for step in s.steps)]
    assert ingest
    for leg in LEGS:
        cells = n1_plan.build_plan(leg, n1_plan.static_models(specs, leg), ingest)
        for scenario in ingest:
            ran = {c.model for c in cells if c.scenario == scenario.id and c.status == "run"}
            assert len(ran) == 1, (leg, scenario.id, ran)


@pytest.mark.unit
def test_the_ingest_documents_exist(scenarios):
    for scenario in scenarios:
        for step in scenario.steps:
            for name in step.args.get("documents", []):
                assert (CORPUS_DIR / name).is_file(), name


# ---- the plan ------------------------------------------------------------------


@pytest.mark.unit
def test_the_plan_lists_every_cell_with_a_reason_when_it_does_not_run(specs, scenarios):
    for leg in LEGS:
        cells = n1_plan.build_plan(leg, n1_plan.static_models(specs, leg), scenarios)
        models = n1_plan.leg_models(specs, leg)
        expected = {(m.key, p, s.id) for m in models for p in m.profiles_on(leg) for s in scenarios}
        assert {(c.model, c.profile, c.scenario) for c in cells} == expected
        for cell in cells:
            assert cell.status in ("run", "not_measured")
            assert (cell.status == "run") == (cell.reason is None), cell


@pytest.mark.unit
def test_every_model_runs_something_under_each_of_its_profiles(specs, scenarios):
    """A (model, profile) pair that plays nothing would be a run that judged
    nothing, which the status counts red."""
    for leg in LEGS:
        cells = n1_plan.build_plan(leg, n1_plan.static_models(specs, leg), scenarios)
        runnable = {(c.model, c.profile) for c in cells if c.status == "run"}
        for spec in n1_plan.leg_models(specs, leg):
            for profile in spec.profiles_on(leg):
                assert (spec.key, profile) in runnable, (leg, spec.key, profile)


@pytest.mark.unit
def test_every_scenario_runs_somewhere(specs, scenarios):
    """Every scenario but those waiting for a capability `coverage.json`
    still plans (they run once it is active)."""
    ran = set()
    for leg in LEGS:
        for cell in n1_plan.build_plan(leg, n1_plan.static_models(specs, leg), scenarios):
            if cell.status == "run":
                ran.add(cell.scenario)
    active = n1_plan.app_capabilities()
    waiting = {s.id for s in scenarios if s.app_capabilities - active}
    assert ran == {s.id for s in scenarios} - waiting


@pytest.mark.unit
def test_the_app_capabilities_are_the_active_ones_of_the_plan(tmp_path):
    coverage = tmp_path / "coverage.json"
    coverage.write_text(
        json.dumps(
            {
                "capabilities": {
                    "edit_message": {"status": "active"},
                    "image_memory": {"status": "planned"},
                }
            }
        ),
        encoding="utf-8",
    )
    assert n1_plan.app_capabilities(coverage) == {"edit_message"}
    assert n1_plan.app_capabilities(coverage, include_planned=True) == {
        "edit_message",
        "image_memory",
    }


@pytest.mark.unit
def test_the_edit_scenario_needs_its_capability(scenarios):
    (edit,) = [s for s in scenarios if s.id == "n1.history.edit"]
    assert edit.app_capabilities == {"edit_message"}


@pytest.mark.unit
def test_a_vision_model_plays_only_the_vision_scenarios(specs, scenarios):
    for leg in LEGS:
        for spec in n1_plan.leg_models(specs, leg):
            if "vision" not in spec.capabilities:
                continue
            assert spec.scenarios == ("n1.vision.",), spec.key
            cells = n1_plan.build_plan(leg, n1_plan.static_models(specs, leg), scenarios)
            played = {c.scenario for c in cells if c.model == spec.key and c.status == "run"}
            assert played and all(sid.startswith("n1.vision.") for sid in played), played


@pytest.mark.unit
def test_the_sentinel_is_not_measured_on_the_mlx_leg_and_says_why(specs, scenarios):
    cells = n1_plan.build_plan("macos-mlx", n1_plan.static_models(specs, "macos-mlx"), scenarios)
    sentinel = [c for c in cells if c.scenario.startswith("n1.sentinel")]
    assert sentinel and all(c.status == "not_measured" for c in sentinel)
    assert all("leg" in c.reason for c in sentinel)


@pytest.mark.unit
def test_every_n1_test_carries_a_timeout_from_its_scenario(specs, scenarios):
    """One N1 test per (model, scenario): pytest's default timeout (600 s)
    would cut one short; each carries the sum of its steps' bounds instead, a
    turn bounded by twice S5's ceiling (600 s for the turn that loads the
    model, 300 s otherwise), and none runs for hours."""
    longest = 0
    for leg in LEGS:
        planned = n1_plan.static_models(specs, leg)
        cases = n1_plan.n1_cases(leg, planned, scenarios, "default")
        assert cases
        for case in cases:
            if not case.runs:
                assert case.reason.startswith("not_measured: "), case
                continue
            (scenario,) = case.scenarios
            assert case.scenario == scenario.id
            assert case.timeout_s == n1_plan.time_budget([scenario]), case
            longest = max(longest, case.timeout_s)
    assert 600 < longest <= n1_plan.MAX_TEST_BUDGET_S <= 120 * 60, longest
    assert n1_plan.FIRST_TURN_BOUND_S == 2 * 600 + n1_plan.LOCK_POLL_LIMIT_S
    assert n1_plan.TURN_BOUND_S == 2 * 300 + n1_plan.LOCK_POLL_LIMIT_S


@pytest.mark.unit
def test_a_scenario_over_the_longest_budget_is_refused():
    """The guard can fail: nine turns that each may load a model exceed it."""
    from tests.quality.engine import load_scenario

    heavy = load_scenario(
        {
            "schema": 1,
            "id": "n1.heavy",
            "samples": 9,
            "steps": [{"do": "unload_ask", "question": "Q?", "checks": ["M1"]}] * 1,
        }
    )
    assert n1_plan.time_budget([heavy]) > n1_plan.MAX_TEST_BUDGET_S


@pytest.mark.unit
def test_the_plan_command_prints_what_a_workflow_needs(specs, capsys):
    assert n1_plan.main(["--leg", "ubuntu-cpu", "--models"]) == 0
    keys = capsys.readouterr().out.split()
    assert keys == [s.key for s in n1_plan.leg_models(specs, "ubuntu-cpu")]
    assert n1_plan.main(["--leg", "macos-mlx", "--profiles"]) == 0
    assert capsys.readouterr().out.split() == ["default", "kb_systematic", "web_offline"]
    assert n1_plan.main(["--leg", "windows-cpu", "--json"]) == 0
    table = json.loads(capsys.readouterr().out)
    assert table["leg"] == "windows-cpu" and table["cells"]
    assert len(table["candidates"]) == 8
    assert all("gate" not in c for c in table["candidates"])
    assert n1_plan.main(["--leg", "macos-mlx", "--candidates"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 6 and all(line.endswith("(not armed)") for line in lines)


# ---- the quality tests that play them -------------------------------------------


def _n1_test_files():
    return sorted((QUALITY / "n1").glob("test_*.py"))


@pytest.mark.unit
def test_every_n1_test_is_marked_quality():
    files = _n1_test_files()
    assert files
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tests = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        ]
        assert tests, path.name
        marked = any(
            isinstance(node, ast.Assign)
            and any(getattr(t, "id", None) == "pytestmark" for t in node.targets)
            and "quality" in ast.unparse(node.value)
            for node in tree.body
        )
        assert marked, f"{path.name}: pytestmark = pytest.mark.quality"


@pytest.mark.unit
def test_the_n1_folder_never_imports_src():
    """The N1 tests run against a frozen backend too, beside a checkout they
    share no code with: `--confcutdir=tests/quality` keeps `tests/conftest.py`
    out, and nothing under n1/ may import `src`."""
    for path in sorted((QUALITY / "n1").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                assert name != "src" and not name.startswith("src."), f"{path.name}: {name}"
