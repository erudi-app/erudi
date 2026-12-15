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

from tests.quality.engine import CHECKS, KAPPA, SIGMA, SIGMA_CAPACITY, ModelInfo, check_class
from tests.quality.engine.scenario import LEGS, PROFILES, load_scenarios
from tests.quality.n1 import plan as n1_plan
from tests.quality.session.api import CORPUS_DIR
from tests.quality.session.provision import load_model_specs
from tests.quality.session.status import armed_gates

QUALITY = Path(__file__).resolve().parent
DATABASE = QUALITY.parents[1] / "src" / "database"
SNAPSHOTS = {"gguf": "catalog_snapshot_gguf.json", "mlx": "catalog_snapshot_mlx.json"}
LEG_FORMAT = {"ubuntu-cpu": "gguf", "windows-cpu": "gguf", "macos-mlx": "mlx"}
LISTINGS = QUALITY / "fixtures" / "hub_listings.json"
# The families of checks P5 owns (Σ): stream, form, reasoning, ingestion,
# title, lifecycle, history, sentinel.
N1_FAMILIES = {"S", "R", "T", "K", "L", "M", "H", "G"}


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
def test_every_leg_has_its_models_and_no_cuda_leg_exists(specs):
    for leg in LEGS:
        assert n1_plan.leg_models(specs, leg), f"no model on {leg}"
    assert not any("cuda" in leg for spec in specs.values() for leg in spec.legs)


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
def test_the_n1_structural_scenarios_hold_no_capacity_check(scenarios):
    """P5's scenarios are contracts (Σ); the capacity checks (Κ) come with their
    positive controls in their own files."""
    small = ModelInfo(id="m", params_b=0.5)
    big = ModelInfo(id="m", params_b=1.7, capabilities=frozenset({"tools"}))
    for scenario in scenarios:
        for step in scenario.steps:
            for spec in step.checks:
                assert CHECKS[spec.id].cls != KAPPA, (scenario.id, spec.id)
                assert check_class(spec.id, big) in (SIGMA, SIGMA_CAPACITY)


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
        expected = {(m.key, p, s.id) for m in models for p in m.profiles for s in scenarios}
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
            for profile in spec.profiles:
                assert (spec.key, profile) in runnable, (leg, spec.key, profile)


@pytest.mark.unit
def test_every_scenario_runs_somewhere(specs, scenarios):
    ran = set()
    for leg in LEGS:
        for cell in n1_plan.build_plan(leg, n1_plan.static_models(specs, leg), scenarios):
            if cell.status == "run":
                ran.add(cell.scenario)
    assert ran == {s.id for s in scenarios}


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
    assert 600 < longest <= n1_plan.MAX_TEST_BUDGET_S <= 75 * 60, longest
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
    assert capsys.readouterr().out.split() == ["default"]
    assert n1_plan.main(["--leg", "windows-cpu", "--json"]) == 0
    table = json.loads(capsys.readouterr().out)
    assert table["leg"] == "windows-cpu" and table["cells"]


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
