"""Catalog facts and the Update rule (``src.database.catalog_facts``), pure.

The Update cases are the hand-checked cases of the 1.6.0 lineup trial, judged
against a catalog recorded from the Hub (``fixtures/catalog_update_cases.json``:
the 18/11 snapshot's base rows, the six orgs the catalog build adds, and the
Qwen releases the snapshot predates). Each case gives the computer by its RAM;
the trial judged "fits" as a footprint within 0.75 x RAM, which is the window
maximum ``RAM x 0.75 / 0.6 / FIT_GRACE`` under the production fit rule.
"""

import json
from pathlib import Path

import pytest

from src.database.catalog_facts import (
    FIT_GRACE,
    GB_PER_BILLION_PARAMS_Q4,
    STATE_AVAILABLE,
    STATE_NO_FIT,
    STATE_NONE,
    STATE_UP_TO_DATE,
    Candidate,
    build_catalog_facts,
    derive_lineage,
    fits_window,
    moe_from_config,
    prefer_thinking_for,
    update_target,
)

FIXTURES = Path(__file__).parent / "fixtures"
SNAPSHOTS = Path(__file__).resolve().parents[1] / "src" / "database"

A, U, N, X = STATE_AVAILABLE, STATE_UP_TO_DATE, STATE_NO_FIT, STATE_NONE

# (installed repo, RAM in GB, expected state, expected target)
CASES = [
    ("Qwen/Qwen3-4B", 16, A, "Qwen/Qwen3.5-4B"),
    ("Qwen/Qwen3-8B", 16, A, "Qwen/Qwen3.5-9B"),
    ("Qwen/Qwen3-4B-Instruct-2507", 8, A, "Qwen/Qwen3.5-4B"),
    # A thinking checkpoint belongs to the general lineup.
    ("Qwen/Qwen3-4B-Thinking-2507", 16, A, "Qwen/Qwen3.5-4B"),
    ("Qwen/Qwen3-14B", 32, A, "Qwen/Qwen3.8-27B"),
    # Dense stays dense: Qwen4-35B-A3B is newer, fits and is in the window.
    ("Qwen/Qwen3.5-27B", 32, A, "Qwen/Qwen3.8-27B"),
    ("Qwen/Qwen3.5-9B", 16, N, None),
    # Qwen3.5-4B does not fit 3 GB; the same-size 2507 checkpoint does.
    ("Qwen/Qwen3-4B", 4, A, "Qwen/Qwen3-4B-Instruct-2507"),
    # A coder never moves to a general model; the newer coders are MoE.
    ("Qwen/Qwen2.5-Coder-7B-Instruct", 16, N, None),
    ("Qwen/Qwen3Guard-Gen-8B", 16, U, None),
    # A vision model moves to a general model that is itself multimodal.
    ("Qwen/Qwen2.5-VL-7B-Instruct", 16, A, "Qwen/Qwen3.5-9B"),
    # A distill follows the publisher's newer distill only.
    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", 16, A, "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B"),
    # The R line never moves to the V line.
    ("deepseek-ai/DeepSeek-R1", 64, N, None),
    ("deepseek-ai/deepseek-coder-7b-instruct-v1.5", 16, N, None),
    ("google/gemma-3-4b-it", 16, A, "google/gemma-4-E4B-it"),
    ("google/gemma-3-12b-it", 16, A, "google/gemma-4-12B-it"),
    ("google/gemma-3-27b-it", 16, N, None),
    ("google/gemma-3-27b-it", 64, A, "google/gemma-4-31B-it"),
    ("google/gemma-2-2b-it", 8, A, "google/gemma-4-E2B-it"),
    ("google/medgemma-4b-it", 16, A, "google/medgemma-1.5-4b-it"),
    # Architecture unreadable (gated), but no newer shieldgemma exists at all.
    ("google/shieldgemma-9b", 16, U, None),
    ("ibm-granite/granite-3.3-8b-instruct", 16, A, "ibm-granite/granite-4.2-8b"),
    ("ibm-granite/granite-4.0-micro", 8, A, "ibm-granite/granite-4.2-3b"),
    # MoE never moves to dense, even with no MoE successor.
    ("ibm-granite/granite-4.0-h-small", 64, N, None),
    # Vision stays vision; never the chart2csv preview.
    ("ibm-granite/granite-vision-3.2-2b", 16, A, "ibm-granite/granite-vision-4.1-4b"),
    ("meta-llama/Llama-3.1-8B-Instruct", 16, N, None),
    ("meta-llama/Llama-Guard-3-8B", 16, U, None),
    ("zai-org/GLM-4.1V-9B-Thinking", 16, A, "zai-org/GLM-4.6V-Flash"),
    ("zai-org/GLM-4-9B-0414", 16, N, None),
    ("nvidia/Nemotron-Mini-4B-Instruct", 16, A, "nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"),
    ("nvidia/Llama-3.1-Nemotron-Nano-8B-v1", 16, A, "nvidia/NVIDIA-Nemotron-Nano-9B-v2"),
    ("openai/gpt-oss-20b", 16, U, None),
    # Undated Hunyuan-7B-Instruct (2025-07) is newer than -0124 (2025-01), which is
    # never offered; Hy3 and Hy4 are far too big.
    ("tencent/Hunyuan-7B-Instruct", 16, N, None),
    # A preview updates to its final release.
    ("tencent/Hy3-preview", 512, A, "tencent/Hy3"),
    ("XiaomiMiMo/MiMo-7B-RL", 16, A, "XiaomiMiMo/MiMo-7B-RL-0530"),
    ("mistralai/Ministral-3-8B-Instruct-2512", 16, U, None),
    ("mistralai/Mistral-7B-Instruct-v0.2", 16, A, "mistralai/Mistral-7B-Instruct-v0.3"),
    # Ministral is another line than Mistral: the last Mistral 7B is up to date.
    ("mistralai/Mistral-7B-Instruct-v0.3", 16, U, None),
]


def _candidate(row):
    return Candidate(
        base_repo=row["base_repo"],
        moe=row["moe"],
        params_total_b=row["params_total_b"],
        param_size=row["param_size"],
        artifact_size_bytes=row["artifact_size_bytes"],
        multimodal=row["multimodal"],
        downloads=row["downloads"],
        release_date=row["release_date"],
    )


@pytest.fixture(scope="module")
def recorded():
    data = json.loads((FIXTURES / "catalog_update_cases.json").read_text())
    catalog = [_candidate(r) for r in data["catalog"]]
    known = {c.base_repo: c for c in catalog}
    known.update({r["base_repo"]: _candidate(r) for r in data["installed_only"]})
    return catalog, known


def _fits_ram(ram_gb):
    return lambda c: fits_window(c, ram_gb * 0.75 / GB_PER_BILLION_PARAMS_Q4 / FIT_GRACE)


def test_hand_checked_update_cases(recorded):
    catalog, known = recorded
    wrong_updates, misses = [], []
    for repo, ram, state, target in CASES:
        verdict = update_target(known[repo], catalog, _fits_ram(ram))
        got = verdict.target.base_repo if verdict.target else None
        if verdict.state == A and got != target:
            wrong_updates.append((repo, ram, got, target))
        elif (verdict.state, got) != (state, target):
            misses.append((repo, ram, verdict.state, got, state, target))
    assert wrong_updates == []
    assert misses == []


def test_dense_never_updates_to_moe_nor_the_reverse(recorded):
    catalog, known = recorded
    for repo, ram, _state, _target in CASES:
        verdict = update_target(known[repo], catalog, _fits_ram(ram))
        if verdict.target is not None:
            assert verdict.target.moe == known[repo].moe, repo


def test_a_tie_follows_the_reasoning_preference_then_downloads():
    def row(repo, downloads):
        return Candidate(base_repo=repo, moe=False, params_total_b=4.0, downloads=downloads)

    installed = row("Qwen/Qwen3-4B", 0)
    catalog = [
        row("Qwen/Qwen3-4B-Instruct-2507", 10),
        row("Qwen/Qwen3-4B-Thinking-2507", 20),
    ]
    always = lambda _c: True  # noqa: E731

    def target(prefer):
        return update_target(installed, catalog, always, prefer).target.base_repo

    assert target(None) == "Qwen/Qwen3-4B-Thinking-2507"  # most downloaded
    assert target(False) == "Qwen/Qwen3-4B-Instruct-2507"
    assert target(True) == "Qwen/Qwen3-4B-Thinking-2507"
    assert [prefer_thinking_for(e) for e in ("none", "low", "medium", "high", "xhigh")] == [
        False,
        None,
        None,
        True,
        True,
    ]


def test_unknown_architecture_is_never_a_target_and_never_judged():
    me = Candidate(base_repo="Qwen/Qwen3-4B", moe=None, params_total_b=4.0)
    newer = Candidate(base_repo="Qwen/Qwen3.5-4B", moe=False, params_total_b=4.0)
    assert update_target(me, [newer], lambda _c: True).state == X
    dense = Candidate(base_repo="Qwen/Qwen3-4B", moe=False, params_total_b=4.0)
    unknown = Candidate(base_repo="Qwen/Qwen3.5-4B", moe=None, params_total_b=4.0)
    assert update_target(dense, [unknown], lambda _c: True).state == N


def test_a_catalog_that_does_not_list_the_line_knows_nothing():
    me = Candidate(base_repo="Qwen/Qwen3-4B", moe=False, params_total_b=4.0)
    assert update_target(me, [], lambda _c: True).state == X
    gemma = Candidate(base_repo="google/gemma-4-E4B-it", moe=False)
    assert update_target(me, [gemma], lambda _c: True).state == X
    assert update_target(me, [me], lambda _c: True).state == U


def test_an_older_dated_checkpoint_is_not_newer():
    undated = Candidate(
        base_repo="tencent/Hunyuan-7B-Instruct", moe=False, release_date="2025-07-30T10:00:00Z"
    )
    dated = Candidate(
        base_repo="tencent/Hunyuan-7B-Instruct-0124",
        moe=False,
        release_date="2025-01-24T10:00:00+00:00",
    )
    assert update_target(undated, [undated, dated], lambda _c: True).state == U
    assert update_target(dated, [undated, dated], lambda _c: True).target == undated


def test_outside_the_families_reads_none():
    for repo in ("microsoft/Phi-4", "mlx-community/Qwen3-4B-4bit", "nvidia/Cosmos-Reason1-7B"):
        assert update_target(Candidate(base_repo=repo, moe=False), [], lambda _c: True).state == X


@pytest.mark.parametrize(
    "repo, line, kind, version, date, preview",
    [
        ("google/medgemma-1.5-4b-it", "medgemma", "medical", (1, 5), None, False),
        ("google/medgemma-4b-it", "medgemma", "medical", (1,), None, False),
        ("google/shieldgemma-2-4b-it", "shieldgemma", "guard", (2,), None, False),
        ("google/functiongemma-270m-it", "functiongemma", "function", (1,), None, False),
        ("google/gemma-3n-E4B-it", "gemma", "general", (3,), None, False),
        ("meta-llama/Llama-Guard-3-8B", "llama-guard", "guard", (3,), None, False),
        ("meta-llama/LlamaGuard-7b", "llama-guard", "guard", (1,), None, False),
        ("meta-llama/Llama-4-Scout-17B-16E-Instruct", "llama", "general", (4,), None, False),
        ("zai-org/AutoGLM-Phone-9B", "autoglm", "agent", (1,), None, False),
        ("zai-org/GLM-4-9B-0414", "glm", "general", (4,), 414, False),
        ("deepseek-ai/deepseek-vl2-small", "deepseek-vl", "vision", (2,), None, False),
        ("deepseek-ai/DeepSeek-R1-0528", "deepseek-r", "general", (1,), 528, False),
        ("nvidia/Nemotron-3.5-Parse", "nemotron", "vision", (3, 5), None, False),
        ("ibm-granite/granite-docling-258M", "granite", "vision", None, None, False),
        ("ibm-granite/granite-4.0-h-small", "granite", "general", (4,), None, False),
        ("tencent/Hy3-preview", "hy", "general", (3,), None, True),
        ("deepseek-ai/DeepSeek-V3.2-Exp", "deepseek-v", "general", (3, 2), None, True),
        ("tencent/Hunyuan-MT-7B", "hy", "translation", (1,), None, False),
        ("nvidia/Nemotron-4-Mini-Hindi-4B-Instruct", "nemotron-4", "general", (4,), None, False),
        ("nvidia/Llama-3_3-Nemotron-Super-49B-v1_5", "nemotron", "general", (1, 5), None, False),
        ("meta-models/Muse-Glimmer-2", "muse", "general", (2,), None, False),
        ("tencent/Hunyuan-7B-Instruct", "hy", "general", (1,), None, False),
        (
            "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
            "mistral-small",
            "general",
            (3, 2),
            2506,
            False,
        ),
        ("mistralai/Mistral-7B-Instruct-v0.3", "mistral", "general", (0, 3), None, False),
        ("mistralai/Devstral-Small-2507", "devstral-small", "coder", (0,), 2507, False),
        ("moonshotai/Kimi-K2-Instruct-0905", "kimi-k", "general", (2,), 905, False),
        ("XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B", "mimo", "distill", (2, 6), None, False),
        ("XiaomiMiMo/MiMo-Embodied-7B", "mimo", "agent", (1,), None, False),
    ],
)
def test_lineage_of_a_name(repo, line, kind, version, date, preview):
    f = derive_lineage(repo)
    assert (f.line, f.kind, f.version, f.date, f.preview) == (line, kind, version, date, preview)


def test_a_preview_sorts_before_its_release_and_4_0_equals_4():
    assert (
        derive_lineage("tencent/Hy3-preview").generation_key
        < derive_lineage("tencent/Hy3").generation_key
    )
    assert derive_lineage("ibm-granite/granite-4.0-micro").version == (4,)


@pytest.mark.parametrize(
    "repo, size, total, moe_in_name",
    [
        ("google/gemma-4-E4B-it", 4.0, True, False),
        ("Qwen/Qwen3-30B-A3B-Instruct-2507", 30.0, True, True),
        ("meta-llama/Llama-4-Scout-17B-16E-Instruct", 17.0, False, True),
        ("mistralai/Mixtral-8x7B-Instruct-v0.1", 56.0, False, True),
        ("google/functiongemma-270m-it", 0.27, True, False),
        ("tencent/Hunyuan-A13B-Instruct", None, True, True),
        ("ibm-granite/granite-3.1-3b-a800m-instruct", 3.0, True, True),
    ],
)
def test_the_size_a_name_states(repo, size, total, moe_in_name):
    f = derive_lineage(repo)
    assert f.size_b == pytest.approx(size) if size else f.size_b is None
    assert (f.size_is_total, f.moe_in_name) == (total, moe_in_name)


def test_the_window_compares_total_parameters_when_the_name_gives_active_ones():
    scout = Candidate(
        base_repo="meta-llama/Llama-4-Scout-17B-16E-Instruct", moe=True, params_total_b=108.6
    )
    assert scout.compare_size() == pytest.approx(108.6)
    a3b = Candidate(base_repo="Qwen/Qwen3-30B-A3B", moe=True, params_total_b=30.5)
    assert a3b.compare_size() == 30.0


def test_fit_uses_the_measured_artifact_before_the_parameter_count():
    c = Candidate(base_repo="Qwen/Qwen3-8B", moe=False, params_total_b=8.2, artifact_size_bytes=6e9)
    assert c.effective_params_b() == pytest.approx(10.0)
    assert fits_window(c, 10.0 / FIT_GRACE)
    assert not fits_window(c, 9.0 / FIT_GRACE)
    assert not fits_window(Candidate(base_repo="x/y", moe=False), 100.0)
    # A 763B model measured at 9.9 GB (one file of a split GGUF) never fits 24B.
    split = Candidate(
        base_repo="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        moe=True,
        params_total_b=763.2,
        artifact_size_bytes=9_920_152_171,
    )
    assert split.effective_params_b() == pytest.approx(763.2 * 0.15 / 0.6)
    assert not fits_window(split, 24.2)


@pytest.mark.parametrize(
    "config, moe",
    [
        (None, None),
        ({"num_hidden_layers": 32}, False),
        ({"num_experts": 0}, False),
        ({"num_local_experts": 8}, True),
        ({"n_routed_experts": 256}, True),
        ({"text_config": {"num_experts": 128}}, True),
    ],
)
def test_moe_from_config(config, moe):
    assert moe_from_config(config) is moe


def test_build_catalog_facts_states_total_parameters_and_architecture():
    facts = build_catalog_facts(
        "meta-llama/Llama-4-Scout-17B-16E-Instruct",
        params_total=108_641_793_536,
        config=None,
        pipeline_tag="image-text-to-text",
        release_date="2025-04-02T00:00:00+00:00",
        downloads=10,
        likes=2,
    )
    assert facts == {
        "base_repo": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
        "family": "Llama",
        "line": "llama",
        "kind": "general",
        "generation": {"version": [4], "date": None, "preview": False},
        "size_b": 17.0,
        "params_total_b": 108.642,
        # Gated config: the name's expert count says MoE.
        "moe": True,
        "multimodal": True,
        "thinking": False,
        "lineup": "llama:general:moe",
        "release_date": "2025-04-02T00:00:00+00:00",
        "downloads": 10,
        "likes": 2,
    }
    other = build_catalog_facts(
        "microsoft/Phi-4",
        params_total=None,
        config={"num_hidden_layers": 40},
        pipeline_tag=None,
        release_date=None,
        downloads=None,
        likes=None,
    )
    assert (other["family"], other["moe"], other["lineup"]) == (None, False, None)


@pytest.mark.parametrize("fmt", ["mlx", "gguf"])
def test_bundled_snapshot_base_rows_get_a_line_and_generation(fmt):
    """At least 95 % of a bundled snapshot's base rows of the retained families
    get a line and a generation (the 1.6.0 T12 coverage criterion)."""
    rows = json.loads((SNAPSHOTS / f"catalog_snapshot_{fmt}.json").read_text())
    repos = sorted(
        {
            (r.get("catalog_facts") or {}).get("base_repo")
            or (r.get("generation_hints") or {}).get("base_repo")
            for r in rows
            if r["is_base"]
        }
        - {None}
    )
    in_family = [r for r in repos if derive_lineage(r).family]
    missing = [r for r in in_family if derive_lineage(r).generation_key is None]
    assert in_family and 1 - len(missing) / len(in_family) >= 0.95, missing
