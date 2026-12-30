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
    is_newer,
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
    # The first medgemma states no version: never guessed, so nothing is judged.
    ("google/medgemma-4b-it", 16, X, None),
    ("google/shieldgemma-9b", 16, X, None),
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
    ("nvidia/Nemotron-Mini-4B-Instruct", 16, X, None),
    ("nvidia/Llama-3.1-Nemotron-Nano-8B-v1", 16, A, "nvidia/NVIDIA-Nemotron-Nano-9B-v2"),
    ("openai/gpt-oss-20b", 16, X, None),
    # Hunyuan names state no version: never guessed.
    ("tencent/Hunyuan-7B-Instruct", 16, X, None),
    # A preview updates to its final release.
    ("tencent/Hy3-preview", 512, A, "tencent/Hy3"),
    ("XiaomiMiMo/MiMo-7B-RL", 16, X, None),
    ("mistralai/Ministral-3-8B-Instruct-2512", 16, U, None),
    ("mistralai/Mistral-7B-Instruct-v0.2", 16, A, "mistralai/Mistral-7B-Instruct-v0.3"),
    # Ministral is another line than Mistral: the last Mistral 7B is up to date.
    ("mistralai/Mistral-7B-Instruct-v0.3", 16, U, None),
    # Ministral 3 follows the first Ministral, whose name states a date and no version.
    ("mistralai/Ministral-8B-Instruct-2410", 16, A, "mistralai/Ministral-3-8B-Instruct-2512"),
    (
        "mistralai/Mistral-Small-Instruct-2409",
        32,
        A,
        "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    ),
    (
        "mistralai/Mistral-Small-24B-Instruct-2501",
        32,
        A,
        "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    ),
    # Mistral Small 4 is a mixture of experts.
    ("mistralai/Mistral-Small-3.2-24B-Instruct-2506", 512, N, None),
    ("mistralai/Mistral-Nemo-Instruct-2407", 16, U, None),
    ("mistralai/Devstral-Small-2-24B-Instruct-2512", 32, U, None),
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
    data = json.loads((FIXTURES / "catalog_update_cases.json").read_text(encoding="utf-8"))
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
    """An MMDD suffix carries no year: -1017 (2025) predates -0115 (2026)."""
    autumn = Candidate(
        base_repo="deepseek-ai/DeepSeek-V3-1017",
        moe=True,
        params_total_b=671,
        release_date="2025-10-17T10:00:00Z",
    )
    winter = Candidate(
        base_repo="deepseek-ai/DeepSeek-V3-0115",
        moe=True,
        params_total_b=671,
        release_date="2026-01-15T10:00:00+00:00",
    )
    assert update_target(winter, [autumn, winter], lambda _c: True).state == U
    assert update_target(autumn, [autumn, winter], lambda _c: True).target == winter


def test_the_unlabelled_generations_are_targets_of_their_lines():
    """DeepSeek V3.2 and V4, Qwen4 and Mistral Small 4 state no chat label on the Hub: once in
    the catalog, each takes its place in its line."""

    def row(repo, total, created, moe=True):
        return Candidate(base_repo=repo, moe=moe, params_total_b=total, release_date=created)

    v3 = row("deepseek-ai/DeepSeek-V3", 684.5, "2024-12-25")
    v32 = row("deepseek-ai/DeepSeek-V3.2", 685.4, "2025-12-01")
    flash = row("deepseek-ai/DeepSeek-V4-Flash", 290.9, "2026-04-22")
    pro = row("deepseek-ai/DeepSeek-V4-Pro", 1598.8, "2026-04-22")
    catalog = [v3, v32, flash, pro]

    def target(installed, among, fits=lambda _c: True):
        verdict = update_target(installed, among, fits)
        return verdict.state, verdict.target and verdict.target.base_repo

    # V4 Flash is under three quarters of V3's size, V4 Pro over twice: V3.2 stays the target.
    assert target(v3, catalog) == (A, v32.base_repo)
    assert target(v32, catalog) == (N, None)
    dated = row("deepseek-ai/DeepSeek-V4-Flash-0731", 304.0, "2026-07-31")
    assert target(flash, [*catalog, dated]) == (A, dated.base_repo)

    qwen4 = row("Qwen/Qwen4-35B-A3B", 57.0, "2026-12-03")
    assert target(row("Qwen/Qwen3-30B-A3B", 30.5, "2025-04-28"), [qwen4]) == (A, qwen4.base_repo)
    dense = row("Qwen/Qwen3-32B", 32.8, "2025-04-28", moe=False)
    assert target(dense, [dense, qwen4]) == (N, None)

    small4 = row("mistralai/Mistral-Small-4-119B-2603", 119.4, "2026-03-16")
    small32 = row("mistralai/Mistral-Small-3.2-24B-Instruct-2506", 24.0, "2025-06-19", moe=False)
    assert target(small32, [small32, small4]) == (N, None)


def test_outside_the_families_reads_none():
    for repo in ("microsoft/Phi-4", "mlx-community/Qwen3-4B-4bit", "nvidia/Cosmos-Reason1-7B"):
        assert update_target(Candidate(base_repo=repo, moe=False), [], lambda _c: True).state == X


@pytest.mark.parametrize(
    "repo, line, kind, version, date, preview",
    [
        ("google/medgemma-1.5-4b-it", "medgemma", "medical", (1, 5), None, False),
        ("google/medgemma-4b-it", "medgemma", "medical", None, None, False),
        ("google/shieldgemma-2-4b-it", "shieldgemma", "guard", (2,), None, False),
        ("google/functiongemma-270m-it", "functiongemma", "function", None, None, False),
        ("google/gemma-3n-E4B-it", "gemma", "general", (3,), None, False),
        ("meta-llama/Llama-Guard-3-8B", "llama-guard", "guard", (3,), None, False),
        ("meta-llama/LlamaGuard-7b", "llama-guard", "guard", None, None, False),
        ("meta-llama/Llama-4-Scout-17B-16E-Instruct", "llama", "general", (4,), None, False),
        ("zai-org/AutoGLM-Phone-9B", "autoglm", "agent", None, None, False),
        ("zai-org/GLM-4-9B-0414", "glm", "general", (4,), 414, False),
        ("deepseek-ai/deepseek-vl2-small", "deepseek-vl", "vision", (2,), None, False),
        ("deepseek-ai/DeepSeek-R1-0528", "deepseek-r", "general", (1,), 528, False),
        ("nvidia/Nemotron-3.5-Parse", "nemotron", "vision", (3, 5), None, False),
        ("ibm-granite/granite-docling-258M", "granite", "vision", None, None, False),
        ("ibm-granite/granite-4.0-h-small", "granite", "general", (4,), None, False),
        ("tencent/Hy3-preview", "hy", "general", (3,), None, True),
        ("deepseek-ai/DeepSeek-V3.2-Exp", "deepseek-v", "general", (3, 2), None, True),
        ("tencent/Hunyuan-MT-7B", "hy", "translation", None, None, False),
        (
            "nvidia/Nemotron-4-Mini-Hindi-4B-Instruct",
            "nemotron-4-hindi",
            "general",
            (4,),
            None,
            False,
        ),
        ("nvidia/Llama-3_3-Nemotron-Super-49B-v1_5", "nemotron", "general", (1, 5), None, False),
        ("meta-models/Muse-Glimmer-2", "muse", "general", (2,), None, False),
        ("tencent/Hunyuan-7B-Instruct", "hy", "general", None, None, False),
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
        ("XiaomiMiMo/MiMo-Embodied-7B", "mimo", "agent", None, None, False),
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
def test_bundled_snapshot_base_rows_get_a_line_and_kind(fmt):
    """Every base row of a retained family gets a line and a kind; a version
    only when its name states one (about 84 % of them: gpt-oss, the first
    medgemma, Hunyuan-*-Instruct, Kimi-VL or Muse-Glimmer-30B state none)."""
    rows = json.loads((SNAPSHOTS / f"catalog_snapshot_{fmt}.json").read_text(encoding="utf-8"))
    lineages = [derive_lineage(r["catalog_facts"]["base_repo"]) for r in rows]
    in_family = [f for f in lineages if f.family]
    assert in_family and all(f.line and f.kind for f in in_family)


@pytest.mark.parametrize(
    "repo",
    [
        "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
        "nvidia/Nemotron-Mini-4B-Instruct",
        "openai/gpt-oss-20b",
        "google/medgemma-4b-it",
        "google/gemma-7b-it",
        "XiaomiMiMo/MiMo-7B-RL",
        "tencent/Hunyuan-7B-Instruct",
        "moonshotai/Kimi-VL-A3B-Instruct",
        "meta-models/Muse-Glimmer-30B",
        "Amazon-FMR/Ergo",
        "deepseek-ai/deepseek-coder-6.7b-instruct",
        "meta-llama/LlamaGuard-7b",
        "zai-org/AutoGLM-Phone-9B",
        "mistralai/Mistral-Large-Instruct",
    ],
)
def test_a_version_the_name_does_not_state_is_never_guessed(repo):
    f = derive_lineage(repo)
    assert f.version is None and f.generation_key is None
    me = Candidate(base_repo=repo, moe=False, params_total_b=8.0)
    assert update_target(me, [me], lambda _c: True).state == X


def test_a_lab_release_is_not_of_the_main_lineup():
    assert derive_lineage("nvidia/Nemotron-Labs-Cascade-3-30B-A3B").kind == "lab"
    assert derive_lineage("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16").kind == "general"


@pytest.mark.parametrize("fmt", ["mlx", "gguf"])
def test_bundled_snapshot_kinds_are_the_ones_the_name_rules_give(fmt):
    """The Models page reads the stored kind: it must be the current rules'."""
    rows = json.loads((SNAPSHOTS / f"catalog_snapshot_{fmt}.json").read_text(encoding="utf-8"))
    for facts in (r["catalog_facts"] for r in rows):
        assert facts["kind"] == derive_lineage(facts["base_repo"]).kind, facts["base_repo"]


def test_a_target_is_never_released_before_the_installed_model():
    """Cascade (created 2026-12) reads an older Nemotron version than
    Lightning (2026-08): whatever the names say, an older release is never
    newer."""
    cascade = Candidate(
        base_repo="nvidia/NVIDIA-Nemotron-3-Super-30B-A3B",
        moe=True,
        release_date="2026-12-18T10:00:00Z",
    )
    lightning = Candidate(
        base_repo="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B",
        moe=True,
        release_date="2026-08-01T10:00:00Z",
    )
    assert not is_newer(lightning, cascade)
    assert update_target(cascade, [cascade, lightning], lambda _c: True).state == U


def test_creation_times_compare_in_utc():
    late_evening = Candidate(
        base_repo="mistralai/Devstral-Small-2507",
        moe=False,
        release_date="2025-07-01T23:30:00-05:00",
    )
    next_morning = Candidate(
        base_repo="mistralai/Devstral-Small-2508",
        moe=False,
        release_date="2025-07-02T01:00:00+00:00",
    )
    # 23:30 at -05:00 is 04:30 UTC on 2 July: later than 01:00 UTC.
    assert not is_newer(next_morning, late_evening)


def test_an_update_never_loses_image_input():
    seen = Candidate(
        base_repo="google/gemma-3-4b-it", moe=False, multimodal=True, params_total_b=4.3
    )
    text_only = Candidate(base_repo="google/gemma-4-E4B-it", moe=False, multimodal=False)
    unknown = Candidate(base_repo="google/gemma-4-4b-it", moe=False, multimodal=None)
    assert update_target(seen, [seen, text_only, unknown], lambda _c: True).state == N
    multimodal = Candidate(base_repo="google/gemma-4-E4B-it", moe=False, multimodal=True)
    assert update_target(seen, [seen, multimodal], lambda _c: True).target == multimodal


@pytest.mark.parametrize(
    "repo, line, kind",
    [
        ("google/gemma-2-2b-jpn-it", "gemma-jpn", "general"),
        ("ibm-granite/granite-vision-3.3-2b-chart2csv-preview", "granite", "task"),
    ],
)
def test_a_language_or_task_variant_keeps_its_own_lineup(repo, line, kind):
    f = derive_lineage(repo)
    assert (f.line, f.kind) == (line, kind)


def test_the_reasoning_setting_only_breaks_ties():
    """Decided rule: an instruct checkpoint whose only newer release of its size
    thinks always is offered it, whatever the reasoning setting."""
    instruct = Candidate(base_repo="moonshotai/Kimi-K2-Instruct", moe=True, params_total_b=1026)
    thinking = Candidate(base_repo="moonshotai/Kimi-K2.5-Thinking", moe=True, params_total_b=1026)
    verdict = update_target(instruct, [instruct, thinking], lambda _c: True, prefer_thinking=False)
    assert verdict.target == thinking


def test_an_installed_size_nobody_knows_reads_none():
    me = Candidate(base_repo="Qwen/Qwen3-Next", moe=False)
    newer = Candidate(base_repo="Qwen/Qwen3.5-9B", moe=False, params_total_b=9.0)
    assert derive_lineage("Qwen/Qwen3-Next").generation_key is not None
    assert update_target(me, [me, newer], lambda _c: True).state == X


def test_an_implausible_hub_total_is_stored_as_missing():
    facts = build_catalog_facts(
        "zai-org/AutoGLM-Phone-9B",
        params_total=1_000_000,  # 0.001 B for a 9B model
        config={"num_hidden_layers": 40},
        pipeline_tag=None,
        release_date=None,
        downloads=None,
        likes=None,
    )
    assert facts["params_total_b"] is None


def _snapshot_candidates(fmt):
    rows = json.loads((SNAPSHOTS / f"catalog_snapshot_{fmt}.json").read_text(encoding="utf-8"))
    out = []
    for row in rows:
        f = row["catalog_facts"]
        out.append(
            Candidate(
                base_repo=f["base_repo"],
                moe=f["moe"],
                params_total_b=f["params_total_b"],
                param_size=row["param_size"],
                artifact_size_bytes=row["artifact_size_bytes"],
                multimodal=f["multimodal"],
                downloads=f["downloads"],
                release_date=f["release_date"],
            )
        )
    return out


@pytest.mark.parametrize("fmt", ["mlx", "gguf"])
def test_every_update_the_bundled_snapshot_offers_holds_the_invariants(fmt):
    """Every row of a shipped snapshot taken as installed, on a computer
    where everything fits: no target released before the installed model, in
    another family, line or architecture, a preview, a text-only model for a
    multimodal one, or another kind (but vision to a multimodal general)."""
    catalog = _snapshot_candidates(fmt)
    broken = []
    for me in catalog:
        verdict = update_target(me, catalog, lambda _c: True)
        t = verdict.target
        if t is None:
            continue
        a, b = me.lineage, t.lineage
        if (
            (me.release_date and t.release_date and t.release_date < me.release_date)
            or (a.family, a.line) != (b.family, b.line)
            or t.moe != me.moe
            or b.preview
            or (me.multimodal and not t.multimodal)
            or not (a.kind == b.kind or (a.kind == "vision" and b.kind == "general"))
        ):
            broken.append((me.base_repo, t.base_repo))
    assert broken == []


@pytest.mark.parametrize("fmt", ["mlx", "gguf"])
def test_no_bundled_row_shows_a_download_lighter_than_any_quant(fmt):
    """No row shows a download under 0.15 GB per billion
    parameters (about 1.2 bits per weight): that measures an adapter, a draft
    or a patch (#922), never a real quant, and the build leaves it out."""
    rows = json.loads((SNAPSHOTS / f"catalog_snapshot_{fmt}.json").read_text(encoding="utf-8"))
    light = []
    for row in rows:
        total = (row.get("catalog_facts") or {}).get("params_total_b") or row["param_size"]
        size = row.get("artifact_size_bytes")
        if size and total and size / 1e9 < 0.15 * total:
            light.append((row["link"], round(size / 1e9, 2), total))
    assert light == []


def test_the_fit_constants_are_the_frontend_ones():
    js = (SNAPSHOTS.parents[2] / "frontend" / "src" / "utils" / "hardwareFit.js").read_text(
        encoding="utf-8"
    )
    assert f"GB_PER_BILLION_PARAMS_Q4 = {GB_PER_BILLION_PARAMS_Q4}" in js
    assert f"paramSize <= max * {FIT_GRACE}" in js
