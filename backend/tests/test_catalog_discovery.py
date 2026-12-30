"""What the catalog discovery keeps of the publishers' listings, on real repositories.

``MISSED`` is every chat repository of the foundation publishers that a discovery by
``pipeline_tag`` which rejects any declared quantization leaves out, as the Hub listed them
on 2026-12-30 (2,000 downloads or more): id, pipeline, downloads, declared relations.
"""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.database import seed
from src.database.catalog_classify import is_derivative
from src.database.seed import Database_Seeder, Model_Seeder

TEXT, IMAGE = "text-generation", "image-text-to-text"

# Why a repository is, or is not, a row of its own.
ROW = "a chat release"
SAME_MODEL = "the same model as a repository whose name states no format"
OF_A_CHAT = "made from a chat release of its publisher"
OF_ANOTHER = "made from another publisher's model"

MISSED = [
    # No pipeline tag.
    ("mistralai/Mistral-7B-Instruct-v0.3", None, 1368002, "finetune:mistralai/Mistral-7B-v0.3", ROW),
    ("mistralai/Ministral-8B-Instruct-2410", None, 289554, "", ROW),
    ("mistralai/Mixtral-8x7B-Instruct-v0.1", None, 262054, "finetune:mistralai/Mixtral-8x7B-v0.1", ROW),
    ("mistralai/Mistral-Small-3.1-24B-Instruct-2503", None, 179284, "finetune:mistralai/Mistral-Small-3.1-24B-Base-2503", ROW),
    ("mistralai/Mistral-Small-3.2-24B-Instruct-2506", None, 81231, "finetune:mistralai/Mistral-Small-3.1-24B-Base-2503", ROW),
    ("mistralai/Mistral-Small-24B-Instruct-2501", None, 74640, "finetune:mistralai/Mistral-Small-24B-Base-2501", ROW),
    ("mistralai/Ministral-3-8B-Instruct-2512-BF16", None, 71516, "finetune:mistralai/Ministral-3-8B-Base-2512", SAME_MODEL),
    ("mistralai/Mistral-Nemo-Instruct-2407", None, 60043, "finetune:mistralai/Mistral-Nemo-Base-2407", ROW),
    ("mistralai/Ministral-3-14B-Instruct-2512-BF16", None, 50075, "finetune:mistralai/Ministral-3-14B-Base-2512", SAME_MODEL),
    ("mistralai/Ministral-3-3B-Instruct-2512-BF16", None, 46288, "finetune:mistralai/Ministral-3-3B-Base-2512", SAME_MODEL),
    ("mistralai/Mixtral-8x22B-Instruct-v0.1", None, 17387, "finetune:mistralai/Mixtral-8x22B-v0.1", ROW),
    ("mistralai/Devstral-2-123B-Instruct-2512", None, 15243, "", ROW),
    ("mistralai/Mistral-Large-Instruct-2411", None, 13122, "", ROW),
    ("mistralai/Mistral-Small-Instruct-2409", None, 7725, "", ROW),
    ("mistralai/Mistral-Large-3-675B-Instruct-2512", None, 3543, "finetune:mistralai/Mistral-Large-3-675B-Base-2512", ROW),
    ("mistralai/Mistral-Large-Instruct-2407", None, 3357, "", ROW),
    ("zai-org/glm-4-9b-chat", None, 26813, "", ROW),
    ("zai-org/glm-4-9b-chat-1m", None, 12349, "", ROW),
    ("allenai/Olmo-3.1-32B-Instruct-SFT", None, 6192, "finetune:allenai/Olmo-3-1125-32B", ROW),
    # No pipeline tag, and released compressed: the declared parent is the pretrain.
    ("mistralai/Devstral-Small-2-24B-Instruct-2512", None, 295304, "quantized:mistralai/Mistral-Small-3.1-24B-Base-2503", ROW),
    ("mistralai/Ministral-3-14B-Instruct-2512", None, 129066, "quantized:mistralai/Ministral-3-14B-Base-2512", ROW),
    ("mistralai/Ministral-3-3B-Instruct-2512", None, 84877, "quantized:mistralai/Ministral-3-3B-Base-2512", ROW),
    ("mistralai/Ministral-3-8B-Instruct-2512", None, 53257, "quantized:mistralai/Ministral-3-8B-Base-2512", ROW),
    # Released compressed: the parent is a pretrain, named as one or as the release without
    # its chat suffix, or the same model.
    ("deepseek-ai/DeepSeek-V3.1", TEXT, 430115, "quantized:deepseek-ai/DeepSeek-V3.1-Base", ROW),
    ("deepseek-ai/DeepSeek-V3.1-Terminus", TEXT, 3883, "quantized:deepseek-ai/DeepSeek-V3.1-Base", ROW),
    ("deepseek-ai/DeepSeek-Math-V2", TEXT, 3007, "quantized:deepseek-ai/DeepSeek-Math-V2", ROW),
    ("HuggingFaceTB/SmolLM2-135M-Instruct", TEXT, 1112030, "quantized:HuggingFaceTB/SmolLM2-135M", ROW),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", TEXT, 228651, "quantized:HuggingFaceTB/SmolLM2-360M", ROW),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", TEXT, 213463, "quantized:HuggingFaceTB/SmolLM2-1.7B", ROW),
    ("HuggingFaceTB/SmolLM-135M-Instruct", TEXT, 35784, "quantized:HuggingFaceTB/SmolLM-135M", ROW),
    ("HuggingFaceTB/SmolLM-1.7B-Instruct", TEXT, 8759, "quantized:HuggingFaceTB/SmolLM-1.7B", ROW),
    ("HuggingFaceTB/SmolLM-360M-Instruct", TEXT, 6910, "quantized:HuggingFaceTB/SmolLM-360M", ROW),
    ("Amazon-FMR/Ergo", TEXT, 98411, "quantized:Amazon-FMR/Ergo-bf16", ROW),
    ("Amazon-FMR/Ergo-mxfp8", TEXT, 9364, "quantized:Amazon-FMR/Ergo-bf16", SAME_MODEL),
    # Another build of a chat release, or a model made from one.
    ("nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB", TEXT, 207463, "quantized:nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16", OF_A_CHAT),
    ("nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB", TEXT, 97727, "quantized:nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16", OF_A_CHAT),
    ("nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash", TEXT, 33497, "quantized:nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16-DFlash-NVFP4", OF_A_CHAT),
    ("nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB", IMAGE, 33384, "quantized:nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16", OF_A_CHAT),
    ("tiiuae/Falcon3-7B-Instruct-1.58bit", TEXT, 2059, "quantized:tiiuae/Falcon3-7B-Instruct", OF_A_CHAT),
    ("meta-models/Muse-Glimmer-1.5-30B-ExecuTorch", IMAGE, 142222, "quantized:meta-models/Muse-Glimmer-1.5-30B", OF_A_CHAT),
    ("meta-models/Muse-Glimmer-30B-ExecuTorch-PTE", IMAGE, 2516, "quantized:meta-models/Muse-Glimmer-30B", OF_A_CHAT),
    ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", IMAGE, 861211, "quantized:HuggingFaceTB/SmolVLM-500M-Instruct", OF_A_CHAT),
    ("HuggingFaceTB/SmolVLM-256M-Instruct", IMAGE, 226563, "quantized:HuggingFaceTB/SmolLM2-135M-Instruct", OF_A_CHAT),
    ("HuggingFaceTB/SmolVLM-500M-Instruct", IMAGE, 157615, "quantized:HuggingFaceTB/SmolLM2-360M-Instruct", OF_A_CHAT),
    ("HuggingFaceTB/SmolVLM2-256M-Video-Instruct", IMAGE, 42121, "quantized:HuggingFaceTB/SmolVLM-256M-Instruct", OF_A_CHAT),
    ("HuggingFaceTB/SmolVLM-Instruct", IMAGE, 16270, "quantized:HuggingFaceTB/SmolLM2-1.7B-Instruct", OF_A_CHAT),
    ("nvidia/Qwen3.8-Flash-Next-FP4-Local", IMAGE, 28052, "quantized:Qwen/Qwen3.8-Flash-Next", OF_ANOTHER),
    ("nvidia/GLM-5.3-Flash-FP4-Local", IMAGE, 4367, "quantized:zai-org/GLM-5.3-Flash", OF_ANOTHER),
    ("nvidia/Eagle2.5-8B", IMAGE, 14351, "merge:Qwen/Qwen2.5-7B-Instruct merge:google/siglip2-so400m-patch16-512", OF_ANOTHER),
    ("nvidia/Eagle2-1B", IMAGE, 2129, "merge:Qwen/Qwen2.5-0.5B-Instruct merge:google/paligemma-3b-mix-448", OF_ANOTHER),
    ("HuggingFaceTB/qwen3-1.7b-gsm8k-sft", TEXT, 6229, "quantized:Qwen/Qwen3-1.7B", OF_ANOTHER),
    ("MiniMaxAI/MiniMax-H3-Image-PE", TEXT, 5145, "quantized:Qwen/Qwen3.8-27B", OF_ANOTHER),
]  # fmt: skip

# The untagged releases whose config.json describes a vision tower, and those without a
# readable one (Large 3 ships none, Large 2407 is gated).
VISION = {
    "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    "mistralai/Devstral-Small-2-24B-Instruct-2512",
    "mistralai/Ministral-3-14B-Instruct-2512",
    "mistralai/Ministral-3-3B-Instruct-2512",
    "mistralai/Ministral-3-8B-Instruct-2512",
}
NO_CONFIG = {
    "mistralai/Mistral-Large-3-675B-Instruct-2512",
    "mistralai/Mistral-Large-Instruct-2407",
}


def _tags(relations):
    return [f"base_model:{relation}" for relation in relations.split()]


def _repo(
    repo,
    pipeline,
    downloads,
    relations="",
    tags=("conversational",),
    created=2025,
    architecture=None,
    template=False,
    files=(),
):
    # The Hub gives an untagged repository no `conversational` tag either.
    chat = list(tags) if pipeline else []
    return SimpleNamespace(
        id=repo,
        pipeline_tag=pipeline,
        downloads=downloads,
        tags=_tags(relations) + chat,
        created_at=datetime(created, 1, 1, tzinfo=timezone.utc),
        config={
            "architectures": [architecture] if architecture else None,
            **({"chat_template_jinja": "{{ messages }}"} if template else {}),
        },
        siblings=[SimpleNamespace(rfilename=f) for f in ("config.json", *files)],
    )


# What each name of ``expand`` puts on a listed repository.
_EXPANDED = {
    "safetensors": "safetensors",
    "cardData": "card_data",
    "tags": "tags",
    "pipeline_tag": "pipeline_tag",
    "gated": "gated",
    "downloads": "downloads",
    "createdAt": "created_at",
    "config": "config",
    "siblings": "siblings",
}


def _served(m, expand):
    """The repository as the Hub returns it: what was not asked for is None."""
    asked = {_EXPANDED[name] for name in expand}
    fields = {f: getattr(m, f, None) if f in asked else None for f in _EXPANDED.values()}
    return SimpleNamespace(id=m.id, **fields)


class _Hub:
    """The listings of a publisher, as the Hub filters, sorts and cuts them."""

    def __init__(self, repos):
        self.repos = repos
        self.listings = []

    def list_models(self, *, author, sort, limit, expand, pipeline_tag=None):
        self.listings.append((pipeline_tag, sort))
        found = [
            m
            for m in self.repos
            if m.id.startswith(f"{author}/") and pipeline_tag in (None, m.pipeline_tag)
        ]
        found = sorted(found, key=lambda m: getattr(m, sort), reverse=True)[:limit]
        return [_served(m, expand) for m in found]


@pytest.fixture
def configs_read(monkeypatch):
    """The ids whose config.json the discovery reads."""
    read = []

    def config_of(repo, _api):
        read.append(repo)
        if repo in NO_CONFIG:
            return None
        return {"vision_config": {}} if repo in VISION else {"num_hidden_layers": 32}

    monkeypatch.setattr(seed, "capture_model_config", config_of)
    return read


def _discover(repos, org, **quotas):
    hub = _Hub(repos)
    found = Model_Seeder(db=None, hf_api=hub).discover_instruct_models(org, "x", **quotas)
    return {c.link: c for c in found}, hub


def test_every_missed_repository_gets_its_verdict(configs_read):
    repos = [_repo(*case[:4]) for case in MISSED]
    found = set()
    for org, _type in Database_Seeder.FOUNDATION_ORGS:
        found |= set(_discover(repos, org)[0])
    wrong = [(case[0], case[4]) for case in MISSED if (case[0] in found) != (case[4] == ROW)]
    assert wrong == []


@pytest.mark.parametrize(
    "repo, relations, why", [(c[0], c[3], c[4]) for c in MISSED], ids=[c[0] for c in MISSED]
)
def test_only_a_build_of_another_chat_model_is_a_derivative(repo, relations, why):
    assert is_derivative(repo, _tags(relations)) is (why in (OF_A_CHAT, OF_ANOTHER))


def test_every_declared_parent_must_be_the_release_s_own_pretrain():
    own, other = "quantized:org/Model-7B-Base", "merge:other/Model-7B-Base"
    assert not is_derivative("org/Model-7B-Instruct", _tags(own))
    assert is_derivative("org/Model-7B-Instruct", _tags(f"{own} {other}"))
    # Another publisher's pretrain is another publisher's model.
    assert is_derivative("org/Model-7B-Instruct", _tags(other))


def test_an_untagged_release_is_text_or_vision_by_its_config(configs_read):
    found, _hub = _discover([_repo(*case[:4]) for case in MISSED], "mistralai")
    assert {link for link, c in found.items() if c.pipeline_tag == IMAGE} == VISION
    assert {link for link, c in found.items() if c.category == "vision"} == VISION
    # Nothing says what these two read: unknown, not text.
    assert {link for link, c in found.items() if c.pipeline_tag is None} == NO_CONFIG


def test_the_untagged_pass_costs_one_listing_and_one_config_per_release(configs_read):
    repos = [
        _repo("org/Tagged-8B-Instruct", TEXT, 9000),
        _repo("org/Untagged-8B-Instruct", None, 8000),
        _repo("org/Untagged-8B", None, 8000),  # a pretrain
        _repo("org/Untagged-8B-Instruct-GGUF", None, 8000),
        _repo("org/Rare-8B-Instruct", None, 10),
    ]
    found, hub = _discover(repos, "org")
    assert set(found) == {"org/Tagged-8B-Instruct", "org/Untagged-8B-Instruct"}
    assert [listing for listing in hub.listings if listing[0] is None] == [(None, "downloads")]
    assert configs_read == ["org/Untagged-8B-Instruct"]


def test_the_untagged_releases_have_quotas_of_their_own(configs_read):
    tagged = [_repo(f"org/Tagged-{i}-Instruct", TEXT, 9000 - i) for i in range(5)]
    untagged = [_repo(f"org/Untagged-{i}-Instruct", None, 99_000 - i) for i in range(5)]
    found, _hub = _discover(tagged + untagged, "org", top_n=3, missed_top_n=3, fresh_top_n=0)
    assert list(found) == [m.id for m in tagged[:3] + untagged[:3]]


def test_the_missed_releases_have_more_places_than_the_listed_ones(configs_read):
    """One publisher alone, Mistral, has more releases without a pipeline than the listed
    passes' 14 text and 8 vision places."""
    facts = {"tags": (), "template": True, "architecture": "LlamaForCausalLM"}
    repos = [
        # Two names per place: beside its chat release, a name without the suffix is a pretrain.
        _repo(f"org/{kind}-{name}-{i}{suffix}", pipeline, 9000 - i, **extra)
        for kind, pipeline in (("Text", TEXT), ("Vision", IMAGE))
        for name, suffix, extra in (("Listed", "-Instruct", {}), ("Missed", "", facts))
        for i in range(20)
    ]
    found, _hub = _discover(repos, "org", fresh_top_n=0)
    places = Counter((c.pipeline_tag, link.endswith("-Instruct")) for link, c in found.items())
    assert places == {(TEXT, True): 14, (IMAGE, True): 8, (TEXT, False): 16, (IMAGE, False): 16}


def test_the_newest_untagged_releases_pass_beside_the_downloaded_ones(configs_read):
    old = [_repo(f"org/Old-{i}-Instruct", None, 900_000 - i) for i in range(4)]
    new = _repo("org/New-Instruct", None, 60_000, created=2026)
    rare = _repo("org/Newer-Instruct", None, 40_000, created=2027)
    found, _hub = _discover([*old, new, rare], "org", missed_top_n=2, fresh_top_n=1)
    assert list(found) == [old[0].id, old[1].id, new.id]


def test_a_repository_without_a_creation_date_is_taken_as_the_oldest(configs_read):
    old = [_repo(f"org/Old-{i}-Instruct", None, 900_000 - i) for i in range(2)]
    undated = _repo("org/Undated-Instruct", None, 800_000)
    undated.created_at = None
    new = _repo("org/New-Instruct", None, 60_000, created=2026)
    found, _hub = _discover([*old, undated, new], "org", missed_top_n=1, fresh_top_n=1)
    assert list(found) == [old[0].id, new.id]


def test_the_one_listing_reaches_past_the_pages_of_the_others(configs_read):
    popular = [_repo(f"org/Tool-{i}-GGUF", None, 900_000 - i) for i in range(100)]
    release = _repo("org/Release-8B-Instruct", None, 5000)
    assert list(_discover([*popular, release], "org")[0]) == [release.id]


def test_an_unlabelled_repository_of_another_task_stays_out(configs_read):
    facts = {"tags": (), "template": True, "architecture": "LlamaForCausalLM"}
    repos = [_repo("org/Model-8B", "text-to-speech", 9000, **facts)]
    assert _discover(repos, "org")[0] == {}


@pytest.mark.parametrize(
    "name, relations, kept",
    [
        ("Model-9B", "finetune:org/Model-9B-SFT", True),
        ("Model-9B", "finetune:other/Model-9B", False),
        ("Model-9B", "finetune:org/Model-9B-SFT finetune:other/Model-9B", False),
        ("Model-Prover-7B", "", False),
        ("Improver-7B", "", True),
    ],
)
def test_an_unlabelled_release_is_neither_another_s_finetune_nor_a_prover(
    configs_read, name, relations, kept
):
    facts = {"tags": (), "template": True, "architecture": "LlamaForCausalLM"}
    found, _hub = _discover([_repo(f"org/{name}", TEXT, 9000, relations, **facts)], "org")
    assert bool(found) is kept


def test_a_labelled_release_may_be_a_finetune_of_another_publisher_s_model(configs_read):
    repo = _repo("org/Model-Prover-7B-Instruct", TEXT, 9000, "finetune:other/Model-7B")
    assert list(_discover([repo], "org")[0]) == [repo.id]


@pytest.mark.parametrize("token", ["DFlash", "DFlash2", "DSpine", "DSpine2", "EAGLE"])
def test_a_draft_model_is_no_release(configs_read, token):
    repos = [
        _repo(f"org/Model-8B-Instruct-{token}", TEXT, 9000),
        # NVIDIA's Eagle2 is a vision model, not a draft.
        _repo("org/Eagle2.5-8B", IMAGE, 9000),
    ]
    assert list(_discover(repos, "org")[0]) == ["org/Eagle2.5-8B"]


@pytest.mark.parametrize("pipeline", [TEXT, None])
def test_the_name_without_a_format_is_the_row_whatever_the_downloads(configs_read, pipeline):
    repos = [
        _repo("org/Model-8B-Instruct-BF16", pipeline, 90_000),
        _repo("org/Other-8B-Instruct", pipeline, 80_000),
        # Under the floor, and past the quota: the model is in, this is its name.
        _repo("org/Model-8B-Instruct", pipeline, 500),
    ]
    found, _hub = _discover(repos, "org", top_n=2)
    assert list(found) == ["org/Model-8B-Instruct", "org/Other-8B-Instruct"]


def test_a_model_released_under_a_format_name_alone_stays(configs_read):
    found, _hub = _discover([_repo("nvidia/Nemotron-3-Nano-4B-BF16", TEXT, 9000)], "nvidia")
    assert list(found) == ["nvidia/Nemotron-3-Nano-4B-BF16"]


# ============ Releases the Hub does not label ============

# Every repository of the publishers' chat pipelines, or without a pipeline, that the Hub
# tags no `conversational` and whose name has no chat suffix (2,000 downloads or more,
# 2026-12-30), each with the verdict read from its listing and why.
UNLABELLED = json.loads(
    (Path(__file__).parent / "fixtures" / "hub_unlabelled_repos.json").read_text(encoding="utf-8")
)


def _unlabelled(case):
    return _repo(
        case["repo"],
        case["pipeline"],
        case["downloads"],
        " ".join(case.get("relations", [])),
        tags=(),
        architecture=case.get("architecture"),
        template=case.get("template", False),
        files=case.get("files", ()),
    )


def test_every_unlabelled_repository_gets_its_verdict(configs_read):
    kept, cases = set(), {}
    for case in UNLABELLED:
        cases.setdefault(case["repo"].split("/")[0], []).append(case)
    for org, listed in cases.items():
        siblings = {c["chat_sibling"] for c in listed if "chat_sibling" in c}
        repos = [_unlabelled(c) for c in listed] + [_repo(s, TEXT, 1) for s in siblings]
        kept |= set(_discover(repos, org, missed_top_n=99, missed_vision_top_n=99)[0])
    assert kept == {c["repo"] for c in UNLABELLED if c["verdict"] == "kept"}
    # The newest generations of the retained families are among them.
    assert {
        "deepseek-ai/DeepSeek-V3.2",
        "deepseek-ai/DeepSeek-V4-Flash",
        "deepseek-ai/DeepSeek-V4-Pro",
        "Qwen/Qwen4-35B-A3B",
        "mistralai/Mistral-Small-4-119B-2603",
        "mistralai/Mistral-Medium-3.5-128B",
        "mistralai/Magistral-Small-2509",
        "mistralai/Ministral-3-8B-Reasoning-2512",
        "mistralai/Devstral-Small-2507",
    } <= kept


CAUSAL = {"architecture": "LlamaForCausalLM"}


@pytest.mark.parametrize(
    "facts, kept",
    [
        ({"template": True}, True),
        ({"files": ["chat_template.jinja"]}, True),
        ({"files": ["tokenizer-compat/chat_template.jinja"]}, True),
        ({"files": ["encoding/encoding_dsv4.py"]}, True),
        ({"files": ["SYSTEM_PROMPT.txt"]}, True),
        ({}, False),
        ({"files": ["encoding/README.md", "my_encoding_notes.txt"]}, False),
        ({"template": True, "architecture": "Qwen3DSparkModel"}, False),
        ({"template": True, "architecture": None}, False),
    ],
)
def test_an_unlabelled_release_ships_a_conversation_format(configs_read, facts, kept):
    found, _hub = _discover([_repo("org/Model-8B", TEXT, 9000, tags=(), **CAUSAL | facts)], "org")
    assert bool(found) is kept


def test_a_template_does_not_make_a_chat_release_of_a_pretrain(configs_read):
    """Qwen's pretrains carry their chat sibling's template."""
    facts = {"tags": (), "template": True, **CAUSAL}
    pretrain = _repo("org/Model-8B", TEXT, 9000, **facts)
    named = _repo("org/Other-8B-Base", TEXT, 9000, **facts)
    # Even a sibling too rare to be a row says which of the two is the pretrain.
    sibling = _repo("org/Model-8B-Instruct", TEXT, 5)
    assert _discover([pretrain, named, sibling], "org")[0] == {}
    assert set(_discover([pretrain, named], "org")[0]) == {"org/Model-8B"}


def test_the_unlabelled_releases_displace_nothing_and_cost_no_read(configs_read):
    labelled = [_repo(f"org/Chat-{i}-Instruct", TEXT, 9000 - i) for i in range(3)]
    unlabelled = _repo("org/Newest-8B", TEXT, 99_000, tags=(), template=True, **CAUSAL)
    found, hub = _discover([*labelled, unlabelled], "org", top_n=2, fresh_top_n=0)
    assert list(found) == ["org/Chat-0-Instruct", "org/Chat-1-Instruct", "org/Newest-8B"]
    assert hub.listings.count((None, "downloads")) == 1
    assert configs_read == []
