"""Every consumer of an image's cost reads its real cost, as sent (§8.2).

Five consumers: the compaction counter, the output budget, the ``/context``
gauge (and the amber-warning projection it shares), the refusal of a message
too long on its own, and the first-token budget. Each reads the cost stored in
the user message (``additional_kwargs["erudi_image_costs"]``), recomputed by
the loaded model's formula when it was stored for another family, and counts
what the middlewares really send: an image the stale-image strip turns into
an ``[image]`` marker counts as that marker, and so does every image of a
text-only model. The text ratio is learnt on requests without a new image,
and the server's usage corrects the formula of each new image.
"""

from __future__ import annotations

import base64
import io
import json
import functools
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agents import chat_model as chat_model_module
from src.agents import runner as runner_module
from src.agents.chat_model import (
    estimate_prompt_tokens,
    first_chunk_budget_s,
)
from src.agents.output_budget import compute_output_budget, estimate_prompt
from src.agents.runner import AgentRunner, GenParams, project_next_request, real_token_count
from src.agents.token_accounting import (
    REQUEST_EST_KEY,
    REQUEST_FIRST_HOP_KEY,
    REQUEST_HAS_IMAGES_KEY,
    alone_share,
    hop_ratio,
)
from src.core import config
from src.engines.base_engine import BaseEngine

pytestmark = pytest.mark.unit

_CONFIGS = json.loads(
    (Path(__file__).parent / "fixtures" / "image_token_configs.json").read_text(encoding="utf-8")
)
# The user message's stored costs (``src.agents.image_costs.IMAGE_COSTS_KWARG``).
IMAGE_COSTS_KWARG = "erudi_image_costs"


def _rule(name):
    from src.engines.image_tokens import rule_from_hf_configs

    entry = _CONFIGS[name]
    return rule_from_hf_configs(
        entry["config"], entry["preprocessor_config"], entry["processor_config"]
    )


@functools.lru_cache(maxsize=None)
def _qwen3():
    return _rule("qwen3_vl")


def _pricer(rule=None):
    from src.agents.image_costs import ImagePricer

    return ImagePricer(rule)


# The family names of the fixture rules (what a stored cost names).
QWEN3_FAMILY = "mlx:qwen3_vl:grid:32:65536:16777216"
GEMMA3_FAMILY = "mlx:gemma3:fixed:256"
# A 4000 x 3000 phone photo, read at 2000 x 1500 on Qwen3-VL (MLX).
PHOTO_TOKENS = 2914
_URL = "data:image/png;base64,AAAA"
_PARAMS = GenParams(temperature=0.5, top_p=0.9, max_tokens=64)


def _entry(n=PHOTO_TOKENS, family=None, measured=True):
    return {
        "sha256": "0" * 64,
        "family": family or QWEN3_FAMILY,
        "n": n,
        "measured": measured,
        "width": 2000,
        "height": 1500,
    }


def _photo_message(text="what is in this photo?", msg_id="h1", **entry):
    return HumanMessage(
        content=[{"type": "text", "text": text}, {"type": "image_url", "image_url": {"url": _URL}}],
        id=msg_id,
        additional_kwargs={IMAGE_COSTS_KWARG: [_entry(**entry)]},
    )


def _text_twin(message):
    """The same message without its image part (what the text costs)."""
    text = next(p["text"] for p in message.content if p.get("type") == "text")
    return HumanMessage(content=[{"type": "text", "text": text}], id=message.id)


def _png_url(width, height):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (10, 120, 200)).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


# ===================== 1. the compaction counter =====================


def test_the_counter_counts_the_stored_cost_not_85_tokens():
    photo = _photo_message()
    counted = real_token_count([photo])
    text = real_token_count([_text_twin(photo)])
    assert counted == text + PHOTO_TOKENS


def test_the_counter_recomputes_a_cost_stored_for_another_family():
    gemma_cost = _photo_message(n=256, family=GEMMA3_FAMILY)
    text = real_token_count([_text_twin(gemma_cost)])
    assert real_token_count([gemma_cost], pricer=_pricer(_qwen3())) == text + PHOTO_TOKENS


def _two_image_history():
    first = _photo_message("first photo", msg_id="h1")
    second = _photo_message("second photo", msg_id="h2")
    return [first, AIMessage("a cat", id="a1"), second, AIMessage("a dog", id="a2")]


def test_while_the_stale_image_strip_lives_an_older_image_counts_as_its_marker():
    """No transient over-count: the strip sends only the last image-bearing
    message's images, so only those count at their cost."""
    history = _two_image_history()
    projection = project_next_request(history, 32_768, compaction_threshold=80)
    markers_only = project_next_request(
        [
            HumanMessage("first photo [image]", id="h1"),
            history[1],
            HumanMessage("second photo [image]", id="h2"),
            history[3],
        ],
        32_768,
        compaction_threshold=80,
    )
    # The last photo is sent: its cost on top of its marker-less text.
    assert projection.message_tokens > markers_only.message_tokens + PHOTO_TOKENS - 10
    # The first photo is not: it never costs its image.
    assert projection.message_tokens < markers_only.message_tokens + 2 * PHOTO_TOKENS - 100


def test_a_text_only_model_counts_every_image_as_its_marker():
    history = _two_image_history()
    projection = project_next_request(history, 32_768, compaction_threshold=80, vision=False)
    markers_only = project_next_request(
        [
            HumanMessage("first photo [image]", id="h1"),
            history[1],
            HumanMessage("second photo [image]", id="h2"),
            history[3],
        ],
        32_768,
        compaction_threshold=80,
    )
    assert projection.message_tokens == markers_only.message_tokens


def test_the_compaction_trigger_and_the_refusals_count_what_the_strip_sends(monkeypatch):
    """The compaction middleware freezes its view of the state once per
    call: the last photo at its cost, the older one as its marker; on a
    text-only model, both as their markers."""
    from tests.test_compaction_keep import _ScriptedSummaryModel, _WindowEngine, _middleware

    monkeypatch.setattr(config, "LLM_Engine", _WindowEngine)
    history = _two_image_history() + [HumanMessage("and now?", id="h3")]
    markers = [
        HumanMessage("first photo [image]", id="h1"),
        history[1],
        HumanMessage("second photo [image]", id="h2"),
        history[3],
        history[4],
    ]

    def counts(vision):
        summarization = _middleware(_ScriptedSummaryModel(messages=iter([])), window=32_768)
        summarization.vision = vision
        summarization._freeze(history)
        return summarization._real_count(history), summarization._budget_count(history)

    plain = _middleware(_ScriptedSummaryModel(messages=iter([])), window=32_768)
    plain._freeze(markers)
    marker_count, marker_budget = plain._real_count(markers), plain._budget_count(markers)

    vision_count, vision_budget = counts(True)
    assert marker_count + PHOTO_TOKENS - 10 < vision_count < marker_count + PHOTO_TOKENS + 10
    assert marker_budget + PHOTO_TOKENS - 10 < vision_budget < marker_budget + PHOTO_TOKENS + 10
    assert counts(False) == (marker_count, marker_budget)


def test_the_stored_costs_never_reach_the_wire():
    """``erudi_image_costs`` is the backend's own bookkeeping: the request
    body sends the content only."""
    payload = _client()._get_request_payload([_photo_message()])
    (sent,) = payload["messages"]
    assert set(sent) == {"role", "content"}
    assert "erudi_image_costs" not in json.dumps(payload)


# ===================== 2. the output budget =====================


def test_the_output_budget_leaves_room_for_the_image():
    photo = _photo_message()
    system = SystemMessage("You are Erudi.")
    base = estimate_prompt([system, _text_twin(photo)]).total
    total = base + PHOTO_TOKENS
    expected = 8192 - total - max(256, int(0.10 * total))
    assert compute_output_budget([system, photo], 8192) == expected


def test_the_overflow_wording_weighs_the_image_with_the_message_it_rides():
    """A 2,900-token photo is most of a request whose history is a few
    sentences: the message, not the conversation, is too long."""
    history = [HumanMessage("hello " * 40, id="h0"), AIMessage("hi " * 40, id="a0")]
    share = alone_share([*history, _photo_message()], pricer=_pricer(_qwen3()))
    assert share > 0.85


# ===================== 3. the /context gauge =====================


class _VisionEngine(BaseEngine):
    """A bare engine whose models are Qwen3-VL snapshots that see images."""

    @classmethod
    def image_token_rule(cls, local_path):
        return _qwen3()

    @classmethod
    def model_supports_vision(cls, local_path):
        return True


@pytest.fixture
def vision_engine(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _VisionEngine)
    yield _VisionEngine
    _VisionEngine._last_used = None


async def test_the_context_gauge_counts_the_image_at_its_cost(vision_engine):
    from tests.test_compaction_keep import _seed

    cp = InMemorySaver()
    photo = _photo_message()
    await _seed(cp, "ctx", [photo, AIMessage("a red square", id="a1")])
    text_only = InMemorySaver()
    await _seed(text_only, "ctx", [_text_twin(photo), AIMessage("a red square", id="a1")])
    llm = SimpleNamespace(id=7, link="/fake/qwen3", generation_hints={"context_length": 32_768})

    async def usage(checkpointer):
        return await AgentRunner(checkpointer=checkpointer).acontext_usage(
            llm=llm, thread_id="ctx", system_prompt="s", tools=[], compaction_threshold=80
        )

    with_image = (await usage(cp))["categories"]["messages"]
    without = (await usage(text_only))["categories"]["messages"]
    assert with_image == without + PHOTO_TOKENS


# ===================== 4. the refusal of a message too long on its own =====================


async def test_a_photo_that_cannot_fit_the_window_alone_refuses_the_turn(monkeypatch):
    """Main counted it 85 tokens and sent it to an engine that overflowed."""
    from tests.test_compaction_keep import _ScriptedSummaryModel, _WindowEngine, _models

    class _Engine(_WindowEngine):
        @classmethod
        def image_token_rule(cls, local_path):
            return _qwen3()

        @classmethod
        def model_supports_vision(cls, local_path):
            return True

    _Engine.window = 2_048
    _Engine.claims, _Engine.rewrites = [], []
    monkeypatch.setattr(config, "LLM_Engine", _Engine)
    _models(monkeypatch, ["never sent"], _ScriptedSummaryModel(messages=iter([])))

    events = [
        e
        async for e in AgentRunner(checkpointer=InMemorySaver()).astream_text(
            llm=SimpleNamespace(id=7, link="/fake/qwen3", name="Qwen3-VL"),
            user_message=[
                {"type": "text", "text": "what is in this photo?"},
                {"type": "image_url", "image_url": {"url": _png_url(2000, 1500)}},
            ],
            system_prompt="s",
            params=_PARAMS,
            thread_id="too-long",
            summarize=True,
            compaction_threshold=80,
            supports_vision=True,
        )
    ]
    curated = [e["curated_error"] for e in events if "curated_error" in e]
    assert curated and curated[0]["kind"] == "message_too_long"
    assert curated[0]["params"]["prompt_tokens"] > PHOTO_TOKENS


# ===================== 5. the first-token budget =====================


def test_the_first_token_bound_counts_the_image_at_its_cost():
    measured = _photo_message(n=4_096)
    text = estimate_prompt_tokens([_text_twin(measured)])
    assert estimate_prompt_tokens([measured]) == text + 4_096


def test_an_unmeasured_image_is_bounded_at_twice_its_formula():
    unmeasured = _photo_message(measured=False)
    text = estimate_prompt_tokens([_text_twin(unmeasured)])
    assert estimate_prompt_tokens([unmeasured], images=_pricer(_qwen3())) == (
        text + 2 * PHOTO_TOKENS
    )


def test_the_first_token_budget_covers_the_image_encoder():
    """#573 must not come back: a 4k-token image re-encoded on a CPU takes
    about 80 s before its prefill even starts (dive §4.1)."""
    photo = _photo_message(n=4_096)
    tokens = estimate_prompt_tokens([photo])
    encoder = chat_model_module.image_encoder_seconds([photo])
    assert encoder >= 80.0
    budget = first_chunk_budget_s(tokens, 32_768, encoder_s=encoder)
    prefill = 4_096 / chat_model_module.CONSERVATIVE_PREFILL_TOKENS_PER_SEC
    assert budget >= chat_model_module.FIRST_CHUNK_BASE_S + prefill + encoder


def test_the_encoder_time_raises_the_ceiling_too():
    no_images = first_chunk_budget_s(10_000_000, 8_192)
    assert first_chunk_budget_s(10_000_000, 8_192, encoder_s=300.0) == no_images + 300.0


async def test_the_client_gives_the_watchdog_the_encoder_time(monkeypatch):
    seen = []
    real = chat_model_module.first_chunk_budget_s

    def _spy(*args, **kwargs):
        seen.append(kwargs.get("encoder_s", 0.0))
        return real(*args, **kwargs)

    monkeypatch.setattr(chat_model_module, "first_chunk_budget_s", _spy)
    _patch_server(monkeypatch, [_usage_raws(4_000)])
    await _client().ainvoke([_photo_message(n=4_096)])
    assert seen and seen[0] == chat_model_module.image_encoder_seconds([_photo_message(n=4_096)])
    assert seen[0] > 0


# ===================== the text ratio and the correction (N6) =====================


def _client(**kwargs):
    from src.agents.chat_model import erudi_chat_openai_class

    return erudi_chat_openai_class()(
        base_url="http://127.0.0.1:1/v1",
        api_key="not-needed",
        model="fake-model",
        streaming=True,
        image_pricer=_pricer(_qwen3()),
        **kwargs,
    )


def _usage_raws(prompt_tokens, text="It is a red square."):
    return [
        {
            "id": "chatcmpl-x",
            "object": "chat.completion.chunk",
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "delta": {"content": text}}],
        },
        {
            "id": "chatcmpl-x",
            "object": "chat.completion.chunk",
            "model": "m",
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 6,
                "total_tokens": prompt_tokens + 6,
            },
        },
    ]


def _patch_server(monkeypatch, calls, seen=None):
    """Each model call answers with the next raw chunk list of ``calls``."""
    from langchain_openai import ChatOpenAI

    queue = list(calls)

    async def _server(self, messages, *args, **kwargs):
        if seen is not None:
            seen.append(list(messages))
        for raw in queue.pop(0):
            chunk = self._convert_chunk_to_generation_chunk(raw, AIMessageChunk, {})
            if chunk is not None:
                yield chunk

    monkeypatch.setattr(ChatOpenAI, "_astream", _server)


def _hop(input_tokens, est, **stamp):
    return AIMessage(
        content="answer",
        usage_metadata={"input_tokens": input_tokens, "output_tokens": 5, "total_tokens": 0},
        response_metadata={
            REQUEST_EST_KEY: est,
            REQUEST_HAS_IMAGES_KEY: True,
            REQUEST_FIRST_HOP_KEY: True,
            **stamp,
        },
    )


def test_a_request_whose_images_are_all_known_measures_the_text_ratio():
    from src.agents.image_costs import REQUEST_IMAGE_EST_KEY, REQUEST_IMAGE_REAL_KEY

    hop = _hop(4_100, 1_085, **{REQUEST_IMAGE_EST_KEY: 85, REQUEST_IMAGE_REAL_KEY: 3_000})
    assert hop_ratio(hop) == pytest.approx((4_100 - 3_000) / (1_085 - 85))


def test_a_request_with_a_new_image_measures_no_text_ratio():
    from src.agents.image_costs import (
        REQUEST_IMAGE_EST_KEY,
        REQUEST_IMAGE_REAL_KEY,
        REQUEST_NEW_IMAGES_KEY,
    )

    hop = _hop(
        4_100,
        1_085,
        **{
            REQUEST_IMAGE_EST_KEY: 85,
            REQUEST_IMAGE_REAL_KEY: 0,
            REQUEST_NEW_IMAGES_KEY: [["h1", 0, PHOTO_TOKENS]],
        },
    )
    assert hop_ratio(hop) is None


def test_an_old_stamp_with_images_still_measures_nothing():
    assert hop_ratio(_hop(4_100, 1_085)) is None


async def _thread_messages(checkpointer, thread_id):
    from tests.test_compaction_keep import _state

    return await _state(checkpointer, thread_id)


async def test_the_cost_is_set_at_send_and_corrected_by_the_usage(monkeypatch, vision_engine):
    """Turn 1 sends a new photo: its formula cost is stored on the user
    message, and the server's usage corrects it (the text at its ratio, the
    rest to the image). Turn 2 carries the photo, now known: the text ratio is
    learnt on it (N6)."""
    client = _client()
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: client)
    _patch_server(monkeypatch, [_usage_raws(3_300), _usage_raws(3_400)])
    cp = InMemorySaver()
    runner = AgentRunner(checkpointer=cp)
    llm = SimpleNamespace(id=7, link="/fake/qwen3", name="Qwen3-VL")
    photo = _png_url(2000, 1500)

    async for _ in runner.astream_text(
        llm=llm,
        user_message=[
            {"type": "text", "text": "what is it?"},
            {"type": "image_url", "image_url": {"url": photo}},
        ],
        system_prompt="s",
        params=_PARAMS,
        thread_id="corr",
        summarize=False,
        supports_vision=True,
    ):
        pass

    human, answer = await _thread_messages(cp, "corr")
    (entry,) = human.additional_kwargs[IMAGE_COSTS_KWARG]
    assert entry["family"] == QWEN3_FAMILY == _qwen3().family
    assert (entry["width"], entry["height"]) == (2000, 1500)
    assert entry["measured"] is True
    # The usage minus the text (a few tokens): about 3,300, never the formula.
    assert 3_250 <= entry["n"] <= 3_300
    assert hop_ratio(answer) is None

    async for _ in runner.astream_text(
        llm=llm,
        user_message="and its colour?",
        system_prompt="s",
        params=_PARAMS,
        thread_id="corr",
        summarize=False,
        supports_vision=True,
    ):
        pass

    messages = await _thread_messages(cp, "corr")
    second = messages[-1]
    ratio = hop_ratio(second)
    assert ratio is not None
    assert messages[0].additional_kwargs[IMAGE_COSTS_KWARG][0]["n"] == entry["n"]


async def test_a_new_image_correction_is_bounded_by_the_formula(monkeypatch, vision_engine):
    client = _client()
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: client)
    # A usage far above anything the image can cost.
    _patch_server(monkeypatch, [_usage_raws(100_000)])
    cp = InMemorySaver()

    async for _ in AgentRunner(checkpointer=cp).astream_text(
        llm=SimpleNamespace(id=7, link="/fake/qwen3", name="Qwen3-VL"),
        user_message=[
            {"type": "text", "text": "what is it?"},
            {"type": "image_url", "image_url": {"url": _png_url(2000, 1500)}},
        ],
        system_prompt="s",
        params=_PARAMS,
        thread_id="bound",
        summarize=False,
        supports_vision=True,
    ):
        pass

    human, _answer = await _thread_messages(cp, "bound")
    assert human.additional_kwargs[IMAGE_COSTS_KWARG][0]["n"] == 2 * PHOTO_TOKENS


async def test_the_stored_costs_survive_a_postgres_checkpoint_round_trip(pg_test_cluster):
    from langchain.agents import create_agent

    from src.agents.checkpoint import open_checkpointer
    from tests._helpers import ToolableFakeChatModel

    photo = _photo_message()
    async with open_checkpointer(pg_test_cluster.psycopg_url) as saver:
        agent = create_agent(ToolableFakeChatModel(messages=iter([])), tools=[], checkpointer=saver)
        config_ = {"configurable": {"thread_id": "image-costs-round-trip"}}
        await agent.aupdate_state(config_, {"messages": [photo]}, as_node="model")
        restored = (await agent.aget_state(config_)).values["messages"][0]

    assert (
        restored.additional_kwargs[IMAGE_COSTS_KWARG] == photo.additional_kwargs[IMAGE_COSTS_KWARG]
    )
    assert real_token_count([restored]) == real_token_count([photo])
