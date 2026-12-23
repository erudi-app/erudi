"""Every consumer of an image's cost reads its real cost, as sent (§8.2).

Five consumers: the compaction counter, the output budget, the ``/context``
gauge (and the amber-warning projection it shares), the refusal of a message
too long on its own, and the first-token budget. Each reads the cost stored in
the user message (``additional_kwargs["erudi_image_costs"]``), recomputed by
the loaded model's formula when it was stored for another family, and counts
what the middlewares really send: every image of a vision model counts at its
cost until a summary absorbs it, an image a model that reads one image per
request is not sent (all but the last) counts as its ``[image]`` marker, and
so does every image of a text-only model. The text ratio is learnt on requests without a new image,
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


def _markers_only(history):
    return [
        HumanMessage("first photo [image]", id="h1"),
        history[1],
        HumanMessage("second photo [image]", id="h2"),
        history[3],
    ]


def test_every_image_a_vision_model_keeps_counts_at_its_cost():
    """Both photos stay in the request until a summary absorbs them: both
    count at their cost."""
    history = _two_image_history()
    projection = project_next_request(history, 32_768, compaction_threshold=80)
    markers = project_next_request(_markers_only(history), 32_768, compaction_threshold=80)
    assert projection.message_tokens > markers.message_tokens + 2 * PHOTO_TOKENS - 20
    assert projection.message_tokens < markers.message_tokens + 2 * PHOTO_TOKENS + 20


def test_a_model_that_reads_one_image_counts_only_the_last():
    """No over-count: such a model is sent the last image only, so the
    older one costs its marker."""
    history = _two_image_history()
    projection = project_next_request(history, 32_768, compaction_threshold=80, single_image=True)
    markers = project_next_request(_markers_only(history), 32_768, compaction_threshold=80)
    assert projection.message_tokens > markers.message_tokens + PHOTO_TOKENS - 10
    assert projection.message_tokens < markers.message_tokens + PHOTO_TOKENS + 10


def test_the_second_image_of_a_message_counts_as_its_marker_on_such_a_model():
    """A message with two images on a one-image model: its first image is
    sent as its marker, the last at its stored cost (its own entry, not the
    first image's)."""
    two = HumanMessage(
        content=[
            {"type": "text", "text": "two photos"},
            {"type": "image_url", "image_url": {"url": _URL}},
            {"type": "image_url", "image_url": {"url": _URL}},
        ],
        id="h1",
        additional_kwargs={IMAGE_COSTS_KWARG: [_entry(n=1000), _entry(n=3000)]},
    )
    one = HumanMessage("two photos [image]", id="h1")
    assert real_token_count([two], image_plan={"h1": (1,)}) == real_token_count([one]) + 3000
    projection = project_next_request([two], 32_768, compaction_threshold=80, single_image=True)
    markers = project_next_request([one], 32_768, compaction_threshold=80)
    assert 2990 < projection.message_tokens - markers.message_tokens <= 3000 + 5


def test_a_text_only_model_counts_every_image_as_its_marker():
    history = _two_image_history()
    projection = project_next_request(history, 32_768, compaction_threshold=80, vision=False)
    markers_only = project_next_request(_markers_only(history), 32_768, compaction_threshold=80)
    assert projection.message_tokens == markers_only.message_tokens


def test_the_compaction_trigger_and_the_refusals_count_what_is_sent(monkeypatch):
    """The compaction middleware freezes its view of the state once per
    call: on a vision model both photos at their cost; on a model that reads
    one image, the last at its cost and the older one as its marker; on a
    text-only model, both as their markers."""
    from tests.test_compaction_keep import _ScriptedSummaryModel, _WindowEngine, _middleware

    monkeypatch.setattr(config, "LLM_Engine", _WindowEngine)
    history = _two_image_history() + [HumanMessage("and now?", id="h3")]
    markers = [*_markers_only(history), history[4]]

    def counts(vision, single_image=False):
        summarization = _middleware(_ScriptedSummaryModel(messages=iter([])), window=32_768)
        summarization.vision = vision
        summarization.single_image = single_image
        summarization._freeze(history)
        return summarization._real_count(history), summarization._budget_count(history)

    plain = _middleware(_ScriptedSummaryModel(messages=iter([])), window=32_768)
    plain._freeze(markers)
    marker_count, marker_budget = plain._real_count(markers), plain._budget_count(markers)

    for single_image, photos in ((False, 2), (True, 1)):
        count, budget = counts(True, single_image)
        cost = photos * PHOTO_TOKENS
        assert marker_count + cost - 20 < count < marker_count + cost + 20, single_image
        assert marker_budget + cost - 20 < budget < marker_budget + cost + 20, single_image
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


def _main_first_chunk_budget(messages, window):
    """What main granted: the text bound plus a flat 1,024 tokens per image,
    no encoder term (main's ``estimate_prompt_tokens``)."""
    images = sum(
        1
        for m in messages
        for p in (m.content if isinstance(m.content, list) else [])
        if p.get("type") == "image_url"
    )
    text = estimate_prompt_tokens(
        [_text_twin(m) if isinstance(m.content, list) else m for m in messages]
    )
    return first_chunk_budget_s(text + images * chat_model_module.NON_TEXT_PART_TOKENS, window)


def _client_first_chunk_budget(messages, window, rule):
    pricer = _pricer(rule)
    return first_chunk_budget_s(
        estimate_prompt_tokens(messages, images=pricer),
        window,
        encoder_s=chat_model_module.image_encoder_seconds(messages, pricer),
    )


def test_gemma3_images_get_no_less_than_main_granted():
    """Four Gemma 3 images measured at 256 tokens each: 4,096 encoder
    patches each (pooled 4 x 4), re-encoded after a compaction or on every
    MLX request. The budget never falls below main's (the #573 class)."""
    gemma3 = _rule("gemma3")
    photo = HumanMessage(
        content=[{"type": "text", "text": "compare these four photos " * 300}]
        + [{"type": "image_url", "image_url": {"url": _URL}}] * 4,
        id="h1",
        additional_kwargs={
            IMAGE_COSTS_KWARG: [_entry(n=256, family=gemma3.family)] * 4,
        },
    )
    main = _main_first_chunk_budget([photo], 32_768)
    assert _client_first_chunk_budget([photo], 32_768, gemma3) >= main


def test_a_tiny_qwen_image_keeps_mains_allowance():
    small = _photo_message(n=64)
    assert _client_first_chunk_budget([small], 32_768, _qwen3()) >= _main_first_chunk_budget(
        [small], 32_768
    )


def test_a_qwen_photo_keeps_its_encoder_time():
    """Qwen merges 2 x 2 patches per token: 4,096 tokens are 16,384 patches,
    the calibration point (about 4,000 tokens encoded in 82 s on a CPU, at
    half that speed)."""
    photo = _photo_message(n=4_096)
    assert chat_model_module.image_encoder_seconds([photo], _pricer(_qwen3())) == pytest.approx(
        4_096 * 0.04
    )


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

    kwargs.setdefault("image_pricer", _pricer(_qwen3()))
    return erudi_chat_openai_class()(
        base_url="http://127.0.0.1:1/v1",
        api_key="not-needed",
        model="fake-model",
        streaming=True,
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


def _tool_call_raws(prompt_tokens):
    return [
        {
            "id": "chatcmpl-x",
            "object": "chat.completion.chunk",
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call1",
                                "type": "function",
                                "function": {
                                    "name": "calculator",
                                    "arguments": '{"expression": "2 + 2"}',
                                },
                            }
                        ]
                    },
                }
            ],
        },
        {
            "id": "chatcmpl-x",
            "object": "chat.completion.chunk",
            "model": "m",
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 9,
                "total_tokens": prompt_tokens + 9,
            },
        },
    ]


async def test_a_tool_turn_corrects_the_image_after_its_first_hop(monkeypatch, vision_engine):
    """Hop 1 carries the new photo and calls a tool: its usage corrects the
    photo's cost before hop 2, which carries it as known and measures the
    text ratio (N6) within the same turn."""
    from src.agents.tools import calculator

    client = _client()
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: client)
    seen: list = []
    _patch_server(monkeypatch, [_tool_call_raws(3_300), _usage_raws(3_420, "It is 4.")], seen)
    cp = InMemorySaver()

    async for _ in AgentRunner(checkpointer=cp).astream_text(
        llm=SimpleNamespace(id=7, link="/fake/qwen3", name="Qwen3-VL"),
        user_message=[
            {"type": "text", "text": "what is 2 + 2, and what is in this photo?"},
            {"type": "image_url", "image_url": {"url": _png_url(2000, 1500)}},
        ],
        system_prompt="s",
        params=_PARAMS,
        thread_id="tool-turn",
        tools=[calculator],
        summarize=False,
        supports_vision=True,
    ):
        pass

    messages = await _thread_messages(cp, "tool-turn")
    assert [m.type for m in messages] == ["human", "ai", "tool", "ai"]
    (entry,) = messages[0].additional_kwargs[IMAGE_COSTS_KWARG]
    assert entry["measured"] is True
    # Hop 2 sent the photo with its measured cost.
    second_request_photo = next(m for m in seen[1] if m.type == "human")
    assert second_request_photo.additional_kwargs[IMAGE_COSTS_KWARG][0]["measured"] is True
    assert hop_ratio(messages[1]) is None
    assert hop_ratio(messages[3]) is not None


async def test_a_photo_measured_under_one_unknown_model_is_measured_again_under_another(
    monkeypatch,
):
    """Two different unknown models in one conversation: the second never
    reads the first one's measured cost as its own."""
    from src.engines.image_tokens import rule_from_hf_configs

    rules = {
        "/fake/phi": rule_from_hf_configs({"model_type": "phi3_v"}, None, None),
        "/fake/llava": rule_from_hf_configs({"model_type": "llava_next"}, None, None),
    }

    class _Engine(BaseEngine):
        @classmethod
        def image_token_rule(cls, local_path):
            return rules[local_path]

        @classmethod
        def model_supports_vision(cls, local_path):
            return True

    monkeypatch.setattr(config, "LLM_Engine", _Engine)
    clients = {link: _client(image_pricer=_pricer(rule)) for link, rule in rules.items()}
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: clients[llm.link])
    _patch_server(monkeypatch, [_usage_raws(2_600), _usage_raws(3_900)])
    cp = InMemorySaver()
    runner = AgentRunner(checkpointer=cp)

    async def turn(link, message):
        async for _ in runner.astream_text(
            llm=SimpleNamespace(id=7, link=link, name="x"),
            user_message=message,
            system_prompt="s",
            params=_PARAMS,
            thread_id="two-unknown",
            summarize=False,
            supports_vision=True,
        ):
            pass

    photo = [
        {"type": "text", "text": "what is it?"},
        {"type": "image_url", "image_url": {"url": _png_url(64, 48)}},
    ]
    await turn("/fake/phi", photo)
    first = (await _thread_messages(cp, "two-unknown"))[0]
    (entry,) = first.additional_kwargs[IMAGE_COSTS_KWARG]
    assert entry["family"] == "unknown:mlx:phi3_v" and entry["measured"] is True

    await turn("/fake/llava", "and now?")
    messages = await _thread_messages(cp, "two-unknown")
    (entry,) = messages[0].additional_kwargs[IMAGE_COSTS_KWARG]
    assert entry["family"] == "unknown:mlx:llava_next" and entry["measured"] is True
    assert hop_ratio(messages[-1]) is None


async def test_a_message_without_stored_costs_is_read_off_the_event_loop(
    monkeypatch, vision_engine
):
    """A photo sent before costs were stored (no ``erudi_image_costs``) has
    its header read in a worker thread, never on the event loop: on a turn
    and on the ``/context`` gauge."""
    import threading

    from src.utils import model_images
    from tests.test_compaction_keep import _ScriptedSummaryModel, _models, _seed

    on_loop: list = []
    real = model_images._read_facts

    def _spy(url):
        on_loop.append(threading.current_thread() is threading.main_thread())
        return real(url)

    monkeypatch.setattr(model_images, "_read_facts", _spy)
    model_images._FACTS_CACHE.clear()
    legacy = HumanMessage(
        content=[
            {"type": "text", "text": "an old photo"},
            {"type": "image_url", "image_url": {"url": _png_url(640, 480)}},
        ],
        id="old",
    )
    cp = InMemorySaver()
    await _seed(cp, "legacy", [legacy, AIMessage("a dog", id="a0")])
    llm = SimpleNamespace(
        id=7, link="/fake/qwen3", name="Qwen3-VL", generation_hints={"context_length": 32_768}
    )

    await AgentRunner(checkpointer=cp).acontext_usage(
        llm=llm, thread_id="legacy", system_prompt="s", tools=[], compaction_threshold=80
    )
    assert on_loop and not any(on_loop)

    model_images._FACTS_CACHE.clear()
    on_loop.clear()
    _models(monkeypatch, ["it is a dog"], _ScriptedSummaryModel(messages=iter([])))
    async for _ in AgentRunner(checkpointer=cp).astream_text(
        llm=llm,
        user_message="what breed?",
        system_prompt="s",
        params=_PARAMS,
        thread_id="legacy",
        summarize=True,
        compaction_threshold=80,
        supports_vision=True,
    ):
        pass
    assert on_loop and not any(on_loop)


async def test_a_manual_compaction_counts_images_as_the_model_sees_them(monkeypatch):
    """``/compact`` decides its cutoff with the model's own vision
    capability: on a text-only model every image counts as its marker."""
    seen: dict = {}

    def _spy(messages, pct, **kwargs):
        seen.update(kwargs)
        return 0

    class _TextEngine(BaseEngine):
        @classmethod
        def model_supports_vision(cls, local_path):
            return False

    monkeypatch.setattr(config, "LLM_Engine", _TextEngine)
    monkeypatch.setattr(runner_module, "manual_compaction_cutoff", _spy)
    result = await AgentRunner(checkpointer=InMemorySaver()).acompact(
        llm=SimpleNamespace(id=7, link="/fake/text", name="text"),
        thread_id="manual",
        params=_PARAMS,
        compaction_threshold=80,
        store=None,
    )
    assert result == {"summarized": 0}
    assert seen["vision"] is False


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
