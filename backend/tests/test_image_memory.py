"""Images stay in the conversation until a summary absorbs them (§8.1, §8.4).

A vision model is sent every image of the thread; a family whose server reads
one image per request (mlx-vlm's ``SINGLE_IMAGE_ONLY_MODELS``,
``test_image_token_rules.py``) is sent the last one only. The summary that absorbs a part of the conversation reads its
images when the loaded model sees images, each attached to the message it came
with, and writes one sentence per image; otherwise, and for every image its
budget cannot carry (the oldest first), it reads the ``[image]`` mention.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field

from src.agents import runner as runner_module
from tests._helpers import ToolableFakeChatModel
from tests.test_compaction_keep import _middleware
from tests.test_image_cost_consumers import IMAGE_COSTS_KWARG, PHOTO_TOKENS, _entry

pytestmark = pytest.mark.unit


# ===================== what a one-image model is sent =====================


def test_a_usage_correction_lands_on_the_image_a_one_image_model_was_sent():
    """The copy sent keeps the last image's stored cost and its index in
    the original message: the stamp names that image, not the first."""
    from src.agents.image_costs import ImagePricer, request_image_stamp
    from src.agents.middleware import strip_images

    two = HumanMessage(
        content=[
            {"type": "text", "text": "two photos"},
            {"type": "image_url", "image_url": {"url": _URLS[0]}},
            {"type": "image_url", "image_url": {"url": _URLS[1]}},
        ],
        id="h1",
        additional_kwargs={
            IMAGE_COSTS_KWARG: [_entry(n=1000, measured=True), _entry(n=3000, measured=False)]
        },
    )
    (sent,) = strip_images([two], vision=True, single_image=True)
    stamp = request_image_stamp([sent], ImagePricer(None))
    assert stamp["erudi_request_new_images"] == [["h1", 1, 3000]]
    assert stamp["erudi_request_image_real"] == 0


def test_the_chat_client_s_budgets_count_the_image_a_one_image_model_is_sent():
    """The output budget and the first-token budget price the request as
    sent: the copy carries the kept image's own stored cost."""
    from src.agents.chat_model import estimate_prompt_tokens
    from src.agents.middleware import strip_images
    from src.agents.output_budget import estimate_prompt

    def message(*entries):
        return HumanMessage(
            content=[
                {"type": "text", "text": "two photos"},
                *({"type": "image_url", "image_url": {"url": u}} for u in _URLS[: len(entries)]),
            ],
            id="h1",
            additional_kwargs={IMAGE_COSTS_KWARG: list(entries)},
        )

    two = message(_entry(n=1000), _entry(n=3000))
    (sent,) = strip_images([two], vision=True, single_image=True)
    last_only = message(_entry(n=3000))
    # What the copy adds to the last image alone is its marker's text, never
    # the first image's 1,000 tokens.
    assert 0 <= estimate_prompt([sent]).total - estimate_prompt([last_only]).total < 20
    assert 0 <= estimate_prompt_tokens([sent]) - estimate_prompt_tokens([last_only]) < 20
    assert estimate_prompt_tokens([two]) - estimate_prompt_tokens([sent]) > 990


# ===================== the summary and its images =====================

# Long enough to stand for what it read (``summary_rejection``).
_SUMMARY = (
    "The user showed photos of their pets and asked what each one was. "
    "The first photo shows a grey cat asleep on a sofa. The second photo shows "
    "a brown dog in a garden. The third photo shows a parrot on a perch. The "
    "assistant named each animal and described where it was."
)
_URLS = [f"data:image/png;base64,AAAA{i}" for i in range(4)]


class _RecordingSummary(ToolableFakeChatModel):
    """A summary client that records the messages of every call."""

    calls: list = Field(default_factory=list)

    def _answer(self, messages):
        self.calls.append(list(messages))
        return _SUMMARY

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self._answer(messages)))])

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(
            message=AIMessageChunk(content=self._answer(messages), chunk_position="last")
        )


def _photo(text: str, msg_id: str, url_index: int) -> HumanMessage:
    return HumanMessage(
        content=[
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": _URLS[url_index]}},
        ],
        id=msg_id,
        additional_kwargs={IMAGE_COSTS_KWARG: [_entry()]},
    )


def _pets(text_suffix: str = "") -> list:
    return [
        _photo("first photo" + text_suffix, "h1", 0),
        AIMessage("a cat" + text_suffix, id="a1"),
        _photo("second photo" + text_suffix, "h2", 1),
        AIMessage("a dog" + text_suffix, id="a2"),
        _photo("third photo" + text_suffix, "h3", 2),
        AIMessage("a parrot" + text_suffix, id="a3"),
    ]


async def _summarize(pool, *, vision=True, single_image=False, budget=None):
    model = _RecordingSummary(messages=iter([]))
    middleware = _middleware(model, window=32_768)
    middleware.vision = vision
    middleware.single_image = single_image
    if budget is not None:
        middleware.trim_tokens_to_summarize = budget
    middleware._freeze(pool)
    summary = await middleware._acreate_summary(pool)
    assert summary == _SUMMARY
    ((request,),) = model.calls
    return request


def _parts(request) -> list:
    """``("text", text)`` and ``("image", url)`` in the order sent."""
    content = request.content
    if isinstance(content, str):
        return [("text", content)]
    return [
        ("image", p["image_url"]["url"]) if p.get("type") == "image_url" else ("text", p["text"])
        for p in content
    ]


def _transcript(request) -> str:
    return "".join(text for kind, text in _parts(request) if kind == "text")


async def test_each_image_is_numbered_on_the_line_of_its_message():
    """A vision model reads the images of the part it summarizes after its
    transcript, in the order of the numbers each message's line carries
    where its image was (mlx-vlm moves every image of a message into one
    block, so a position in the parts would not hold), and is asked for one
    sentence per image."""
    request = await _summarize(_pets(), budget=20_000)

    parts = _parts(request)
    assert [kind for kind, _ in parts] == ["text", "image", "image", "image"]
    assert [value for kind, value in parts[1:]] == _URLS[:3]
    assert parts[0][1].endswith(
        "Human: first photo [image 1]\nAI: a cat\nHuman: second photo [image 2]\n"
        "AI: a dog\nHuman: third photo [image 3]\nAI: a parrot"
    )
    assert runner_module.SUMMARY_IMAGE_LINE in parts[0][1]
    assert "attached below" not in parts[0][1]


async def test_a_message_with_two_images_numbers_each_in_its_place():
    two = HumanMessage(
        content=[
            {"type": "text", "text": "these two"},
            {"type": "image_url", "image_url": {"url": _URLS[0]}},
            {"type": "text", "text": "and"},
            {"type": "image_url", "image_url": {"url": _URLS[1]}},
        ],
        id="h1",
        additional_kwargs={IMAGE_COSTS_KWARG: [_entry(), _entry()]},
    )
    pool = [_photo("before", "h0", 2), AIMessage("ok", id="a0"), two, AIMessage("two", id="a1")]
    request = await _summarize(pool, budget=20_000, single_image=False)

    parts = _parts(request)
    assert [value for kind, value in parts if kind == "image"] == [_URLS[2], _URLS[0], _URLS[1]]
    assert (
        "Human: before [image 1]\nAI: ok\nHuman: these two [image 2] and [image 3]" in parts[0][1]
    )


async def test_a_model_without_vision_reads_the_mentions_and_no_image_instruction():
    """A conversation that moved from a vision model to a text-only one:
    every image of the pool becomes the ``[image]`` mention of its message,
    the image instruction is left out, and no image part reaches the
    server."""
    request = await _summarize(_pets(), vision=False, budget=20_000)

    assert isinstance(request.content, str)
    transcript = request.content
    for line in ("Human: first photo [image]", "Human: second photo [image]"):
        assert line in transcript
    assert runner_module.SUMMARY_IMAGE_LINE not in transcript
    assert "image_url" not in transcript and "base64" not in transcript


async def test_a_pool_too_large_turns_its_oldest_images_into_mentions_first():
    """Over its budget, the pool gives up its oldest images first (each for
    its ``[image]`` mention) and keeps its text whole while that is enough."""
    request = await _summarize(_pets(), budget=2 * PHOTO_TOKENS + 400)

    parts = _parts(request)
    assert [value for kind, value in parts if kind == "image"] == _URLS[1:3]
    transcript = _transcript(request)
    assert "Human: first photo [image]\n" in transcript
    assert "Human: second photo [image 1]" in transcript
    assert "Human: third photo [image 2]" in transcript
    assert "omitted" not in transcript
    assert runner_module.SUMMARY_IMAGE_LINE in transcript


async def test_a_pool_that_carries_images_pays_the_image_line_out_of_its_budget():
    """The trim budget's margin keeps room for the template without its
    image line (``test_tool_result_memory.py``): a pool that still carries
    an image fits its budget less that line."""
    from src.agents.token_accounting import counter_text_tokens

    line = counter_text_tokens(runner_module.SUMMARY_IMAGE_LINE)
    model = _RecordingSummary(messages=iter([]))
    middleware = _middleware(model, window=32_768)
    pool = _pets()
    middleware._freeze(pool)
    whole = middleware._pool_count(pool)
    # Room for the whole pool, not for the pool and the line.
    bounded = middleware._bound_pool(pool, whole + line - 1)
    assert middleware._pool_count(bounded) <= whole + line - 1 - line
    assert (
        sum(
            1
            for m in bounded
            for p in m.content
            if isinstance(p, dict) and p.get("type") == "image_url"
        )
        == 2
    )
    assert middleware._bound_pool(pool, whole + line) == pool


async def test_the_text_is_cut_only_once_every_image_is_a_mention_and_the_mentions_stay():
    long = " " + "word " * 600
    request = await _summarize(_pets(long), budget=600)

    assert isinstance(request.content, str)
    transcript = request.content
    assert "characters omitted" in transcript
    lines = [line for line in transcript.split("\nHuman: ")[1:]]
    assert len(lines) == 3
    assert all("[image]" in line for line in lines), lines
    assert runner_module.SUMMARY_IMAGE_LINE not in transcript


async def test_a_model_that_reads_one_image_summarizes_with_the_last_one():
    request = await _summarize(_pets(), single_image=True, budget=20_000)

    assert [value for kind, value in _parts(request) if kind == "image"] == [_URLS[2]]
    transcript = _transcript(request)
    assert "Human: first photo [image]\n" in transcript
    assert "Human: second photo [image]\n" in transcript
    assert "Human: third photo [image 1]" in transcript


async def test_a_pool_without_images_is_the_text_prompt_it_always_was():
    pool = [HumanMessage("hello there", id="h1"), AIMessage("hi, how can I help?", id="a1")]
    request = await _summarize(pool)

    assert isinstance(request.content, str)
    assert request.content.endswith("Conversation:\nHuman: hello there\nAI: hi, how can I help?")
    assert runner_module.SUMMARY_IMAGE_LINE not in request.content
