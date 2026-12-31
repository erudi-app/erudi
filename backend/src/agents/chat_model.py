"""The ChatOpenAI seam: what Erudi changes about the stock client, and where.

``Erudi_Chat_OpenAI`` (built lazily by :func:`erudi_chat_openai_class`) carries
seven behaviours, each on the narrowest hook that expresses it. Those around
``_astream`` are in :func:`erudi_client`, which the clients of the cloud
providers share (``src.agents.cloud_model``):

1. **The #573 two-phase streaming watchdog**, in ``_astream`` -- the single
   place ``ChatOpenAI`` routes async streaming through, and the only hook that
   receives the messages positionally (the first-chunk budget is computed from
   what is actually being sent). Details below.
2. **The automatic output budget**, also in ``_astream``, and for the same
   reason: it is the one hook holding the FINAL message list of a model call,
   so the budget is recomputed per model hop of a tool turn, each one against
   the history that hop actually sends. The arithmetic and the reasoning live
   in ``src.agents.output_budget``; the single retry that corrects a budget
   the engine's own context check rejected lives here, beside the call it
   replays (see ``Retrying a call the engine's context check rejected``).
3. **The #554 reasoning extraction**, in ``_convert_chunk_to_generation_chunk``
   -- the single place every raw streamed chunk dict is converted to a
   LangChain chunk, so it is the last point where the dedicated reasoning
   field the local servers emit (``delta.reasoning_content`` from llama-server
   under its default ``--reasoning-format auto``, ``delta.reasoning`` from
   mlx_vlm.server) is still visible: upstream's ``_convert_delta_to_message_chunk``
   drops it. The override re-attaches it as
   ``additional_kwargs["reasoning_content"]`` on the message chunk, which the
   runner turns into ``thinking`` events. ``finish_reason`` needs no help: the
   base method folds it into ``generation_info`` and langchain-core's stream
   loop folds that into the yielded message's ``response_metadata``, where the
   runner reads it (pinned in ``tests/test_stream_watchdog.py``).
4. **The legacy token-cap key**, in ``_get_request_payload`` -- see
   ``The wire name of the cap`` below.
5. **The abandoned-stream flag**, also in ``_astream``: every attempt is
   consumed under ``contextlib.aclosing`` so a closed or cancelled call closes
   its HTTP response at once, and a call that did not end normally then calls
   ``abandon_hook`` -- bound by the factory to the engine handle the client was
   built against -- so the MLX engine sends a barrier before its next prefix
   cache reset (``src.engines.mlx_engine``). A call that ends normally (a
   preflight retry that completes included) calls ``complete_hook`` instead,
   with the time it started: the engine then lifts a flag raised before that
   start, since the child, running one sequence at a time, ran the cancelled
   request first.
6. **The request stamp**, also in ``_astream``: every client asks for usage
   (``stream_usage=True``), and the chunk carrying it is stamped with the
   estimate of the request this call sent (``erudi_request_est``), whether it
   carried images and whether it was a first hop -- the two sides of the
   measured ratio ``src.agents.token_accounting`` reads back. One chunk only
   (see ``_stamp_usage_chunk``).
7. **The bound on tool calls**, around every attempt (``_bounded_stream``): a
   model that keeps writing calls in one completion is cut, its HTTP response
   closed so the server stops generating, and the complete calls it wrote run
   (``src.agents.tool_call_bound``). A cut call has no usage chunk and counts as
   an abandoned stream (5).

The hooks are disjoint -- the conversion runs INSIDE the budgeted stream, so
extraction never loosens the watchdog -- and all of them rest on upstream
assumptions pinned by ``tests/test_stream_watchdog.py`` and
``tests/test_output_budget.py`` so a langchain-openai bump fails loudly instead
of silently restoring the old behavior.

The wire name of the cap
------------------------
OpenAI deprecated ``max_tokens`` in favour of ``max_completion_tokens`` in
2024, and stock ``ChatOpenAI`` renames the field on its way into the payload.
Erudi does not talk to OpenAI: it talks to two local servers, and only one of
them followed. llama-server accepts both names (``n_predict`` aliases each),
but mlx_vlm.server 0.6.17 reads ``max_tokens`` alone -- and because its request
schema DEFAULTS that field, the modern name is not rejected, it is silently
replaced by the server's own default (2048). ``_get_request_payload`` therefore
puts the cap back on the legacy key, the only one both children honour.

Why the watchdog replaces the uniform timeout (#573)
----------------------------------------------------
``langchain-openai`` (pinned 1.2.2) bounds every async SSE stream with ONE
uniform ``stream_chunk_timeout`` (default 120 s, overridable through
``LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S``), enforced by
``_astream_with_chunk_timeout`` in ``langchain_openai/chat_models/_client_utils.py``.
A local model has two silences with nothing in common:

- **Before the first chunk** the child server is prefilling the prompt. That
  silence grows with the conversation and has no upper bound the library can
  guess: a 6878-token turn on a Qwen3.5 9B (Apple M4 base, 16 GB) prefilled at
  51.8 tok/s, i.e. 132.9 s of nothing -- and the uniform 120 s budget killed the
  turn 13 s before its first token, with the child logging
  ``stream_closed_before_completion`` at 0 generated tokens. Retrying is
  structurally doomed: the history is longer every time.
- **Between chunks** the model is decoding, one token every few milliseconds.
  Two minutes of silence there is a genuine hang. mlx-vlm keeps a tool call out
  of the stream until it is whole; the child is patched to send an empty chunk
  meanwhile (``_patch_silent_tool_calls``).

So the uniform knob is switched off (``stream_chunk_timeout=None``) and replaced
by a two-phase watchdog: the first chunk gets a budget computed from the prompt
actually being sent, every later chunk gets the fixed inter-chunk budget.

This is engine-agnostic on purpose. A slow CPU machine can exceed 120 s of
prefill on a few thousand tokens just as an Apple Silicon machine does at 6878;
nothing here branches on MLX / CUDA / CPU. The only engine fact that enters is
the loaded child's ALLOCATED context window (stamped on the client by the
factory), which raises the first-chunk ceiling so a legitimately full window
is never mistaken for a hang.

Both budgets are per MODEL CALL, not per turn: every hop of a tool-calling turn
pays its own prefill, and each one gets its own first-chunk budget. ``_astream``
is also where langchain routes a non-streaming ``ainvoke`` on a client built
with ``streaming=True`` (summarization, titles), so those calls are covered by
the same two budgets instead of the uniform one.

The watchdog raises ``GenerationTimeoutException`` and logs NOTHING: per
docs/logging.md the record belongs where the failure is handled, which is
``src.agents.runner`` (one WARNING carrying the phase, the budget and the
estimated prompt size, then an honest error turn).
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, AsyncIterator, Callable, Iterable, Optional

from src.agents.image_costs import ImagePricer, image_parts, request_image_stamp
from src.agents.mid_turn import bounds_a_turn
from src.agents.output_budget import (
    compute_output_budget,
    estimate_prompt,
    output_budget_override,
)
from src.agents.overflow import (
    ALONE_SHARE_ATTR,
    MESSAGE_SHARE_ATTR,
    parse_context_overflow,
)
from src.agents.reasoning_stream import REASONING_KWARG, extract_reasoning_delta
from src.agents.token_accounting import (
    DEFAULT_PRICER,
    REQUEST_EST_KEY,
    REQUEST_FIRST_HOP_KEY,
    REQUEST_HAS_IMAGES_KEY,
    GROUPED_DIGIT_TOKENS,
    alone_share,
    kb_stamp,
    message_text,
    messages_have_images,
    request_tokens_est,
)
from src.agents.tool_call_bound import (
    CUT_WRITTEN_AS_TEXT,
    NOT_WHOLE,
    ToolCallBound,
    offered_tool_names,
)
from src.core.exceptions import GenerationTimeoutException, RunawayToolCallException
from src.core.logging import logger

# Which silence was too long. Carried by the exception, logged by the handler.
PHASE_FIRST_CHUNK = "first-chunk"
PHASE_INTER_CHUNK = "inter-chunk"

# --- The first-chunk budget ------------------------------------------------
#
# budget = clamp(FLOOR, BASE + estimated_prompt_tokens / RATE, CEILING)
#
# All four constants are derived from the measured incident (#573): 6878 tokens
# prefilled at 51.8 tok/s = 132.9 s on the weakest chip currently in use (Apple
# M4 base, 16 GB) running a 9B model.
#
# - RATE is deliberately HALF the measured rate: the machine that matters is the
#   slowest one, not the one that was measured, and a CPU-only laptop prefills
#   far below 51.8 tok/s. Under-estimating the rate over-estimates the budget,
#   and over-budgeting only delays the detection of a true hang -- it never
#   kills a healthy turn. Under-budgeting does exactly what #573 reports.
# - BASE covers what is not proportional to the prompt: connecting, the child
#   server picking up the request, the chat template being applied.
# - FLOOR keeps short prompts at the old, field-proven 120 s.
# - CEILING stops the budget growing without limit. Its constant (900 s) was
#   sized against the old fixed 4096 window; with the dynamic context window
#   it is only the FLOOR OF THE CEILING: a full-window prompt on the child's
#   ALLOCATED window W legitimately needs BASE + W/RATE seconds of prefill,
#   so the effective ceiling is max(900, BASE + W/RATE). Keeping 900 s flat
#   would recreate the #573 kill on every long-window model the dynamic
#   window now allows -- the exact bug this watchdog exists to prevent. With
#   no known window (engine handle without one) 900 s stands.
#
# The incident's own turn lands at 30 + 6878/25 = 305 s, more than twice the
# 132.9 s it actually needed.
FIRST_CHUNK_FLOOR_S = 120.0
FIRST_CHUNK_BASE_S = 30.0
CONSERVATIVE_PREFILL_TOKENS_PER_SEC = 25.0
FIRST_CHUNK_CEILING_S = 900.0

# Absolute wall-clock backstop on the first-chunk budget, whatever the window.
# The window-scaled ceiling exists so a legitimately full ALLOCATED window is
# never mistaken for a hang -- but the catalog carries million-token windows,
# and scaling alone would let a genuinely hung child sit undetected for hours
# while ``generation_guard`` holds the engine's global lock (no other
# conversation, no model swap). A prefill that has produced nothing after an
# hour is not an experience worth waiting for on any machine this app targets:
# machines large enough to hold such prompts prefill far above the
# conservative rate, and machines that cannot hold them never reach prompts
# that size (the KV alone exceeds their memory). An honest timeout beats an
# eleven-hour lock.
FIRST_CHUNK_ABSOLUTE_MAX_S = 3600.0

# Once tokens flow, two minutes of silence is a hang: decode emits a token every
# few milliseconds on every engine. This is langchain's default, kept on purpose
# -- it was never wrong for THIS phase.
INTER_CHUNK_BUDGET_S = 120.0

# --- Estimating the prompt size -------------------------------------------
#
# The local server owns the tokenizer; the backend does not tokenize here (it
# would cost more than the budget it informs, on every hop of every turn). What
# it needs is not an average but an UPPER BOUND -- under-counting hands the
# budget back to the bug -- and the UTF-8 byte length of the text is a provable
# one: these models tokenize bytes (byte-level BPE, with byte fallback for
# anything unknown), and no token consumes less than one byte, so text of N
# bytes can never produce more than N tokens.
#
# A character-based heuristic is NOT a bound. Chinese and Japanese run near one
# token per character, and each of those characters is 3 UTF-8 bytes; code and
# punctuation-dense text sit at 1-2 characters per token. Something like
# "characters / 3" therefore under-counts CJK threefold -- 7000 Chinese
# characters would estimate ~2333 tokens and buy a ~123 s budget for ~135 s of
# real prefill, restoring the #573 kill for exactly the users the zh locale
# exists for.
#
# The bound is loose on English (~4 bytes per token), which only means a bigger
# budget, and long histories now land on FIRST_CHUNK_CEILING_S more often. That
# is the accepted trade: a too-large budget merely delays the detection of a
# true first-chunk hang, a too-small one ends a healthy turn.
#
# Same reasoning for the flat allowances below: per-message chat template
# overhead, and any content part that is neither text nor an image. What the
# estimate cannot see at all (bound tool schemas, a system prompt injected
# downstream) is one more reason to keep every fudge factor pessimistic.
#
# An image is bounded by its cost (``src.agents.image_costs``): the cost a
# server's usage measured, else twice the loaded model's formula -- the most a
# measurement may make of it. Its encoder runs before its prefill: a vision
# tower re-encodes every image the request carries once the prefix cache no
# longer holds it (after a compaction, on another conversation's slot; on MLX
# on every request, dive §4). The encoder's work follows the image's PATCHES,
# not its tokens (a Gemma 3 image is 4,096 patches pooled into 256 tokens,
# ``ImageTokenRule.patches``): a CPU took 82 s for a Qwen image of about 4,000
# tokens, 16,000 patches (llama.cpp #22582, a 16-core desktop), and
# ENCODER_SECONDS_PER_PATCH is half that measured speed, like the prefill rate.
# No image is ever granted less than the flat 1,024 tokens of prefill the
# watchdog gave every image before costs were known
# (IMAGE_ENCODER_FLOOR_S). The first-chunk budget adds that time on top of the
# prefill's -- above the window's ceiling too (``first_chunk_budget_s``), so a
# healthy image turn is never killed at its first token (#573).
PER_MESSAGE_OVERHEAD_TOKENS = 8
NON_TEXT_PART_TOKENS = 1024
ENCODER_SECONDS_PER_PATCH = 0.01
IMAGE_ENCODER_FLOOR_S = NON_TEXT_PART_TOKENS / CONSERVATIVE_PREFILL_TOKENS_PER_SEC


def _image_view(message: Any, content: Any) -> Any:
    """``message`` as the image pricer reads it (a raw dict message too)."""
    if hasattr(message, "content"):
        return message
    kwargs = message.get("additional_kwargs") if isinstance(message, dict) else None
    return SimpleNamespace(content=content, additional_kwargs=kwargs or {})


def _content_cost(content: Any) -> tuple[int, int]:
    """``(UTF-8 bytes of text, extra tokens)`` carried by one message's content,
    its images apart (``estimate_prompt_tokens`` bounds them by their cost).

    Handles the three shapes LangChain hands a chat model: a plain string, a
    list of content parts (``{"type": "text", ...}`` /
    ``{"type": "image_url", ...}``), or anything else (stringified).
    """
    if content is None:
        return 0, 0
    if isinstance(content, str):
        return len(content.encode("utf-8")), 0
    if isinstance(content, (list, tuple)):
        text_bytes = 0
        extra = 0
        for part in content:
            if isinstance(part, str):
                text_bytes += len(part.encode("utf-8"))
                continue
            text = part.get("text") if isinstance(part, dict) else None
            if isinstance(text, str):
                text_bytes += len(text.encode("utf-8"))
                continue
            if image_parts([part]):
                continue
            # A part the backend cannot read: charge the flat allowance rather
            # than its length, which says nothing about its tokens.
            extra += NON_TEXT_PART_TOKENS
        return text_bytes, extra
    return len(str(content).encode("utf-8")), 0


def _message_content(message: Any) -> Any:
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    return content


def estimate_prompt_tokens(
    messages: Optional[Iterable[Any]], images: Optional[ImagePricer] = None
) -> int:
    """Upper bound on the tokens the messages about to be sent can produce.

    One token per UTF-8 byte of text (see above: a byte-level tokenizer cannot
    do better than one token per byte), plus the flat per-message and
    non-text-part allowances, plus each image's bound
    (``ImagePricer.bound_tokens``: its measured cost, else twice the loaded
    model's formula -- ``images``; ``None``: the stored cost, else the unknown
    fallback).

    Accepts ``BaseMessage`` objects (``.content``) and raw dicts
    (``{"role": ..., "content": ...}``) so it never fails on the shape it is
    handed. An unreadable message contributes its overhead and nothing else.
    """
    pricer = images or DEFAULT_PRICER
    text_bytes = 0
    tokens = 0
    for message in messages or ():
        content = _message_content(message)
        part_bytes, part_tokens = _content_cost(content)
        text_bytes += part_bytes
        tokens += part_tokens + PER_MESSAGE_OVERHEAD_TOKENS
        tokens += pricer.bound_tokens(_image_view(message, content))
    return tokens + text_bytes


def image_encoder_seconds(
    messages: Optional[Iterable[Any]], images: Optional[ImagePricer] = None
) -> float:
    """The time the vision encoder may take on the images of the messages
    about to be sent: ``ENCODER_SECONDS_PER_PATCH`` per patch of each image
    at its bound (``ImagePricer.encoder_patches``), never less than
    ``IMAGE_ENCODER_FLOOR_S`` per image."""
    pricer = images or DEFAULT_PRICER
    return sum(
        max(patches * ENCODER_SECONDS_PER_PATCH, IMAGE_ENCODER_FLOOR_S)
        for m in messages or ()
        for patches in pricer.encoder_patches(_image_view(m, _message_content(m)))
    )


def first_chunk_ceiling_s(effective_window_tokens: Optional[int] = None) -> float:
    """The upper bound on the first-chunk budget for a child with this window.

    ``max(FIRST_CHUNK_CEILING_S, BASE + W/RATE)`` so a legitimately full
    ALLOCATED window is never mistaken for a hang, capped at
    ``FIRST_CHUNK_ABSOLUTE_MAX_S``; ``None`` or a non-positive window (window
    unknown) keeps the field-proven 900 s, and a small window never cuts below
    it. The one source of truth for the ceiling: ``first_chunk_budget_s``
    clamps to it (plus the request's encoder time); the MLX child's
    ``token_queue_timeout`` is sized above the absolute maximum
    (``src.engines.mlx_engine``) so a long cold prefill is owned by the
    parent's curated watchdog turn, not the child's raw timeout error.
    """
    ceiling = FIRST_CHUNK_CEILING_S
    if effective_window_tokens is not None and effective_window_tokens > 0:
        ceiling = max(
            ceiling,
            FIRST_CHUNK_BASE_S + effective_window_tokens / CONSERVATIVE_PREFILL_TOKENS_PER_SEC,
        )
    return min(ceiling, FIRST_CHUNK_ABSOLUTE_MAX_S)


def first_chunk_budget_s(
    estimated_prompt_tokens: int,
    effective_window_tokens: Optional[int] = None,
    *,
    encoder_s: float = 0.0,
) -> float:
    """Seconds of silence allowed before the first chunk, for that prompt size.

    ``effective_window_tokens`` is the ALLOCATED window of the loaded child
    (``BaseEngine.effective_context_tokens``): it raises the ceiling to a
    full-window prefill (``max(900, BASE + W/RATE)``) so a legitimate
    window-filling prompt is never killed mid-prefill, while ``None`` (window
    unknown) keeps the field-proven 900 s. The ceiling only ever rises with
    the window -- a small window never cuts below 900 s (see
    ``first_chunk_ceiling_s``). ``encoder_s`` is the time the request's
    images may spend in the vision encoder before the prefill starts
    (``image_encoder_seconds``): added to the prefill and to the ceiling
    alike. No budget ever exceeds ``FIRST_CHUNK_ABSOLUTE_MAX_S``, whatever
    the window and the images: the bound the MLX child's own wait is sized
    above (``src.engines.mlx_engine``).
    """
    ceiling = first_chunk_ceiling_s(effective_window_tokens)
    encoder = max(0.0, encoder_s)
    raw = (
        FIRST_CHUNK_BASE_S + estimated_prompt_tokens / CONSERVATIVE_PREFILL_TOKENS_PER_SEC + encoder
    )
    return min(max(FIRST_CHUNK_FLOOR_S, raw), ceiling + encoder, FIRST_CHUNK_ABSOLUTE_MAX_S)


# --- The MLX child's raw token-queue timeout (defense in depth) -------------
#
# mlx_vlm.server bounds its per-token wait with MLX_VLM_TOKEN_QUEUE_TIMEOUT and,
# on expiry, raises a RuntimeError whose text tells the operator to raise that
# env var. The MLX spawn sizes that timeout ABOVE every first-chunk budget the
# parent can grant (``FIRST_CHUNK_ABSOLUTE_MAX_S``, ``src.engines.mlx_engine``),
# so a long prefill is ended by the parent's curated watchdog turn first. This marker lets the runner catch
# the raw error if it ever surfaces anyway and map it to that same curated turn,
# so the internal env var name never reaches the user.
_CHILD_TOKEN_QUEUE_TIMEOUT_MARKER = "MLX_VLM_TOKEN_QUEUE_TIMEOUT"


def is_child_prefill_timeout(exc: object) -> bool:
    """True iff ``exc`` is mlx_vlm.server's raw token-queue timeout.

    Duck-typed on ``str(exc)`` and defensive (never raises), like
    ``src.agents.overflow.parse_context_overflow``: the marker is the stable
    part of the wire contract, the wording around it is not.
    """
    try:
        return _CHILD_TOKEN_QUEUE_TIMEOUT_MARKER in str(exc)
    except Exception:
        return False


# --- Retrying a call the engine's context check rejected --------------------
#
# The output budget is sized from an ESTIMATE of the prompt (measured parts at
# their measured ratio, new text at a script weight, see
# src.agents.output_budget). llama-server clamps its own generation against
# what is left of the window, so an over-estimate costs nothing there.
# mlx_vlm.server does not: it validates `prompt + max_tokens <= window` against
# the REAL tokenised prompt and answers 400. Where the new text's script weight
# under-counts this tokenizer, the app would then reject its own turn on a
# conversation that fits perfectly well.
#
# The rejection carries the cure: it names the exact prompt count. So the call
# is retried once with a budget built from that number instead of an estimate.
# The alternative, capping every budget with the watchdog's provable byte
# bound, is safe but pessimistic in the wrong direction: that bound over-counts
# English fourfold, and a measured 24 000-token budget collapsed to the 512
# floor on an 8 000-token turn in a 32 k window. Precision beats pessimism, and
# the rejection costs one instant local round-trip on the rare turn that hits it.
#
# Engine-agnostic by construction: the retry is triggered by the wire shape, so
# a llama-server (which never produces it) never enters this path.
PREFLIGHT_RETRY_MARGIN_TOKENS = 64


def preflight_retry_budget(exc: Exception, window_tokens: Optional[int]) -> Optional[int]:
    """The budget to retry ``exc``'s rejected call with, or ``None``: don't.

    ``None`` means the failure is not a context check the budget can fix -- a
    different error, an engine that clamps instead, an unparseable variant, no
    known window, or a prompt that fills the window ON ITS OWN. That last case
    is a GENUINE overflow: no budget makes it fit, so the exception must reach
    the runner, whose curated turn tells the user the real numbers.

    The retry keeps a small margin under the window rather than filling it to
    the token: the count the server reports is for the prompt as it tokenised
    it, and the retry sends the same messages, so the margin only has to cover
    nothing at all -- it is there so an off-by-a-few in either direction costs
    a few tokens of answer instead of a second rejection.
    """
    if not window_tokens or window_tokens <= 0:
        return None
    overflow = parse_context_overflow(exc)
    if overflow is None or overflow.prompt_only_tokens is None:
        return None
    # Self-correcting: the rejection also NAMES the server's own limit
    # ("MAX_KV_SIZE is N"). It equals the allocated window on the handle (the
    # trained window stamped at spawn, or the memory bound applied after
    # load), but if the two ever drift (an mlx_vlm bump, an inherited
    # MAX_KV_SIZE), the server's number is the one the next check will
    # enforce -- computing against the smaller of the two cannot produce a
    # second rejection.
    if overflow.context_tokens is not None and overflow.context_tokens > 0:
        window_tokens = min(window_tokens, overflow.context_tokens)
    prompt_tokens = overflow.prompt_only_tokens
    if prompt_tokens + 1 > window_tokens:
        return None
    # Below the normal 512 floor when the window is nearly full: a short honest
    # answer beats an error, and the model stops at its own EOS well before the
    # budget on most turns anyway.
    return max(1, window_tokens - prompt_tokens - PREFLIGHT_RETRY_MARGIN_TOKENS)


async def stream_with_two_phase_budget(
    source: AsyncIterator[Any],
    *,
    first_budget_s: float,
    inter_budget_s: float,
    estimated_prompt_tokens: int = 0,
    model_name: Optional[str] = None,
) -> AsyncIterator[Any]:
    """Yield from ``source``, bounding the wait before each chunk.

    The FIRST chunk gets ``first_budget_s`` (prefill), every later chunk gets
    ``inter_budget_s`` (decode). Either budget expiring raises
    ``GenerationTimeoutException`` carrying the phase; the source is closed on
    the way out so the child server's HTTP stream is released instead of being
    left to the garbage collector.
    """
    iterator = source.__aiter__()
    chunks_received = 0
    try:
        while True:
            budget = first_budget_s if chunks_received == 0 else inter_budget_s
            try:
                chunk = await asyncio.wait_for(iterator.__anext__(), timeout=budget)
            except StopAsyncIteration:
                return
            except asyncio.TimeoutError as exc:
                phase = PHASE_FIRST_CHUNK if chunks_received == 0 else PHASE_INTER_CHUNK
                raise GenerationTimeoutException(
                    f"No streaming chunk after {budget:.0f}s ({phase}); "
                    f"model={model_name or '?'}, chunks_received={chunks_received}",
                    phase=phase,
                    budget_s=budget,
                    estimated_prompt_tokens=estimated_prompt_tokens,
                ) from exc
            chunks_received += 1
            yield chunk
    finally:
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                # Best-effort release of the HTTP stream: a cleanup failure must
                # never replace the timeout (or the answer) the caller is after.
                logger.debug("Closing the model stream raised; ignoring", exc_info=True)


def erudi_client(base):
    """``base`` (a LangChain chat client) with what every model call of the
    app has: the watchdog, the output budget, the usage stamp, the bound on
    tool calls, the hooks and the log line.

    ``_astream`` is the narrowest hook that survives a patch bump: it is where
    a client routes async streaming, it receives the messages positionally --
    which is what the first-chunk budget is computed from -- and wrapping it
    leaves every other path (``ainvoke``, the sync ``stream``) untouched.
    """
    from pydantic import Field, PrivateAttr

    class Erudi_Client(base):
        """``base`` with the app's behaviours around ``_astream``."""

        # The ALLOCATED window of the child this client points at, stamped by
        # the factory at build time (the client is rebuilt every turn, right
        # after the engine resolved the model, so the value is fresh across
        # model swaps). It raises the first-chunk ceiling to a full-window
        # prefill; None (unknown window) keeps the 900 s constant. This is the
        # TIME/BOUND value: the first-chunk watchdog and the preflight retry
        # read it RAW, never the memory-folded working window below.
        effective_context_tokens: Optional[int] = None

        # The MEMORY value: the ONE canonical working window
        # (``src.engines.working_window`` -- min of the allocated window and the
        # memory ceiling, over the known candidates), stamped by the factory
        # alongside ``effective_context_tokens``. ONLY the output budget reads
        # it, so an answer is sized against what the machine can actually hold,
        # not the raw allocation. ``None`` (a client built without it) falls
        # back to the allocated window in ``_astream`` -- which is exactly
        # ``canonical_working_window(allocated, None)``, the working window when
        # the memory ceiling is unknown -- so an unstamped client still budgets.
        working_context_tokens: Optional[int] = None

        # Whether this client's ``max_tokens`` is a fallback the automatic
        # budget may replace (chat turns) or a DELIBERATE budget it must leave
        # alone. Two clients set this False: the one-shot utility path -- a
        # conversation title runs on ~12 tokens on purpose (#266), and handing
        # it the whole window would make it ramble for thousands of tokens
        # before the sanitizer took its first four words -- and, with a known
        # working window, the compaction summary client, capped at
        # ``summary_cap(W)``. ``ainvoke`` on a ``streaming=True`` client
        # routes through ``_astream``, so the distinction has to live here.
        auto_output_budget: bool = True

        # The KB additions this turn's requests carry (``_KbContextMiddleware``:
        # the block, two blank-line joins, the language line), set by the
        # runner through the factory. A request that carried them stamps their
        # size next to its own estimate, so its measured ratio is taken on
        # what the NEXT request still holds (the block is not kept in the
        # history). Empty: the turn carries no block.
        kb_additions: str = ""

        # What a digit costs on the loaded tokenizer, for the output budget
        # and the KB stamp (``memory_budget.budget_digit_tokens``, set by the
        # factory): 1.0 when it splits digits one by one, the grouped 0.34
        # otherwise or when unknown -- an over-estimate here silently
        # truncates the answer.
        digit_tokens: float = GROUPED_DIGIT_TOKENS

        # What an image costs on the loaded model (``ImagePricer`` over its
        # ``image_tokens`` rule, set by the factory from the model's files):
        # the output budget, the overflow wording and the first-chunk budget
        # count each image the request carries at that cost, and the stamp
        # names the images it has not measured yet. ``None``: the stored
        # cost, else the unknown fallback.
        image_pricer: Optional[Any] = Field(default=None, exclude=True)

        # A cloud provider's client (``src.agents.cloud_model``) waits this long
        # for every chunk, the first included, instead of the two budgets
        # above, sized for this computer. ``None``: the budgets.
        silence_budget_s: Optional[float] = None

        # The most the model may be asked to write in one call, when its
        # provider says so: the automatic budget never goes past it.
        output_cap: Optional[int] = None

        # Whether a call the engine's context check rejected is retried once
        # with a smaller ``max_tokens`` (see ``preflight_retry_budget``). The
        # compaction summary client turns it off: its cap is deliberate, and a
        # smaller one would silently truncate the summary -- its rejection
        # reaches the summarizer, which takes its size path instead. Titles
        # keep it: the retry is what gives a giant first message a title.
        preflight_retry: bool = True

        # Called when a model call's stream did not end normally (closed by
        # its consumer, cancelled, timed out, failed), AFTER the inner HTTP
        # stream is closed. A call whose preflight rejection was retried and
        # completed ended normally: the rejection came before any prefill, so
        # nothing was cancelled on the child. The factory binds
        # it to the engine handle captured at build time
        # (``engine.note_stream_abandoned(handle)``), so a finalizer that runs
        # after a model swap still flags the child the stream ran against.
        # The MLX engine then sends a barrier request before its next prefix
        # cache reset (``src.engines.mlx_engine``). ``None``: nothing to tell.
        abandon_hook: Optional[Callable[[], None]] = Field(default=None, exclude=True)

        # Called when a model call's stream ended normally, with the
        # ``time.monotonic()`` taken before its request was sent. Bound like
        # ``abandon_hook`` (``engine.note_stream_completed(handle, started)``):
        # the MLX engine lifts the handle's abandoned flag when it was raised
        # before that start -- the child runs one sequence at a time, so a
        # request sent after the cancelled one and complete ran after it, the
        # proof a barrier would give. ``None``: nothing to tell.
        complete_hook: Optional[Callable[[float], None]] = Field(default=None, exclude=True)

        # Called once per model call with the server-reported usage
        # ``(input_tokens, output_tokens, cached_tokens, has_images)``. The
        # factory binds it to the engine handle (``note_call_usage``) on the
        # conversation clients only, so the MLX engine can record
        # what a turn really used next to its memory prediction; the summary
        # and title clients carry none (a title generated while a turn's
        # window is open never enters it). ``None``: nothing to tell.
        usage_hook: Optional[Callable[..., None]] = Field(default=None, exclude=True)

        # Called once per model call, BEFORE it is sent, with the client's own
        # estimate of the request in real tokens. Bound like ``usage_hook``
        # (conversation clients only): a turn whose stream is cut
        # before the usage chunk -- often the heaviest -- is still measured,
        # at that estimate.
        call_start_hook: Optional[Callable[[int], None]] = Field(default=None, exclude=True)

        # ``thread_id=<id>`` of the turn this client serves (the conversation
        # clients only): each call then writes one INFO line with its
        # hop number and token counts, never any content. ``None``: no line.
        call_log_label: Optional[str] = Field(default=None, exclude=True)
        _calls: int = PrivateAttr(default=0)

        def _announce_call(self, messages, tools) -> None:
            hook = self.call_start_hook
            if hook is None:
                return
            try:
                hook(
                    estimate_prompt(
                        messages,
                        tools=tools,
                        digit_tokens=self.digit_tokens,
                        pricer=self._images(),
                    ).total
                )
            except Exception:
                # A measurement aid: losing it costs the estimate of one
                # abandoned turn, never the call.
                logger.warning("Announcing a call's estimated size failed", exc_info=True)

        def _push_usage(self, usage: Any, stamp: Optional[dict]) -> None:
            if self.call_log_label:
                logger.info(
                    f"Model call: {self.call_log_label} hop={self._calls} "
                    f"prompt_tokens={int(usage.get('input_tokens') or 0)} "
                    f"completion_tokens={int(usage.get('output_tokens') or 0)}"
                )
            hook = self.usage_hook
            if hook is None:
                return
            try:
                details = usage.get("input_token_details") or {}
                hook(
                    int(usage.get("input_tokens") or 0),
                    int(usage.get("output_tokens") or 0),
                    int(details.get("cache_read") or 0),
                    bool((stamp or {}).get(REQUEST_HAS_IMAGES_KEY)),
                )
            except Exception:
                # A measurement aid: losing it costs one observation, never
                # the call.
                logger.warning("Pushing a call's usage failed", exc_info=True)

        def _notify_abandoned(self) -> None:
            hook = self.abandon_hook
            if hook is None:
                return
            try:
                hook()
            except Exception:
                # Runs in a ``finally``: a failure here must never replace the
                # exception (or the cancellation) the stream is ending with.
                # The runner flags the same handle again when its turn ends
                # abnormally; this record says the client-level flag was lost.
                logger.warning("Flagging an abandoned model stream failed", exc_info=True)

        def _notify_completed(self, started_at: float) -> None:
            hook = self.complete_hook
            if hook is None:
                return
            try:
                hook(started_at)
            except Exception:
                # The answer is complete: losing this costs one barrier before
                # the next prefix-cache reset, never the call.
                logger.warning("Noting a completed model stream failed", exc_info=True)

        def _images(self) -> ImagePricer:
            """What an image costs on this client's model."""
            return self.image_pricer if self.image_pricer is not None else DEFAULT_PRICER

        def _budgeted_stream(self, messages, estimated, *args, **kwargs):
            """One attempt at the model call, under both watchdog budgets:
            the first chunk's covers the prefill of ``estimated`` tokens and
            the vision encoder's time on the request's images."""
            return stream_with_two_phase_budget(
                super()._astream(messages, *args, **kwargs),
                # Read from the module (not captured) so the budgets stay one
                # source of truth -- and patchable in tests.
                first_budget_s=self.silence_budget_s
                or first_chunk_budget_s(
                    estimated,
                    effective_window_tokens=self.effective_context_tokens,
                    encoder_s=image_encoder_seconds(messages, self._images()),
                ),
                inter_budget_s=self.silence_budget_s or INTER_CHUNK_BUDGET_S,
                estimated_prompt_tokens=estimated,
                model_name=self.model_name,
            )

        async def _bounded_stream(self, bound, messages, estimated, *args, **kwargs):
            """One attempt, its tool calls bounded by ``bound``. A cut closes
            the HTTP response BEFORE the calls are handed over, so the server
            is free while the tools run."""
            async with contextlib.aclosing(
                self._budgeted_stream(messages, estimated, *args, **kwargs)
            ) as stream:
                async for chunk in stream:
                    ready = bound.feed(chunk)
                    if bound.cut:
                        break
                    for out in ready:
                        yield out
                else:
                    ready = bound.finish()
                    bound.read_whole = True
            if (bound.cut or bound.not_whole) and not bound.kept:
                # Nothing to run: the model is asked again, or the runner ends
                # the turn; each writes the record.
                raise RunawayToolCallException(
                    f"No complete tool call: {bound.cut or NOT_WHOLE}",
                    reason=bound.cut or NOT_WHOLE,
                    dropped=bound.dropped,
                )
            if bound.recovered:
                # The model's call, read as it meant it: nothing degraded.
                logger.info(f"Tool call written as text read as a call: model={self.model_name}")
            if bound.commands_read:
                logger.info(
                    f"Shell command called as a tool read as a bash call: "
                    f"calls={bound.commands_read}, model={self.model_name}"
                )
            if bound.dropped or bound.cut not in (None, CUT_WRITTEN_AS_TEXT):
                # The app degraded on its own and the turn goes on with the
                # calls kept: counts only, never the arguments.
                excess = NOT_WHOLE if bound.not_whole else "excess calls dropped"
                logger.warning(
                    f"Tool calls of one model call bounded: "
                    f"reason={bound.cut or excess}, kept={bound.kept}, "
                    f"dropped={bound.dropped}, model={self.model_name}"
                )
            for out in ready + (bound.closing() if bound.cut else []):
                yield out

        def _request_stamp(self, messages, tools) -> Optional[dict]:
            """What the usage chunk of this call is stamped with: the estimate
            of THIS request (the one estimator, tool schemas included),
            whether it carried images and what it knew of them
            (``image_costs.request_image_stamp``: the estimator's charge for
            them, the costs already measured, the new ones), and whether it
            is a FIRST hop (it ends with a user message that bounds a turn:
            a message slipped into the turn does not, ``bounds_a_turn``). ``None`` when the
            messages cannot be estimated: the call then simply carries no
            measurement."""
            try:
                estimate = request_tokens_est(messages, tools)
            except Exception:
                # The stamp is a measurement aid, never a reason to fail a
                # call: an unreadable shape costs this hop's ratio only.
                logger.debug("Request estimate unavailable; no stamp", exc_info=True)
                return None
            last = messages[-1] if messages else None
            stamp = {
                REQUEST_EST_KEY: estimate,
                REQUEST_HAS_IMAGES_KEY: messages_have_images(messages),
                REQUEST_FIRST_HOP_KEY: bounds_a_turn(last),
            }
            try:
                stamp.update(request_image_stamp(messages, self._images()))
            except Exception:
                # A measurement aid: without its image keys this hop measures
                # no ratio and corrects no image (``hop_ratio``).
                logger.debug("Request image stamp unavailable", exc_info=True)
            if self.kb_additions and bounds_a_turn(last):
                block = self.kb_additions.split("\n\n\n\n", 1)[0]
                if block and block in message_text(last):
                    stamp.update(kb_stamp(self.kb_additions, self.digit_tokens))
            return stamp

        def _budget_estimate(self, messages, tools) -> Optional[int]:
            """The request at the output budget's weights (the loaded
            tokenizer's digit weight included), or ``None`` when it cannot be
            estimated: what the ``failed`` line carries next to chars/4."""
            try:
                return estimate_prompt(
                    messages, tools=tools, digit_tokens=self.digit_tokens, pricer=self._images()
                ).total
            except Exception:
                # A log field: an unreadable shape costs the field, never the call.
                logger.debug("Budget estimate unavailable for the failed line", exc_info=True)
                return None

        def _mark_overflow(self, exc: Exception, messages, tools) -> None:
            """On the engine's context overflow, attach to ``exc`` the share
            of the request that is not its history (``alone_share``), and the
            same without the turn's tool rounds, so the runner can tell a
            message too long on its own, or a turn its own steps filled, from
            a conversation that outgrew the window. Any other error is left
            alone."""
            if parse_context_overflow(exc) is None:
                return
            try:
                weighed = {
                    "tools": tools,
                    "digit_tokens": self.digit_tokens,
                    "pricer": self._images(),
                }
                for attribute, rounds in ((ALONE_SHARE_ATTR, True), (MESSAGE_SHARE_ATTR, False)):
                    share = alone_share(messages, tool_rounds=rounds, **weighed)
                    if share is not None:
                        setattr(exc, attribute, share)
            except Exception:
                # The share only picks the wording of the overflow turn: without
                # it the runner names the conversation, as before. The overflow
                # itself is re-raised untouched.
                logger.debug("Overflow share unavailable", exc_info=True)

        def _stamp_usage_chunk(self, chunk, stamp: Optional[dict]) -> bool:
            """Stamp ``chunk`` if it is the one carrying the server's usage;
            True when it did. ONE chunk only: LangChain's ``merge_dicts`` sums
            two differing ints under one key and rejects two differing bools,
            so a stamp on several chunks would corrupt the aggregate."""
            message = getattr(chunk, "message", None)
            if message is None or getattr(message, "usage_metadata", None) is None:
                return False
            if stamp is not None:
                message.response_metadata.update(stamp)
            self._push_usage(message.usage_metadata, stamp)
            return True

        async def _astream(self, messages, *args, **kwargs):
            estimated = estimate_prompt_tokens(messages, self._images())
            tools = kwargs.get("tools")
            stamp = self._request_stamp(messages, tools)
            # What this call may generate: the window minus what the request
            # occupies, in real tokens. Per model call, not per turn -- every
            # hop of a tool turn sends a longer history and gets a smaller
            # budget. A kwarg wins over the constructor's ``max_tokens`` in
            # ``_get_request_payload`` (pinned); ``None`` leaves that value
            # alone, which is what an engine with no reportable window gets.
            # The budget is a MEMORY consumer: it is sized from the working
            # window, not the raw allocation. A client with no working window
            # stamped falls back to the allocated one -- identical to
            # canonical_working_window(allocated, None).
            budget_window = (
                self.working_context_tokens
                if self.working_context_tokens is not None
                else self.effective_context_tokens
            )
            budget = (
                compute_output_budget(
                    messages,
                    budget_window,
                    override=output_budget_override(),
                    tools=tools,
                    digit_tokens=self.digit_tokens,
                    pricer=self._images(),
                )
                if self.auto_output_budget
                else None
            )
            if budget is not None:
                kwargs["max_tokens"] = min(budget, self.output_cap or budget)
            self._announce_call(messages, tools)
            # The call's ordinal in the turn (``Model call:`` lines): taken once
            # here, so a preflight retry below is still the same call.
            self._calls += 1

            # Every attempt is consumed under ``aclosing``: when this
            # generator is closed (GeneratorExit at the yield) or cancelled,
            # the watchdog's ``finally`` closes the HTTP response NOW --
            # never later from a garbage-collector finalizer -- so the child
            # cancels the request at once. Only after that is the abandon
            # hook called.
            ended_normally = False
            usage_seen = False
            bound = ToolCallBound(offered_tool_names(tools), budget_window)
            try:
                yielded = 0
                started_at = time.monotonic()
                try:
                    async with contextlib.aclosing(
                        self._bounded_stream(bound, messages, estimated, *args, **kwargs)
                    ) as stream:
                        async for chunk in stream:
                            yielded += 1
                            if not usage_seen:
                                usage_seen = self._stamp_usage_chunk(chunk, stamp)
                            yield chunk
                    ended_normally = bound.cut is None
                    if ended_normally:
                        self._notify_completed(started_at)
                    return
                except Exception as exc:
                    # The budget was sized from an estimate; mlx_vlm.server
                    # checks the REAL prompt and rejects the whole call when
                    # the two do not fit together. Its rejection NAMES the
                    # exact prompt count, so the one thing missing is now in
                    # hand: retry once with a budget that fits for certain.
                    # Only before the first chunk -- mid-stream there is
                    # nothing to retry, the user has already seen text. Only
                    # once, and only for that specific wire shape, so nothing
                    # else in the 400 space is silently replayed. An operator
                    # pin (ERUDI_MAX_TOKENS) is never substituted: it exists
                    # precisely to reproduce exact budgets, so a preflight
                    # rejection of the pinned value re-raises into the honest
                    # overflow turn instead of silently running a different one.
                    # Never on a client that turned it off (the compaction
                    # summary: a smaller cap would silently truncate it).
                    retry_budget = (
                        preflight_retry_budget(exc, self.effective_context_tokens)
                        if self.preflight_retry
                        and yielded == 0
                        and output_budget_override() is None
                        else None
                    )
                    if retry_budget is None:
                        raise
                    logger.info(
                        f"Output budget overshot the engine's context check; retrying once "
                        f"with the server's own prompt count: max_tokens={retry_budget}, "
                        f"model={self.model_name}"
                    )

                kwargs["max_tokens"] = retry_budget
                bound = ToolCallBound(offered_tool_names(tools), budget_window)
                started_at = time.monotonic()
                # A FRESH watchdog clock on purpose: the rejection came from
                # the preflight, before any prefill, so the first attempt
                # spent essentially none of its budget. The retry is the
                # attempt that actually prefills and must get the full budget
                # its prompt size earns -- charging it for a wait that never
                # happened would recreate the #573 kill on exactly the long
                # turns this path exists for.
                async with contextlib.aclosing(
                    self._bounded_stream(bound, messages, estimated, *args, **kwargs)
                ) as stream:
                    async for chunk in stream:
                        if not usage_seen:
                            usage_seen = self._stamp_usage_chunk(chunk, stamp)
                        yield chunk
                ended_normally = bound.cut is None
                if ended_normally:
                    self._notify_completed(started_at)
            except Exception as exc:
                # Both attempts end here: the first one's overflow that was not
                # retried, and the retry's own.
                self._mark_overflow(exc, messages, tools)
                raise
            finally:
                if self.call_log_label and not usage_seen:
                    # The call ended without the server's usage (it failed, was
                    # cut or abandoned): the one line it still writes carries
                    # the request's estimates, the only sizes known -- chars/4
                    # and the output budget's (the loaded tokenizer's digit
                    # weight). Once per call, after the preflight retry, which
                    # writes the usage line when it succeeds.
                    est = (stamp or {}).get(REQUEST_EST_KEY)
                    budget_est = self._budget_estimate(messages, tools)
                    logger.info(
                        f"Model call: {self.call_log_label} hop={self._calls} "
                        + ("cut" if bound.cut else "failed")
                        + (f" est_prompt_tokens={est}" if est is not None else "")
                        + (f" est_budget_tokens={budget_est}" if budget_est is not None else "")
                    )
                # A call that is not whole raises once the server is done.
                if not ended_normally and not bound.read_whole:
                    self._notify_abandoned()

    return Erudi_Client


@lru_cache(maxsize=1)
def erudi_chat_openai_class():
    """The client of the local inference servers.

    Built lazily, and cached: ``langchain_openai`` must not load at boot
    (issue #160, guarded by ``tests/test_lazy_langchain_imports.py``), so the
    class that inherits from it cannot exist at module import time.

    ``_convert_chunk_to_generation_chunk`` sees every raw streamed chunk dict
    exactly once, before upstream throws the reasoning field away. The
    assumptions it and ``_astream`` rest on are pinned by
    ``tests/test_stream_watchdog.py``.
    """
    from langchain_openai import ChatOpenAI

    class Erudi_Chat_OpenAI(erudi_client(ChatOpenAI)):
        """``ChatOpenAI`` with the app's behaviours and the #554 reasoning carry."""

        def _get_request_payload(self, input_, *, stop=None, **kwargs):
            """Send the token cap as ``max_tokens`` (see the module docstring).

            Stock ``ChatOpenAI`` renames it to ``max_completion_tokens``, which
            mlx_vlm.server silently replaces with its own default. Renaming it
            back here covers every path that builds a payload -- streaming and
            non-streaming alike -- and leaves the value itself untouched.
            """
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            if "max_completion_tokens" in payload:
                payload["max_tokens"] = payload.pop("max_completion_tokens")
            return payload

        def _convert_chunk_to_generation_chunk(
            self, chunk, default_chunk_class, base_generation_info
        ):
            """Carry the servers' dedicated reasoning field to the runner (#554).

            The base conversion drops ``delta.reasoning_content`` /
            ``delta.reasoning``; copy the raw delta's reasoning onto the
            message chunk's ``additional_kwargs`` so the runner can emit it as
            ``thinking`` events. Everything else -- content, tool_call_chunks,
            ``finish_reason`` into ``generation_info`` -- is the base method's
            result, untouched.
            """
            generation_chunk = super()._convert_chunk_to_generation_chunk(
                chunk, default_chunk_class, base_generation_info
            )
            if generation_chunk is None:
                return None
            reasoning = extract_reasoning_delta(chunk)
            if reasoning:
                generation_chunk.message.additional_kwargs[REASONING_KWARG] = reasoning
            return generation_chunk

    return Erudi_Chat_OpenAI
