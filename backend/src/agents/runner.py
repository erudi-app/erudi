"""AgentRunner — the conversation turns' streaming primitive.

One ``create_agent`` per turn. The turn is captured as STRUCTURED EVENTS (#90):
``_astream_events`` yields dicts — ``{"t":"answer",...}``, ``{"t":"thinking",...}``,
``{"t":"tool_call",...}``, ``{"t":"tool_result",...}`` — so thinking and tool
activity are surfaced instead of dropped. ``astream_text`` yields them as they
come: the conversation service frames them as NDJSON and persists a replayable
trace. The history is restored from the checkpointer (only the new message is
sent), and old turns are summarized in the agent state. An Arena panel is an
ephemeral conversation: its turns are these.

Thinking events come from two sources (#554). The primary one is the dedicated
reasoning channel: both local servers extract each family's chain-of-thought
server-side (llama-server's default ``--reasoning-format auto``, mlx_vlm's
native split) and ``Erudi_Chat_OpenAI`` re-attaches it to every streamed chunk
as ``additional_kwargs["reasoning_content"]``. The fallback is the streaming
ThinkSplitter on the content channel, for families whose markers the server
parser does not know. A turn that ends with reasoning but no answer text (asked
for once more when a tool ran, #90) yields a curated empty-answer line -- a
NORMAL answer picked by ``finish_reason``, never the ERROR sentinel, so the
trace survives persistence -- and writes that line into the thread state in
place of the empty assistant message.

On tool-carrying turns (#297), text a model hop streams BEFORE its tool call is
not the answer — it is pre-answer narration (often hallucinated guessing on
small local models: an invented payload figure narrated at length, THEN the
``search_knowledge_base`` call, THEN the grounded answer). Every hop's
post-splitter answer text streams live as ``answer`` events, and the capture
loop notes what the current hop streamed: the moment the hop's first
``tool_call_chunk`` arrives, it emits ONE ``answer_retracted`` event carrying
exactly that text (``ANSWER_RETRACTED_EVENT``, before the ``tool_call``
event), which moves it from the answer to the reasoning, and further text in
that hop streams as ``thinking``. A hop that ends WITHOUT a tool call is the
answer and is never retracted. The text a retraction carries is always the end
of the answer streamed so far: every earlier hop of the turn called a tool, so
its text was retracted already. Narration followed by a tool call is never part
of the stored answer, nor of the answer an interrupted turn is closed with.

Everything runs inside ``engine.generation_guard()`` so model resolution + the
whole stream serialize on the single-model engine and the idle-cleanup monitor
never reaps the model mid-stream. The manual compaction (``acompact``,
``/compact``) takes ``engine.try_generation_guard()`` instead: it is refused,
never queued, while the engine is busy. The model is resolved through
``run_load_detached`` (a turn, a title, a manual compaction): a request
stopped while its model loads leaves at once, and the load finishes in the
background for the next holder of the lock (#818).

That is a model of this computer. A cloud model (#901) takes no lock and loads
nothing: ``turn_target`` says once, at the top of each entry point, where the
model runs, and the target hands over the guard, the client and the engine.

LangChain imports are deferred to the methods that use them (issue #160):
this module is imported at boot by the conversation services, but the
agent stack is only needed on the FIRST turn, so keeping the imports
function-scoped keeps ``import src.main`` fast. ``build_chat_model`` stays a
module-level name — tests monkeypatch ``runner.build_chat_model`` — and is
itself LangChain-free at import time (``ChatOpenAI`` is deferred inside it).
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import math
import time
import uuid
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, AsyncIterator, Awaitable, Callable, Optional, Protocol

from fastapi.concurrency import run_in_threadpool

from src.agents.checkpoint import keep_latest_checkpoint
from src.agents.curated_turns import ERROR_SENTINEL, curated_answer
from src.engines.metal_oom import find_metal_out_of_memory
from src.agents.chat_model import (
    CONSERVATIVE_PREFILL_TOKENS_PER_SEC,
    INTER_CHUNK_BUDGET_S,
    PHASE_FIRST_CHUNK,
    first_chunk_ceiling_s,
    is_child_prefill_timeout,
)
from src.agents.prompts import ATTACHMENTS_LISTING_OPENING
from src.agents.image_costs import IMAGE_COSTS_KWARG, ImagePricer, cost_entries, image_parts
from src.engines.image_tokens import UNKNOWN_RULE, ImageTokenRule
from src.agents.isolated_stream import isolated_stream
from src.agents.mid_turn import (
    USER_INJECTED_EVENT,
    MidTurnSource,
    SlippedCandidate,
    TurnSlipped,
    bounds_a_turn,
    enter_turn,
    pending_notes,
    user_injected_event,
)
from src.agents.model_factory import build_chat_model
from src.agents.output_budget import OUTPUT_BUDGET_FLOOR_TOKENS
from src.agents.overflow import ContextOverflow, parse_context_overflow
from src.agents.reasoning_effort import NO_REASONING_PLAN, EffortPlan
from src.agents.result_room import answer_reserve, within_room
from src.agents.token_accounting import (
    BUDGET_DENSE_TOKENS,
    COUNTER_DENSE_TOKENS,
    COUNTER_WEIGHT_FLOOR,
    SUMMARY_SOURCE_MARKER,
    RequestOverhead,
    counter_text_tokens,
    counter_weight,
    hop_ratio,
    last_human_index,
    message_weights,
    overhead_tokens,
    request_overhead,
    weighted_cost,
)
from src.database.generation_hints import resolve_sampling_defaults, trained_context_window
from src.agents.think_splitter import ThinkSplitter
from src.agents.turn_target import Cloud_Seat, turn_target
from src.cloud.failures import REFUSED as CLOUD_REQUEST_REFUSED, TRANSIENT as CLOUD_TRANSIENT
from src.core import config
from src.core.error_detail import clean_detail, error_detail, exception_chain, sanitize
from src.core.exceptions import (
    CloudCallException,
    AppBaseException,
    CompactionFailedException,
    ConversationNotFoundException,
    DatabaseException,
    EngineBusyException,
    EngineException,
    GenerationTimeoutException,
    RunawayToolCallException,
    ModelLoadCancelledException,
    StateConflictException,
    log_level_for_status,
)
from src.core.logging import logger
from src.core.request_context import get_request_id
from src.engines.base_engine import (
    HOLDER_COMPACT,
    HOLDER_CONVERSATION,
    HOLDER_TITLE,
    BaseEngine,
    GenerationHolder,
    run_reset_shielded,
    wait_shielded,
)
from src.engines.memory_brake import (
    NOTICE_ACTED,
    NOTICE_EXTERNAL,
    POINT_TURN_END,
    POINT_TURN_START,
)
from src.engines.memory_budget import MemoryBudget, budget_digit_tokens
from src.engines.working_window import canonical_working_window, trigger_tokens

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver


# Auto-summarization (compaction) fires at the conversation's compaction
# threshold (#607: a whole percent from 50 to 90, 80 by default, set at
# creation from the model's saved defaults or the global default) of the
# WORKING window, through ONE helper
# (``src.engines.working_window.trigger_tokens``, which also always leaves the
# answer the output budget's floor and margin). The working window is the
# smaller of two values recomputed PER TURN (``_build_middleware`` runs after
# the child spawned, so both are fresh):
#   1. the ALLOCATED context window (``BaseEngine.effective_context_tokens``;
#      on Apple Silicon, already lowered to the memory bound the child
#      enforces when memory binds -- ``BaseEngine.memory_bound_tokens``; on
#      the CPU engine, the window it sized from the RAM budget at spawn);
#   2. the MEMORY ceiling (Apple Silicon) -- the conversation token count at
#      which the child's predicted footprint reaches the memory budget
#      (``MemoryBudget.tokens_at_ceiling``, a measured prior; no margin is
#      stacked on top of it).
# Token pressure is the only trigger while a working window is known: a
# message count says nothing about the window (a tool round adds two messages).
# Once triggered, older turns are summarized by the same local model and
# replaced in the checkpointer state; the Message table keeps the full history
# for display.
# The summary prompt handed to the compaction middleware. The library default
# is a generic extraction prompt, and the release recette proved it LOSSY on
# small local models: summarizing 11 messages of a 4B conversation, it kept
# the dominant interaction pattern and dropped the one user-stated fact (a
# name planted early on), which a follow-up then answered wrongly. Compaction
# is this app's memory resolver, so the prompt puts concrete facts FIRST.
# Search results stay in the requests until a compaction absorbs their turn,
# so the summary is what keeps them afterwards: when there are some, their
# key facts and sources (document name or URL) come next. Images stay too,
# so when the summary request carries some (``summary_request``: each named
# ``[image N]`` on its message's line, the images after the transcript in
# that order), ``{image_line}`` asks for one sentence per image, attached to
# the user message whose line names it, and for each ``[image]`` mention (an image the
# summary's budget could not carry) to stay as it is; a request without an
# image part -- a model that sees no image, a part without images -- has no
# image line. The template rides the ``SUMMARY_TRIM_MEMORY_MARGIN_TOKENS`` of
# the trim budget, so its size is pinned (``test_tool_result_memory.py``:
# 224 tokens at most); the image line is paid out of the pool's own budget
# (``_bound_pool``).
# ASCII, addressed to the summarizing model.
SUMMARY_PROMPT = (
    "Summarize the conversation below for the assistant's own memory. "
    "FIRST, list every concrete fact the user stated about themselves or "
    "their world (names, numbers, dates, preferences, decisions), each on "
    "its own line, exactly as stated -- these lines are the summary's most "
    "important content and must never be dropped or generalized. "
    "If the conversation contains search results, NEXT list their key facts "
    "and sources (document or URL). "
    "{image_line}"
    "THEN describe in a few sentences what was discussed and what the "
    "assistant did. Do not invent anything; omit nothing the user asked to "
    "remember. Use no headings and no labels, only those lines and then "
    "plain sentences. {language_line}\n\nConversation:\n{messages}"
)
# What ``{image_line}`` becomes when the summary request carries an image.
SUMMARY_IMAGE_LINE = (
    "The images follow the conversation, in the order of their numbers: for "
    "EACH, write ONE sentence that describes it, attached to the user message "
    "whose line carries its [image N]; keep each [image] mention as it is. "
)
# What ``{language_line}`` becomes: the language of the user's recent messages,
# named when detection is confident, otherwise the generic line (never a
# default language). The summary has no fixed headings to translate: the
# structure is language-neutral (facts lines, then sentences), so the one
# instruction covers the whole text.
SUMMARY_LANGUAGE_LINE = (
    "Write the whole summary in {language}, the language of the user's messages."
)
SUMMARY_LANGUAGE_LINE_GENERIC = (
    "Write the whole summary in the same language as the user's messages."
)
# How many of the latest user messages decide the summary's language.
SUMMARY_LANGUAGE_MESSAGES = 6


def build_summary_prompt(
    messages: list, template: str = SUMMARY_PROMPT, *, images: bool = False
) -> str:
    """The summary template with its language line and its image line (when
    ``images``: the request carries image parts), ``{messages}`` left to fill.

    The language is read from the last user messages of the conversation being
    summarized, a message with images by its text parts (``user_text``); the
    previous summary (a human-role message the middleware inserts) and the
    model's own answers do not count.
    """
    from src.agents.language import language_name

    users = [
        text
        for m in messages
        if bounds_a_turn(m) and not is_previous_summary(m)
        for text in [user_text(m.content)]
        if text and not text.startswith(SUMMARY_MESSAGE_PREFIX)
    ]
    language = language_name(users[-SUMMARY_LANGUAGE_MESSAGES:])
    line = (
        SUMMARY_LANGUAGE_LINE.format(language=language)
        if language
        else SUMMARY_LANGUAGE_LINE_GENERIC
    )
    return template.replace("{language_line}", line).replace(
        "{image_line}", SUMMARY_IMAGE_LINE if images else ""
    )


def user_text(content: Any) -> str:
    """The words of a user message: its string, or the text parts of a list
    of parts, each ``[image]`` mention and the notes of a stop
    (``STOPPED_QUESTION_NOTE``, ``CUT_ANSWER_USER_NOTE``, English whatever the
    user writes) left out."""
    from src.agents.middleware import IMAGE_MARKER

    if isinstance(content, str):
        return _without_stop_notes(content)
    if not isinstance(content, list):
        return ""
    return " ".join(
        text
        for p in content
        if isinstance(p, dict)
        and p.get("type") == "text"
        and isinstance(p.get("text"), str)
        and p["text"] != IMAGE_MARKER
        for text in [_without_stop_notes(p["text"])]
        if text
    )


def _without_stop_notes(text: str) -> str:
    """``text`` without the notes a stop puts around a message's words
    (``CUT_ANSWER_USER_NOTE`` before them, ``STOPPED_QUESTION_NOTE`` or
    ``CUT_ANSWER_NOTE`` after them)."""
    if text.startswith(CUT_ANSWER_USER_NOTE):
        text = text[len(CUT_ANSWER_USER_NOTE) :].lstrip()
    for note in (STOPPED_QUESTION_NOTE, CUT_ANSWER_NOTE):
        if text.endswith(note):
            text = text[: -len(note)].rstrip()
    return text


def _has_image_part(message: Any) -> bool:
    return bool(image_parts(getattr(message, "content", None)))


# How an image of the summary request is named on the line of its message.
SUMMARY_IMAGE_LABEL = "[image {}]"


def _summary_line(message: Any, first_image: int = 1) -> str:
    """One message of the summarizer's transcript, as ``get_buffer_string``
    writes it, its content as text: each ``[image]`` mention in its place,
    and each image part as its number (``[image N]``, counted from
    ``first_image``) where it was."""
    from langchain_core.messages.utils import get_buffer_string

    content = getattr(message, "content", None)
    if isinstance(content, list):
        words = []
        number = first_image
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and part.get("text"):
                words.append(part["text"])
            elif image_parts([part]):
                words.append(SUMMARY_IMAGE_LABEL.format(number))
                number += 1
        message = message.model_copy(update={"content": " ".join(words).strip()})
    return get_buffer_string([message])


def summary_request(messages: list, template: str = SUMMARY_PROMPT) -> Any:
    """What the summarizer is sent for ``messages`` (the previous summary and
    the bounded pool): the template filled with its language line and the
    transcript, one line per message (``get_buffer_string``'s), substituted
    last so a "{...}" in it stays text. A plain string when no message
    carries an image part (every summary before images stayed). Otherwise
    ONE user message: the text, where the line of each message names each of
    its images by its number (``[image N]``) in its place, then the images in
    that order, and the image line asks for one sentence per image, attached
    to the message whose line carries its number. The numbers, not the
    images' place among the parts, tie each image to its message: mlx-vlm
    keeps only the text of the parts and puts every image of a message in
    one block (``prompt_utils``), so one rule holds on every engine. The
    message carries the stored costs of those images, in order
    (``IMAGE_COSTS_KWARG``), for the chat client's budgets: ``[message]``."""
    from langchain_core.messages import HumanMessage

    images = any(_has_image_part(m) for m in messages)
    prompt = build_summary_prompt(messages, template, images=images)
    head, _sep, tail = prompt.partition("{messages}")
    if not images:
        return (head + "\n".join(_summary_line(m) for m in messages) + tail).rstrip()
    lines: list = []
    attached: list = []
    costs: Optional[list] = []
    for message in messages:
        lines.append(_summary_line(message, len(attached) + 1))
        own = image_parts(getattr(message, "content", None))
        if not own:
            continue
        attached.extend(own)
        entries = (getattr(message, "additional_kwargs", None) or {}).get(IMAGE_COSTS_KWARG)
        if costs is not None and isinstance(entries, list) and len(entries) == len(own):
            costs.extend(entries)
        else:
            # One image without its entry: the client prices them all itself.
            costs = None
    text = (head + "\n".join(lines) + tail).rstrip()
    kwargs = {IMAGE_COSTS_KWARG: costs} if costs else {}
    return [
        HumanMessage(content=[{"type": "text", "text": text}, *attached], additional_kwargs=kwargs)
    ]


def _summary_pool(pool: list, *, vision: bool, single_image: bool) -> list:
    """The pool as the summary request may carry it: every image when the
    loaded model positively sees images (``vision``), the last one only when
    it reads one per request (``single_image``), none otherwise -- the model
    the conversation started with may have seen images the one loaded now
    cannot (the thread keeps them). An image left out is its ``[image]``
    mention, in its message (``_with_mentions``)."""
    from src.agents.middleware import reduced_positions

    plan = reduced_positions(pool, vision=vision, single_image=single_image)
    return [_with_mentions(m, plan[i]) if i in plan else m for i, m in enumerate(pool)]


def _with_mentions(message: Any, kept: tuple) -> Any:
    """``message`` keeping the images ``kept`` (their index among its
    images), each other one an ``[image]`` text part in its place: the
    content stays a list of parts, so the mention is a part of its own that
    the text cut keeps (``_cut_to_cap``)."""
    from src.agents.middleware import images_as_sent

    return images_as_sent(message, kept, flatten=False)


def _mention_oldest_images(pool: list, budget: int, counter: Any) -> list:
    """``pool`` with its OLDEST images turned into their ``[image]`` mention,
    one at a time, until it fits ``budget`` (``counter``, real costs) or
    has no image left: an image cannot be cut, and the text is shared out
    only once every image is a mention (``_bound_for_summary``)."""
    from src.agents.middleware import image_indexes

    pool = list(pool)
    kept = {i: list(range(len(image_indexes(m)))) for i, m in enumerate(pool)}
    originals = list(pool)
    order = [(i, k) for i, m in enumerate(pool) for k in kept[i]]
    for i, k in order:
        if counter(pool) <= budget:
            break
        kept[i].remove(k)
        pool[i] = _with_mentions(originals[i], tuple(kept[i]))
    return pool


# The window-less fallback pair. When no working window is known (a llama
# ``/props`` read that failed, an MLX artefact without a context length, and
# no memory ceiling), there is no token threshold to test: compaction fires at
# ``SUMMARY_TRIGGER_MESSAGES`` messages and keeps the last
# ``SUMMARY_KEEP_MESSAGES``. Without it the conversation would grow until
# every turn overflows. Neither applies while a window is known.
SUMMARY_TRIGGER_MESSAGES = 20
SUMMARY_KEEP_MESSAGES = 10
# The amber warning's threshold (Y of #612): it shows only when the machine's
# memory bounds the loaded child's window (``memory_bound_tokens``) and, even
# after compacting to the kept budget, the next request would fill 85 % of the
# working window (see ``_memory_warning_event``). When the model's own window
# binds, memory is not the limiting factor and no memory warning applies. It
# is the warning's threshold ONLY: the compaction ceiling is the honest one,
# with no margin stacked on top (the prior carries its own margin,
# ``memory_budget``).
MEMORY_WARNING_FRACTION = 0.85

# What a compaction keeps (#611). With a known working window the kept tail
# is bounded in tokens only: at most ``KEEP_FRACTION`` of the window. With
# token pressure the only trigger, a count of kept messages cannot re-fire
# anything, so a message cap on top would only discard recent context that
# fits the budget and bring the next compaction sooner.
# The budget leaves room for the summary and a margin under the trigger T
# (``trigger_tokens(W, pct)``), so with ordinary messages the post-compaction
# state stays under ``T - margin`` for every window and threshold and the next
# turn does not re-fire it (the exceptions ``compaction_cutoff`` documents
# keep more): ``max(1, min(0.4 W, T - summary_cap(W) - margin))`` with
# ``margin = max(256, T // 5)``. Below 1172 tokens the trigger is ``W - 768``
# at every threshold, and that room is non-positive (or a single token): the
# keep falls to its floor of one token. The margin scales with the trigger so
# a low threshold still leaves room to grow: at 50 % of a 4096-token window a
# compaction leaves ~410 tokens under the trigger -- the next one comes about
# a turn or two later --, ~820 at 8192. At 80 % the keep is unchanged for a
# window of 2229 tokens or more (the 0.4 W bound binds there). 0.4 is a
# design value, not a measurement: it trades kept detail for room to grow
# before the next compaction.
KEEP_FRACTION = 0.4
POST_COMPACTION_MARGIN_TOKENS = 256
POST_COMPACTION_MARGIN_DIVISOR = 5

# The summary's own length is BOUNDED: the summary client is built with
# ``max_tokens = summary_cap(W)`` and no automatic output budget (which would
# otherwise hand it the whole window minus the prompt). An eighth of the
# window, clamped to [128, 1024].
SUMMARY_CAP_FLOOR_TOKENS = 128
SUMMARY_CAP_CEILING_TOKENS = 1024

# How much history the summarizer reads. LangChain trims what it summarizes to
# 4000 tokens by default (strategy "last"), so with a big window the previous
# summary would fall out of the summarizer's input and its facts would be lost
# at every compaction. With a known window and its trigger T the budget is
#   max(256, min(max(4000, T - cap),
#                W - 2 cap - 256,
#                (W_alloc - 2 cap - 512) // 2))
# -- the second term keeps the summarizer prompt (input + the prepended
# previous summary + the summary it writes, each up to ``cap``, + the
# template, within the 256-token margin) inside the MEMORY window, the third
# inside the ALLOCATED window. The counter is in real
# tokens now (a measured ratio), but that ratio is a whole-REQUEST average: an
# English system prompt and tool schemas around a CJK history (O_est 1500 at
# r ~ 1.1, history at r ~ 3: r = 2.37) under-count the history by ~1.3x. The
# factor 2 covers that heterogeneity; with no factor the summarizer prompt at
# W = 8192 would leave ~9 % of slack in the allocated window. The previous
# summary is always prepended on top of this budget, never trimmed away.
SUMMARY_TRIM_DEFAULT_TOKENS = 4000
SUMMARY_TRIM_FLOOR_TOKENS = 256
SUMMARY_TRIM_MEMORY_MARGIN_TOKENS = 256
SUMMARY_TRIM_ALLOCATED_MARGIN_TOKENS = 512
SUMMARY_TRIM_HETEROGENEITY_FACTOR = 2

# chars per token of ``count_tokens_approximately`` (its default), used to
# cut an oversized message to a token budget (divided by the message's own
# weight, so the cut is in real tokens).
_APPROX_CHARS_PER_TOKEN = 4
# Room left for the role and per-message overhead when cutting a message.
_TRUNCATION_OVERHEAD_TOKENS = 16
# The fair-share bound of the summarizer's input (``_bound_for_summary``).
# Below the floor cap the pool holds too many messages for the budget and the
# oldest are dropped instead of cutting every message to a stump. A cut
# message keeps its head and its tail around the ASCII omission marker --
# attachments come BEFORE the user's question (``prepend_attachment_block``),
# so a head-only cut would erase the question.
_BOUND_FLOOR_TOKENS = 64
_BOUND_HEAD_SHARE = 2 / 3
_OMITTED_MARKER = "[... {} characters omitted ...]"

# The summary message LangChain inserts (``_build_new_messages``, pinned in
# tests/test_compaction_keep.py) and the marker it carries.
SUMMARY_MESSAGE_PREFIX = "Here is a summary of the conversation to date:\n\n"
# When a summary is too short to stand for what the summarizer read
# (``summary_rejection``), in the counter's tokens of their text: below
# ``max(SUMMARY_MIN_TOKENS, min(SUMMARY_MIN_RATIO * read,
# SUMMARY_SHORT_CEILING_TOKENS))``. Measured on the summaries stored in local
# conversation backups: healthy ones run 388 to 1,060 characters, at least 0.6
# of what they read on small pools; the degenerate ones are 8 to 41 characters
# ("Bonjour.", "None of the above messages were provided.", 0.001 to 0.038 of
# what they read). The floor (about 13 Latin characters, 4 Chinese ones) lets
# the short summary of a one- or two-message pool through; the ceiling (about
# 80 Latin characters, twice the longest degenerate one) keeps a large pool
# from asking more than a short summary can carry.
SUMMARY_MIN_TOKENS = 4
SUMMARY_MIN_RATIO = 0.05
SUMMARY_SHORT_CEILING_TOKENS = 24
# How similar to the last question or answer it read a summary may be before
# it counts as a copy of it (difflib ratio of the normalized texts).
SUMMARY_COPY_SIMILARITY = 0.9
# A copy is degenerate only when it is short for what was read: a recap the
# user asked for ("recap everything") is the last answer AND a summary. Below
# this share of what it read, a copy of the last message is rejected.
SUMMARY_COPY_MAX_RATIO = 0.2
# A summary that merely repeats the PREVIOUS summary is stale -- the model
# learned nothing from the new turns it read. Stale when BOTH hold: the new
# turns read weigh enough to deserve a new summary (at least
# ``SUMMARY_MIN_TOKENS`` and ``SUMMARY_STALE_MIN_NEW_RATIO`` of the previous
# summary -- below that the copy IS the right summary: the pool after
# ``[S1, "OK", "thanks"]`` adds nothing), and the new summary ADDS almost
# nothing to the previous one: fewer normalized characters outside difflib's
# matching blocks against it (``_novel_chars``) than
# ``max(SUMMARY_STALE_NOVEL_FLOOR_CHARS, SUMMARY_STALE_NOVEL_SHARE * previous)``.
# A legitimate incremental summary -- the previous one carried forward plus a
# sentence about the new turns -- is over 0.9 similar to S1 whenever S1 is
# long, so similarity cannot be the criterion; what the summary ADDS can.
SUMMARY_STALE_MIN_NEW_RATIO = 0.5
SUMMARY_STALE_NOVEL_FLOOR_CHARS = 40
SUMMARY_STALE_NOVEL_SHARE = 0.05
# After an automatic compaction whose summary failed or was rejected, the next
# ``COMPACTION_PAUSE_MESSAGES`` user messages run without one: a failing
# summary is not retried on every turn (one model call each, reading the whole
# pool), and by the retry the pool has grown by four exchanges, so the
# summarizer reads a different input. The pause lives in the thread state,
# under ``COMPACTION_PAUSE_KEY``: the id of the user message whose compaction
# failed. A history rewritten since (``/compact``) no longer holds it, which
# ends the pause.
COMPACTION_PAUSE_MESSAGES = 4
COMPACTION_PAUSE_KEY = "erudi_compaction_paused_at"
# A truncation (an edit, a regenerate) writes the thread first, the table
# second (``ConversationService``). This key, a channel of the thread state
# set in the same checkpoint as the removal (``AgentRunner.atruncate_thread``)
# and cleared once the table commits, carries the identity of the truncated
# row and the repair's ceiling, the conversation's greatest row id at the
# thread write (``{"message_id", "client_turn_id", "ceiling"}``), across a
# failure between the two writes: the next gesture or turn finishes the
# table truncation from it, deleting no row above the ceiling
# (``ConversationService._settle_pending_truncation``).
PENDING_TRUNCATION_KEY = "erudi_pending_truncation"
# How long clearing the pending key may take inside a gesture's exclusive
# section (the repair of a half-done truncation runs it there): short, so the
# section's budget stays under what the work after it waits
# (``turns.SECTION_WAIT_S``: 15 + 2 + 10 < 30). The saver's lock is FIFO, so
# the clear waits for at most one #815 prune batch (1 s statement timeout)
# before its own write; and a clear that fails is tolerated everywhere -- the
# key's target is gone, so the next gesture or turn clears it and deletes
# nothing.
PENDING_CLEAR_TIMEOUT_S = 2.0
# How long the clear after a truncation's commit may take, out of the section:
# nothing waits on it, so it affords queuing behind two #815 prune batches
# (1 s statement timeout each) plus its own write.
PENDING_CLEAR_SETTLED_TIMEOUT_S = 5.0
# The threads known to carry no pending truncation, so the turns and the
# message fetches do not read a checkpoint to learn it again (the state read
# deserializes the whole message list). Fed only where no write can race it:
# a clear that committed, and a read that found nothing while its caller held
# the conversation alone (``cache_clean``); a truncation that writes the key
# removes its thread first. A stale entry after a thread is deleted is
# harmless: a fresh thread has no key.
_NO_PENDING_TRUNCATION: set = set()


def summarization_triggers(working_window: Optional[int], pct: int) -> list:
    """The one-clause trigger list for ``SummarizationMiddleware``.

    ``working_window`` is the ONE canonical working context window
    (``src.engines.working_window.canonical_working_window`` -- the minimum of
    the allocated window and the memory ceiling, over whichever candidates are
    known). With a known window, ``trigger_tokens(W, pct)`` -- ``pct`` is the
    conversation's compaction threshold -- is the only trigger: token
    pressure. The memory fold happens at the call
    site, so this function sees a single value: ``None`` (no window and no
    memory ceiling), like any non-positive or non-int value, leaves the
    ``SUMMARY_TRIGGER_MESSAGES`` message fallback alone.

    Deliberately never ``("fraction", ...)``: that form needs a
    ``model.profile`` our local chat clients do not carry (the middleware's
    ``__init__`` would raise). The middleware tests the token clause against
    ``count + O`` in real tokens (``_should_summarize``).
    """
    if _known_window(working_window):
        return [("tokens", trigger_tokens(working_window, pct))]
    return [("messages", SUMMARY_TRIGGER_MESSAGES)]


def _close_memory_window(
    engine: Any, token: Any, *, abandoned: bool, compaction_threshold: int
) -> None:
    """Close the turn's memory measurement window, with the compaction
    threshold the turn ran at -- the memory brake judges the turn's largest
    request against that trigger. A failure costs the observation, never the
    turn (one WARNING)."""
    if token is None:
        return
    try:
        engine.end_memory_window(
            token, abandoned=abandoned, compaction_threshold=compaction_threshold
        )
    except Exception:
        logger.warning("Closing the memory measurement window failed", exc_info=True)


def _memory_bound_of(engine: Any) -> Optional[int]:
    """The loaded child's memory bound (``BaseEngine.memory_bound_tokens``),
    read defensively like the window probe: an engine without the accessor
    has none."""
    probe = getattr(engine, "memory_bound_tokens", None)
    return probe() if callable(probe) else None


# The ``memory_warning`` event a brake notice becomes (a turn end consumes the
# notice): a shrink means the conversation is now summarized earlier; pressure
# the conversation does not cause changes nothing for it.
_BRAKE_WARNINGS = {
    NOTICE_ACTED: {"t": "memory_warning", "reason": "pressure"},
    NOTICE_EXTERNAL: {"t": "memory_warning", "reason": "pressure_external"},
}

# The ``memory_reload`` reason of a reload the memory brake caused (an unload
# under pressure, or a respawn with a smaller window). The idle delay and the
# Unload button carry theirs on the engine's record (``take_idle_reload``).
RELOAD_REASON_MEMORY = "memory"


def _conversation_id_of(thread_id: Any) -> Optional[int]:
    """The conversation id a thread id names (the app's threads are
    ``str(conversation_id)``); None for anything else."""
    try:
        return int(thread_id)
    except (TypeError, ValueError):
        return None


def _adopt_loaded_model(engine: Any, llm: Any) -> None:
    """Re-key the loaded child to this turn's model when it already serves
    its weights -- a KB assistant and its base share one artifact (#755) --
    read defensively like the other engine probes. Runs under the generation
    lock, before every id-keyed probe: at the start of a turn and of a
    manual compaction, the reload announcements, the ``turn_start`` brake
    sample and the contention check all compare the loaded id.

    ``llm`` is the row the service fetched before queuing on the lock; the
    row is not re-checked here (no session on this path). A turn whose
    assistant was deleted while it waited can therefore re-key the child to
    the deleted id -- harmless and self-healing: an assistant delete keeps
    the weights, the turn answers on them, ``GET /llms/loaded`` reads an id
    without a row as null meanwhile, and the next turn, unload or delete
    re-keys or clears the id again."""
    probe = getattr(engine, "adopt_loaded_model", None)
    if callable(probe):
        probe(getattr(llm, "id", None), getattr(llm, "link", None))


def _brake_reload_pending(engine: Any, llm: Any) -> bool:
    """Whether this turn reloads a model the memory brake unloaded, read
    defensively like the other engine probes. The llm's link names its
    weights, so a record left under a sibling id on the same artifact
    answers too (#755)."""
    probe = getattr(engine, "brake_reload_pending", None)
    if not callable(probe):
        return False
    return bool(probe(getattr(llm, "id", None), getattr(llm, "link", None)))


def _unload_reason_peeked(engine: Any, llm: Any) -> Optional[str]:
    """``_unload_reason_taken`` without consuming the record: a turn reads
    it before the load and takes it once the model is resolved, so a turn
    stopped during the load leaves it for the next one (#818)."""
    probe = getattr(engine, "take_idle_reload", None)
    if not callable(probe):
        return None
    reason = probe(getattr(llm, "id", None), getattr(llm, "link", None), consume=False)
    return reason if isinstance(reason, str) else None


def _unload_reason_taken(engine: Any, llm: Any) -> Optional[str]:
    """Why this turn reloads a model the idle delay (``"idle"``) or the
    user's Unload button (``"manual"``) unloaded, None otherwise (the record
    is consumed), read defensively like the other engine probes. The llm's
    link names its weights, so the record of an unload taken under a sibling
    id on the same artifact answers too (#755)."""
    probe = getattr(engine, "take_idle_reload", None)
    if not callable(probe):
        return None
    reason = probe(getattr(llm, "id", None), getattr(llm, "link", None))
    return reason if isinstance(reason, str) else None


def _respawned(outcome: Any) -> bool:
    """Whether a brake sample's outcome restarted the child (``respawn``,
    ``shrink+respawn``, or a ``respawn-failed`` whose model reloads now)."""
    action = getattr(outcome, "action", None)
    return isinstance(action, str) and "respawn" in action


def _bound_footprint_of(engine: Any) -> Optional[int]:
    """What a memory-bound child holds whatever the conversation does
    (``BaseEngine.memory_bound_footprint_bytes``), read defensively."""
    probe = getattr(engine, "memory_bound_footprint_bytes", None)
    return probe() if callable(probe) else None


def _consume_brake_notice(engine: Any) -> Optional[str]:
    """The memory brake's pending notice, consumed (None without one)."""
    probe = getattr(engine, "consume_brake_notice", None)
    return probe() if callable(probe) else None


# The ``memory_warning`` event another app taking the graphics card becomes
# (the CUDA engine's eviction gauge on Windows): no size to quote.
_GPU_CONTENTION_WARNING = {"t": "memory_warning", "reason": "gpu_contention"}


def _gpu_contention_active(engine: Any) -> bool:
    """Whether the loaded child's last eviction-gauge reading says another
    app is taking the card (``BaseEngine.gpu_contention_state``), read
    defensively like the other engine probes."""
    probe = getattr(engine, "gpu_contention_state", None)
    state = probe() if callable(probe) else None
    return isinstance(state, dict) and bool(state.get("active"))


def _serves_turn_model(engine: Any, llm: Any) -> bool:
    """Whether the loaded, live child serves ``llm`` (``loaded_child_for``),
    read defensively like the other engine probes: an engine without the
    probe serves nothing."""
    probe = getattr(engine, "loaded_child_for", None)
    return callable(probe) and bool(probe(getattr(llm, "id", None)))


def _track_memory_warning(engine: Any, thread_id: Optional[str], active: bool) -> None:
    """Per-conversation warning state on the loaded child's handle, with ONE
    INFO line at each transition (start, end). Lost when the child is reaped
    or swapped: the next warning simply starts again."""
    handle = getattr(engine, "_model", None)
    if not isinstance(handle, dict):
        return
    state = handle.setdefault("warning_state", {})
    if active and thread_id not in state:
        state[thread_id] = True
        logger.info(f"Memory warning started: thread_id={thread_id}")
    elif not active and thread_id in state:
        state.pop(thread_id, None)
        logger.info(f"Memory warning ended: thread_id={thread_id}")


def _flag_abandoned(abandon_hook: Any) -> None:
    """Flag the child a turn or title ran against, from an ``except
    BaseException`` that re-raises.

    A failure of the hook must never replace the exit in flight (the
    consumer's GeneratorExit or cancellation): it is one WARNING with its
    traceback instead, like ``Erudi_Chat_OpenAI._notify_abandoned``.
    """
    if abandon_hook is None:
        return
    try:
        abandon_hook()
    except Exception:
        # The exit in flight is what propagates; this record says the
        # runner-level flag was lost (the next reset then skips its barrier).
        logger.warning("Flagging an abandoned turn failed", exc_info=True)


def _engine_overrides(engine: Any, hook_name: str) -> bool:
    """Whether ``engine`` implements the prefix-cache, memory-window or
    memory-brake hook ``hook_name`` itself, rather than inheriting
    ``BaseEngine``'s no-op.

    MLX implements all of them; the CPU and CUDA engines implement the
    memory brake and the turn's window (``brake_point``,
    ``begin_memory_window``) and none of the prefix-cache hooks, which must
    stay strict no-ops there: no reset thread, no
    ``BaseEngine._pending_reset`` -- so the runner calls ``run_reset_shielded``
    only for an engine that overrides the hook. An override anywhere in the
    engine's class hierarchy counts.
    """
    hook = getattr(engine, hook_name, None)
    if not callable(hook):
        return False
    base = getattr(BaseEngine, hook_name)
    return getattr(hook, "__func__", hook) is not getattr(base, "__func__", base)


async def reset_prefix_after_rewrite(engine: Any) -> None:
    """The prefix-cache reset a rewritten history needs (MLX; nothing on
    llama.cpp), shielded: the old prefix is garbage once the history is
    rewritten. Every compaction, automatic or manual, goes through here."""
    if _engine_overrides(engine, "on_history_rewritten"):
        await run_reset_shielded(engine.on_history_rewritten)


def frozen_weights(
    messages: Any, past_ids: frozenset = frozenset()
) -> tuple[dict, Optional[float]]:
    """``({message id: weight}, r)`` for a list of messages AS SENT, decided
    once from the whole list (``token_accounting.message_weights`` with the
    counter's settings; ``past_ids``, the past search results among them,
    never cost less than their own weight)."""
    messages = list(messages)
    weights, ratio = message_weights(
        messages,
        dense=COUNTER_DENSE_TOKENS,
        weight_floor=COUNTER_WEIGHT_FLOOR,
        past_ids=past_ids,
    )
    by_id = {
        message.id: weight
        for message, weight in zip(messages, weights)
        if getattr(message, "id", None) is not None
    }
    return by_id, ratio


def real_token_count(
    messages: Any,
    weights_by_id: Optional[dict] = None,
    past_ids: frozenset = frozenset(),
    *,
    pricer: Optional[ImagePricer] = None,
    image_plan: Optional[dict] = None,
) -> int:
    """THE token counter of compaction, in real tokens, over the messages AS
    SENT: each message costs ``ceil(weight * chars/4 of that copy's text)``
    plus what its images cost the request (``pricer``, the loaded model's:
    the cost stored in the message, recomputed by that model's formula when
    it was stored for another family; ``None``: the stored cost, else the
    unknown fallback). A message whose id is in ``image_plan``
    (``middleware.image_plan``) is sent with only the images the plan keeps,
    every other one as its ``[image]`` marker -- a model that reads one
    image per request, or one that sees no image -- and costs that copy
    (``middleware.images_as_sent``): an image the request does not carry
    never counts.

    ``weights_by_id`` is frozen once per call from the full state
    (``frozen_weights``), so the count works on any list it is handed --
    suffixes, the summarizer's bounded pool, partial copies (same id,
    shorter content: they cost their share). A ToolMessage whose id is in
    ``past_ids`` (``past_tool_result_ids``) is sent as its light copy -- its
    content and sources, without the instruction lines -- and costs that
    copy at the weight frozen for it. A message nothing was frozen for (a
    new summary, a re-ided copy) gets the counter's rule 2 on the fly.
    Additive: ``count(a + b) == count(a) + count(b)``.

    A distinct function on purpose: handed ``count_tokens_approximately``
    itself, LangChain's ``SummarizationMiddleware`` swaps in a variant that
    rescales the count with the last AI message's reported usage -- a stale
    total that counts messages compaction already removed.
    """
    if past_ids:
        from src.agents.middleware import past_result_copy
    if image_plan:
        from src.agents.middleware import images_as_sent

    weights_by_id = weights_by_id or {}
    total = 0
    for message in messages:
        message_id = getattr(message, "id", None)
        if past_ids and message_id in past_ids:
            message = past_result_copy(message)
        if image_plan and message_id in image_plan:
            message = images_as_sent(message, image_plan[message_id])
        weight = weights_by_id.get(message_id) if message_id is not None else None
        if weight is None:
            weight = counter_weight(message)
        total += weighted_cost(message, weight, pricer)
    return total


def _known_window(window: Any) -> bool:
    """A real positive int (``bool`` rejected): a working window the trigger
    and the keep can be sized from."""
    return isinstance(window, int) and not isinstance(window, bool) and window > 0


def _positive_window(window: Any) -> Optional[int]:
    """``window`` when it is a known window (``_known_window``), else ``None``."""
    return window if _known_window(window) else None


def summary_cap(working_window: int) -> int:
    """The summary's token cap for this working window: ``W // 8`` clamped
    to [128, 1024]. Also the summary size the keep budget and the amber
    warning projection reserve."""
    return max(SUMMARY_CAP_FLOOR_TOKENS, min(SUMMARY_CAP_CEILING_TOKENS, working_window // 8))


def keep_token_budget(working_window: int, pct: int) -> int:
    """Tokens a compaction may keep at threshold ``pct``:
    ``max(1, min(0.4 W, T - cap - max(256, T // 5)))``, ``T`` the trigger."""
    trigger = trigger_tokens(working_window, pct)
    margin = max(POST_COMPACTION_MARGIN_TOKENS, trigger // POST_COMPACTION_MARGIN_DIVISOR)
    room_under_trigger = trigger - summary_cap(working_window) - margin
    return max(1, min(int(KEEP_FRACTION * working_window), room_under_trigger))


def summarize_trim_budget(
    working_window: Optional[int], allocated_window: Optional[int], pct: int
) -> int:
    """Tokens of history the summarizer reads at threshold ``pct`` (see the
    constants above).

    No known working window: LangChain's own 4000. The allocated-window term
    is dropped when the allocation is unknown.
    """
    if not _known_window(working_window):
        return SUMMARY_TRIM_DEFAULT_TOKENS
    cap = summary_cap(working_window)
    terms = [
        max(SUMMARY_TRIM_DEFAULT_TOKENS, trigger_tokens(working_window, pct) - cap),
        working_window - 2 * cap - SUMMARY_TRIM_MEMORY_MARGIN_TOKENS,
    ]
    if _known_window(allocated_window):
        terms.append(
            (allocated_window - 2 * cap - SUMMARY_TRIM_ALLOCATED_MARGIN_TOKENS)
            // SUMMARY_TRIM_HETEROGENEITY_FACTOR
        )
    return max(SUMMARY_TRIM_FLOOR_TOKENS, min(terms))


def compaction_cutoff(
    messages: list,
    working_window: Optional[int],
    counter: Any,
    *,
    pct: int,
    overhead: int = 0,
    allocated_window: Optional[int] = None,
    keep_budget: Optional[int] = None,
    futility: bool = True,
) -> int:
    """Index of the first message a compaction keeps (0: nothing to compact).

    THE cutoff rule, pure: the summarization middleware uses it, and so do
    the amber-warning projection (which has no middleware instance) and the
    manual compaction (``manual_compaction_cutoff``).
    ``counter`` counts real tokens as sent; ``overhead`` is O, what the
    request carries beyond the state (system prompt, KB block, tool schemas),
    already scaled. ``pct`` is the conversation's compaction threshold: the
    keep budget and the futility guard read the trigger through it.
    ``keep_budget`` (default: derived from the window) and ``futility``
    (default: on) are the manual compaction's two levers.

    1. With a known window, the token cutoff alone: the earliest suffix that
       fits ``max(1, keep_token_budget(W, pct) - O)`` tokens, however many
       messages that is (token pressure is the only trigger there, so a
       count bound is not needed). Without a window, the message cutoff
       alone: the last ``SUMMARY_KEEP_MESSAGES`` messages, the fallback
       paired with the ``SUMMARY_TRIGGER_MESSAGES`` trigger. An explicit
       ``keep_budget`` is the token cutoff's budget as is, with or without
       a window (never the message cutoff).
    2. Never past the LAST user message: the question the current turn
       answers is never summarized away mid-turn (a tool round after it can
       be large on its own).
    3. Never ON a user message: LangChain inserts the summary as a user
       message, and two user messages in a row make the strict chat
       templates (Gemma, Mistral) reject every later turn, so the kept tail
       always starts with an assistant message and the state alternates
       ``[summary, answer, question, ...]``. On an OLDER user message the
       cutoff moves FORWARD to the next assistant message (keeping less, so
       the budget holds); only on the current question -- or when no
       assistant message lies between the cutoff and it -- does it move BACK
       to the answer before it.
    4. Tool-pair safe: an AI message is never separated from its tool
       results. A token cut on a tool result of an EARLIER turn (before the
       last user message) moves FORWARD past the round's results, so the
       call and its results are summarized together and the budget holds --
       mirroring step 3's forward move; landing on an older user message,
       step 3 then applies. A cut on a tool result AFTER the current
       question (mid-turn) has nothing to move forward to and moves back to
       its call (LangChain's ``_find_safe_cutoff_point``), as does the
       message cutoff without a window and any move back of step 3.
    5. If only the previous summary would be summarized (cutoff <= 1 after a
       summary), nothing is: re-summarizing a summary alone adds nothing and
       would reset the prefix cache for nothing.
    6. Futility guard (``futility``) -- only with a known window, where the token trigger is
       the only trigger, and only when it fired (``count + O >=
       trigger_tokens(W, pct)``; the amber-warning projection also asks below
       it): a compaction whose gain ``count(all) - count(kept) -
       summary_cap(W)`` is below ``POST_COMPACTION_MARGIN_TOKENS`` (256, the
       keep margin's floor in a different role: the smallest gain worth a
       summary call, whatever the threshold) -- nothing at all included --
       is skipped unless the request would overflow without it: against the
       allocated window (``O + count + 512 > W_alloc``, the output budget's
       floor) or the working window (``O + count > W``). A small gain is not
       worth a summary call and a prefix-cache reset; any compaction that may
       save an overflowing turn is taken (the gain is reckoned with the
       summary's CAP, the real summary is often shorter).

    Termination: every compaction strictly lowers the number of messages
    before the last user message; steps 2-3 bound the cutoff at
    the answer before the current question, and there step 5 returns 0 on
    the next hop -- the kept tail can stay above the trigger, so termination
    rests on step 5, not on a margin under the trigger.

    With ordinary messages the kept tail stays inside the token budget. It
    exceeds it only by the answer before the current question when the cut
    falls ON that question (steps 2-3), by a last message larger than the
    budget on its own (kept whole, summarized on a later turn, never
    truncated), and by a tool round kept with its call when it lies after
    the current question (mid-turn) or right before it with no answer in
    between (step 3 moves back onto it) -- accepted: there the alternatives
    drop the question or split the round, which breaks the conversation.
    """
    from langchain.agents.middleware import SummarizationMiddleware
    from langchain_core.messages import HumanMessage, ToolMessage

    safe_point = SummarizationMiddleware._find_safe_cutoff_point
    last_human = last_human_index(messages)
    if keep_budget is not None or _known_window(working_window):
        if keep_budget is None:
            keep_budget = max(1, keep_token_budget(working_window, pct) - overhead)
        cutoff = _token_cutoff(messages, keep_budget, counter)
        if (
            last_human is not None
            and cutoff < last_human
            and isinstance(messages[cutoff], ToolMessage)
        ):
            # A tool round of an EARLIER turn: move FORWARD past its results,
            # so the call and its results are summarized together. Moving
            # back to the call would keep the whole round, over the budget.
            while isinstance(messages[cutoff], ToolMessage):
                cutoff += 1
        else:
            cutoff = safe_point(messages, cutoff)
    elif len(messages) <= SUMMARY_KEEP_MESSAGES:
        cutoff = 0
    else:
        cutoff = safe_point(messages, len(messages) - SUMMARY_KEEP_MESSAGES)
    if cutoff <= 0:
        return 0
    if last_human is not None:
        cutoff = min(cutoff, last_human)
    if (
        last_human is not None
        and cutoff < last_human
        and isinstance(messages[cutoff], HumanMessage)
    ):
        # An OLDER user message: move FORWARD to the next assistant message
        # (tool results after a call are fine, they follow it). Moving back
        # would keep the answer before it -- one that did not fit the budget.
        forward = cutoff
        while forward <= last_human and isinstance(messages[forward], (HumanMessage, ToolMessage)):
            forward += 1
        if forward <= last_human:
            cutoff = forward
    # Only on the current question (or with no assistant message between the
    # cutoff and it): every step moves strictly back, so the loop ends.
    while cutoff > 0:
        message = messages[cutoff]
        if isinstance(message, HumanMessage):
            cutoff -= 1
        elif isinstance(message, ToolMessage):
            paired = safe_point(messages, cutoff)
            # LangChain answers an orphaned tool result (no matching call)
            # by moving FORWARD, which could land back on a user message:
            # step back past it instead.
            cutoff = paired if paired < cutoff else cutoff - 1
        else:
            break
    if cutoff <= 1 and messages and is_previous_summary(messages[0]):
        return 0
    if futility and cutoff > 0 and _known_window(working_window):
        total = counter(messages)
        if total + overhead >= trigger_tokens(working_window, pct):
            gain = total - counter(messages[cutoff:]) - summary_cap(working_window)
            overflows = overhead + total > working_window or (
                _known_window(allocated_window)
                and overhead + total + OUTPUT_BUDGET_FLOOR_TOKENS > allocated_window
            )
            # The keep margin's 256-token floor, in another role: the
            # smallest gain worth a summary call. It does not scale with the
            # threshold.
            if gain < POST_COMPACTION_MARGIN_TOKENS and not overflows:
                return 0
    return cutoff


# What a manual compaction keeps (``/compact``): one token. With rules 2-3
# of ``compaction_cutoff`` the kept tail is then exactly the answer before the
# last question onward -- ``[summary, previous answer, last question, last
# answer]`` -- and rule 5 makes a single exchange, or a summary and one
# exchange, nothing to compact.
MANUAL_KEEP_BUDGET_TOKENS = 1


def manual_compaction_cutoff(
    messages: list,
    pct: int,
    *,
    pricer: Optional[ImagePricer] = None,
    vision: bool = True,
    single_image: bool = False,
) -> int:
    """The cutoff of a manual compaction of a closed thread (0: nothing to
    compact): ``compaction_cutoff`` with the one-token keep, no futility
    guard and, the window being irrelevant to that budget, none at all --
    so it is decided before any model is loaded. Messages are counted in
    real tokens as the compaction counts them: each image at what ``pricer``
    (the model's) costs it, and an image the request would not carry -- all
    but the last on a model that reads one image per request
    (``single_image``), every image when the model is not positively
    vision-capable (``vision`` False) -- as its marker. May read an image's
    header (``ImagePricer``): threadpool."""
    from src.agents.middleware import image_plan, strip_images

    plan = image_plan(messages, vision=vision, single_image=single_image)
    weights, _ratio = frozen_weights(
        strip_images(messages, vision=vision, single_image=single_image)
    )
    return compaction_cutoff(
        messages,
        None,
        lambda part: real_token_count(part, weights, pricer=pricer, image_plan=plan),
        pct=pct,
        keep_budget=MANUAL_KEEP_BUDGET_TOKENS,
        futility=False,
    )


@dataclass(frozen=True)
class NextRequestProjection:
    """The next request of a conversation, in real tokens (``project_next_request``).

    ``conversation_tokens`` is the whole request before any compaction,
    ``overhead_tokens + summary_tokens + message_tokens`` exactly (the
    counter is additive); ``projected_tokens`` is the request after the
    compaction the next request would run, or the whole one when none
    would. ``ratio`` is the measured ratio the weights were frozen with
    (``None``: nothing measured).
    """

    projected_tokens: int
    conversation_tokens: int
    overhead_tokens: int
    summary_tokens: int
    message_tokens: int
    ratio: Optional[float]


def project_next_request(
    messages: list,
    working_window: Optional[int],
    *,
    overhead: Optional[RequestOverhead] = None,
    allocated_window: Optional[int] = None,
    compaction_threshold: int,
    pricer: Optional[ImagePricer] = None,
    vision: bool = True,
    single_image: bool = False,
) -> NextRequestProjection:
    """THE projection of a conversation's NEXT request, pure, in real tokens.

    Shared by the amber warning (``AgentRunner._project_next_request``) and
    the context panel (``AgentRunner.acontext_usage``). ``messages`` is the
    thread state after the turn just answered: that turn is past (its KB/web
    results count as their light copies, excerpts and sources included,
    ``strip_stale_tool_results(all_past=True)``), an empty next question is
    appended (so the cutoff is the one the next request's compaction
    computes), and the weights are frozen ONCE
    on that whole set before anything is split. ``overhead`` is what the
    request carries beyond the state: the system prompt and the tool schemas
    only (the KB block of the turn just answered is not in the next
    request). Each image the next request carries costs what ``pricer`` (the
    loaded model's) gives it; one it does not carry -- all but the last on a
    model that reads one image per request (``single_image``), every image
    when the model is not positively vision-capable (``vision`` False) --
    counts as its ``[image]`` marker.

    The previous summary is counted apart from the messages. When a
    compaction would happen (``compaction_cutoff`` > 0, futility guard
    included, a known window), ``projected_tokens`` is ``O + count(kept) +
    summary_cap(W)``; otherwise the whole request -- no summary is added when
    nothing would be compacted. The projection does not check whether the
    trigger fires: between the keep budget (about ``0.4 W``) and the trigger
    ``T`` it projects a compaction the next request will not run yet (see
    ``_project_next_request`` for what that means to the warning).
    """
    from langchain_core.messages import HumanMessage

    from src.agents.middleware import (
        image_plan,
        note_cut_answers,
        note_stopped_questions,
        past_tool_result_ids,
        strip_images,
        strip_stale_tool_results,
    )

    # The next request's message carries the note of a cut answer it follows.
    projected = note_cut_answers(
        note_stopped_questions(strip_stale_tool_results(messages, all_past=True))
        + [HumanMessage(content="", id="erudi-next-request")]
    )
    plan = image_plan(projected, vision=vision, single_image=single_image)
    weights, ratio = frozen_weights(
        strip_images(projected, vision=vision, single_image=single_image),
        past_tool_result_ids(projected),
    )

    def counter(part):
        return real_token_count(part, weights, pricer=pricer, image_plan=plan)

    fixed = overhead_tokens(
        overhead,
        ratio,
        dense=COUNTER_DENSE_TOKENS,
        weight_floor=COUNTER_WEIGHT_FLOOR,
    )
    has_summary = is_previous_summary(projected[0])
    summary_tokens = counter(projected[:1]) if has_summary else 0
    message_tokens = counter(projected[1:] if has_summary else projected)
    conversation_tokens = fixed + summary_tokens + message_tokens
    cutoff = compaction_cutoff(
        projected,
        working_window,
        counter,
        pct=compaction_threshold,
        overhead=fixed,
        allocated_window=allocated_window,
    )
    if cutoff > 0 and _known_window(working_window):
        projected_tokens = fixed + counter(projected[cutoff:]) + summary_cap(working_window)
    else:
        projected_tokens = conversation_tokens
    return NextRequestProjection(
        projected_tokens=projected_tokens,
        conversation_tokens=conversation_tokens,
        overhead_tokens=fixed,
        summary_tokens=summary_tokens,
        message_tokens=message_tokens,
        ratio=ratio,
    )


def manual_summary_timeout_s(allocated_window: Optional[int], max_tokens: int) -> float:
    """How long a manual compaction's summary may take, server-side: the
    summary client's first-chunk ceiling for this child's window, plus its
    whole length decoded at the prefill rate the watchdog already assumes
    for the slowest machine (``CONSERVATIVE_PREFILL_TOKENS_PER_SEC``). Past
    it, the compaction fails and nothing changes."""
    return (
        first_chunk_ceiling_s(allocated_window) + max_tokens / CONSERVATIVE_PREFILL_TOKENS_PER_SEC
    )


def _token_cutoff(messages: list, budget: int, counter: Any) -> int:
    """LangChain's ``_find_token_based_cutoff``, for a given budget, RAW: the
    earliest index whose suffix fits, the last message kept whole when it
    alone exceeds the budget. Not tool-pair safe: ``compaction_cutoff``
    decides which way a cut on a tool result moves (step 4)."""
    if not messages or counter(messages) <= budget:
        return 0
    low, high = 0, len(messages)
    while low < high:
        mid = (low + high) // 2
        if counter(messages[mid:]) <= budget:
            high = mid
        else:
            low = mid + 1
    if low >= len(messages):
        return 0 if len(messages) == 1 else len(messages) - 1
    return low


def is_previous_summary(message: Any) -> bool:
    """Whether ``message`` is the summary a compaction left in the history
    (LangChain's ``lc_source`` marker), not a message the user sent."""
    kwargs = getattr(message, "additional_kwargs", None) or {}
    return kwargs.get("lc_source") == SUMMARY_SOURCE_MARKER


def _without_listing(summary: Any) -> Any:
    """A previous summary without the attached files named after it: they are
    named again after the next one, never summarized."""
    if summary is None or ATTACHMENTS_LISTING_OPENING not in summary.content:
        return summary
    text = summary.content.rpartition(ATTACHMENTS_LISTING_OPENING)[0]
    return summary.model_copy(update={"content": text})


def _answer_part(text: str) -> str:
    """``text`` without its inline ``<think>`` blocks: a model that thinks in
    its content even at effort "none" must not store its reasoning as the
    conversation's summary (nor show it in the compaction marker)."""
    splitter = ThinkSplitter()
    events = splitter.feed(text or "") + splitter.flush()
    return "".join(e["text"] for e in events if e["t"] == "answer").strip()


def content_tokens(text: str) -> int:
    """The counter's tokens of ``text`` alone (its weight times chars/4, no
    per-message overhead): what a summary and what it read are compared in."""
    from langchain_core.messages import HumanMessage

    if not text:
        return 0
    return math.ceil(counter_weight(HumanMessage(text)) * len(text) / _APPROX_CHARS_PER_TOKEN)


def _message_body(message: Any) -> str:
    """A message's text, a previous summary's without LangChain's prefix,
    without the notes of a stop the summarizer's pool carries
    (``_without_stop_notes``): a summary that copies a stopped question as
    the user typed it, or the words an answer stopped mid-way had reached,
    is still a copy."""
    text = getattr(message, "text", None)
    if not isinstance(text, str):
        text = str(getattr(message, "content", "") or "")
    if is_previous_summary(message) and text.startswith(SUMMARY_MESSAGE_PREFIX):
        text = text[len(SUMMARY_MESSAGE_PREFIX) :]
    return _without_stop_notes(text)


def _normalized(text: str) -> str:
    """``text`` compared as a copy: case folded, whitespace collapsed, the
    punctuation and spaces at both ends dropped."""
    return " ".join(text.casefold().split()).strip(" .,;:!?¡¿。，！？…\"'«»")


def _reads_as_copy(wanted: str, other: str) -> bool:
    """Whether two normalized texts read as the same one: equal, or within
    ``SUMMARY_COPY_SIMILARITY`` by difflib (``quick_ratio`` first: it upper
    bounds ``ratio`` and is cheap)."""
    import difflib

    return wanted == other or (
        difflib.SequenceMatcher(None, wanted, other).quick_ratio() >= SUMMARY_COPY_SIMILARITY
        and difflib.SequenceMatcher(None, wanted, other).ratio() >= SUMMARY_COPY_SIMILARITY
    )


def _novel_chars(wanted: str, previous: str) -> int:
    """Characters of ``wanted`` outside its difflib matching blocks against
    ``previous`` (both already normalized): what the new summary says that
    the previous one did not."""
    import difflib

    matched = sum(
        block.size
        for block in difflib.SequenceMatcher(None, previous, wanted).get_matching_blocks()
    )
    return max(0, len(wanted) - matched)


def summary_rejection(summary: str, read: list) -> Optional[str]:
    """Why ``summary`` cannot stand for the messages the summarizer ``read``
    (the previous summary and the bounded pool), or ``None``.

    * ``"too_short"``: fewer tokens than ``max(SUMMARY_MIN_TOKENS,
      min(SUMMARY_MIN_RATIO * read, SUMMARY_SHORT_CEILING_TOKENS))``, both
      counted with the compaction counter (``content_tokens``), so a Chinese
      summary is not held to a Latin length;
    * ``"stale"``: a previous summary was read, the new summary ADDS almost
      nothing to it (``_novel_chars`` below the stale novel floor), and the
      rest of what was read weighs at least ``SUMMARY_MIN_TOKENS`` AND
      ``SUMMARY_STALE_MIN_NEW_RATIO`` of the previous summary: the model
      copied its old summary over real new content. With little new content
      the copy is accepted -- it IS the right summary -- and an incremental
      summary (S1 plus a sentence about the new turns) always is;
    * ``"copy"``: with more than one message read, and the summary under
      ``SUMMARY_COPY_MAX_RATIO`` of what it read, the summary is a question
      or an answer it read, normalized (``_normalized``), or within
      ``SUMMARY_COPY_SIMILARITY`` of it -- ANY of them, not only the last
      ones: #748's summary copied an earlier pasted document. A single
      message has nothing a copy of it drops; a long recap that is also the
      last answer is kept.
    """
    bodies = [_message_body(m) for m in read]
    read_tokens = sum(content_tokens(body) for body in bodies)
    floor = max(
        SUMMARY_MIN_TOKENS,
        min(SUMMARY_MIN_RATIO * read_tokens, SUMMARY_SHORT_CEILING_TOKENS),
    )
    if content_tokens(summary.strip()) < floor:
        return "too_short"
    # Read like the messages: a summary that copies a message with its note
    # is still that message, and as short.
    summary_words = _without_stop_notes(summary.strip())
    wanted = _normalized(summary_words)
    previous = next(
        (body for m, body in zip(read, bodies) if is_previous_summary(m)),
        None,
    )
    if previous is not None:
        new_tokens = sum(
            content_tokens(body) for m, body in zip(read, bodies) if not is_previous_summary(m)
        )
        previous_normalized = _normalized(previous)
        novel_floor = max(
            SUMMARY_STALE_NOVEL_FLOOR_CHARS,
            SUMMARY_STALE_NOVEL_SHARE * len(previous_normalized),
        )
        if (
            new_tokens >= SUMMARY_MIN_TOKENS
            and new_tokens >= SUMMARY_STALE_MIN_NEW_RATIO * content_tokens(previous)
            and _novel_chars(wanted, previous_normalized) < novel_floor
        ):
            return "stale"
    if len(read) > 1 and content_tokens(summary_words) < SUMMARY_COPY_MAX_RATIO * read_tokens:
        for message, body in zip(read, bodies):
            kind = getattr(message, "type", None)
            if (
                kind in ("human", "ai")
                and not is_previous_summary(message)
                and body.strip()
                and _reads_as_copy(wanted, _normalized(body))
            ):
                return "copy"
    return None


def _refusal_figures(
    request_tokens: int, allocated_window: Optional[int]
) -> Optional[tuple[int, int]]:
    """``(needed, allocated)`` when a request of ``request_tokens`` (``O`` +
    the messages, counted as the output budget counts) leaves the allocated window less
    than the output budget's floor -- ``needed`` is the request plus that
    floor --, else ``None``. The allocated window is the limit the engine
    refuses on (the memory bound itself when memory bounds the child); the
    working window is not one: the memory ceiling it folds in is an estimate,
    clamped to 1 token when the model alone fills the budget (compact as early
    as possible, never refuse everything). Nothing without a known
    allocation."""
    if not _known_window(allocated_window):
        return None
    needed = request_tokens + OUTPUT_BUDGET_FLOOR_TOKENS
    return (needed, allocated_window) if needed > allocated_window else None


class TurnRefused(Exception):
    """A turn the compaction middleware refuses before any model call: its
    curated ``kind`` and numbers, and the thread-state values the refusal
    must still write (the compaction pause), which a raised hook cannot."""

    def __init__(self, kind: str, *, state_update: Optional[dict] = None, **params: int):
        super().__init__(kind)
        self.kind = kind
        self.params = params
        self.state_update = state_update or {}


# The turn event a compaction becomes (#614). The middleware writes it on
# LangGraph's custom stream: ``start`` right before the summary call (the
# pending answer says the conversation is being summarized), ``done`` once the
# history is rewritten -- the conversation service keeps that one in the
# turn's trace, so the thread marks where the summary took over.
COMPACTION_EVENT = "compaction"
# On an AUTOMATIC compaction's ``done`` event: the id of the first user
# message the compaction KEPT (its ``HumanMessage`` id = the user row's
# ``client_turn_id``) -- the summarized-zone boundary. Everything before that
# message was absorbed by the summary; that message and everything after it
# are still in the thread, so the server's zone rule
# (``src.domains.conversations.truncation.in_summarized_zone``) keeps the
# gestures (edit, regenerate, take back) allowed on them, and the
# conversation reads expose the resulting zone per message
# (``MessageResponse.summarized``), what an interface masks them by. A
# marker without it reads conservatively -- everything above the marker row
# (or above the deletion point a moved marker remembers,
# ``COMPACTION_REMOVED_FROM``) is refused: one stored by 1.4.x, one moved by
# a truncation that deleted the named row, and a manual compaction's
# (``/compact`` keeps the last exchange, but its separator sits under the
# last answer and freezes everything above it; only the automatic compaction
# leaves its own message editable).
COMPACTION_KEPT_FROM = "kept_from"
# On a marker a truncation MOVED (``_move_compaction_markers``): the row id
# the deletion started at. The compaction never writes it. A truncation can
# delete the row ``kept_from`` names while an older absorbed question -- one
# that never got an answer row -- survives AFTER the marker's new position,
# so the marker row alone cannot bound the zone: the deletion point can
# (every surviving older row has a smaller id, every row written later a
# greater one), and the zone rule reads it when ``kept_from`` resolves to
# nothing.
COMPACTION_REMOVED_FROM = "removed_from"
# Trace event of a turn that failed unexpectedly (#615): the cleaned cause and the
# request id of the failing request, persisted with the failed message.
ERROR_DETAIL_EVENT = "error_detail"
# Stream event of a tool-carrying turn (#297): ``{"t": "answer_retracted",
# "text"}``. ``text`` is exactly the answer text the current model hop has
# streamed, always the end of the answer so far, and it was narration: the
# hop called a tool. A consumer removes ``text`` from the end of its answer
# and appends it to the reasoning, at this point of the trace. Stream only:
# the conversation service stores the text as a ``thinking`` event and the
# answer without it, so a reload never meets this event.
ANSWER_RETRACTED_EVENT = "answer_retracted"


def without_retracted(answer: str, retracted: str) -> str:
    """``answer`` less the ``retracted`` text an ``answer_retracted`` event
    carries, which is its end. A consumer that accumulates every answer event
    (the notices it put in front included) always ends with it; one that does
    not is left unchanged, and the mismatch is logged rather than guessed."""
    if answer.endswith(retracted):
        return answer[: len(answer) - len(retracted)]
    logger.warning(
        f"Retracted narration is not the end of the answer: "
        f"answer_chars={len(answer)}, retracted_chars={len(retracted)}"
    )
    return answer


_COMPACTION_PHASES = frozenset({"start", "done"})
# Why a compaction happened, as ``done`` says it: the computer's memory bounds
# the working window, or the conversation outgrew the model's own window.
COMPACTION_REASON_MEMORY = "memory"
COMPACTION_REASON_LENGTH = "length"


def first_kept_turn_id(preserved: list) -> Optional[str]:
    """The id of the first user message a compaction kept (``preserved``: the
    tail the rewrite leaves after the summary), what the ``done`` event
    carries as ``COMPACTION_KEPT_FROM``; ``None`` when no user message was
    kept or the first one has no id (the event then omits the key and the
    zone rule reads the marker conservatively). Usually an EARLIER question
    than the current turn's -- the keep budget often spans several exchanges
    -- and at most that one: the cutoff never passes the current question
    (``compaction_cutoff``, rules 2-3). Recorded from what was REALLY kept,
    never assumed."""
    for message in preserved:
        if bounds_a_turn(message) and not is_previous_summary(message):
            return getattr(message, "id", None)
    return None


def summarized_message_count(messages: list) -> int:
    """How many of the summarized messages a user would recognise as rows of
    the thread: their questions and the model's answers -- an answer with an
    empty text counts; the previous summary, tool calls and tool results do
    not. One per persisted message in an ordinary history; a turn that failed
    before its answer leaves a question the state holds without a reply."""
    count = 0
    for message in messages:
        kind = getattr(message, "type", None)
        if bounds_a_turn(message) and not is_previous_summary(message):
            count += 1
        elif kind == "ai" and not getattr(message, "tool_calls", None):
            count += 1
    return count


def compaction_reason(
    engine: Any, working_window: Optional[int], allocated_window: Optional[int]
) -> str:
    """``memory`` when the machine's memory bounds the window the compaction
    ran against, ``length`` otherwise.

    Memory bounds it when the engine says so (``memory_bound_tokens``: the CPU
    and CUDA engines size their window from the memory budget at spawn, MLX
    lowers its child's to the memory ceiling -- the criterion the amber
    warning and the overflow copy use), or when the memory ceiling folded the
    working window below the allocated one -- or stood alone, the allocated
    window unknown (the compact-as-early-as-possible clamp). The
    message-count fallback, with no window at all, is ``length``.
    """
    return _compaction_reason_of(_memory_bound_of(engine), working_window, allocated_window)


def _compaction_reason_of(
    memory_bound: Optional[int], working_window: Optional[int], allocated_window: Optional[int]
) -> str:
    """``compaction_reason`` from the facts themselves (``memory_bound``: the
    child's ``memory_bound_tokens``, or ``None``)."""
    if memory_bound is not None:
        return COMPACTION_REASON_MEMORY
    if _known_window(working_window) and (
        not _known_window(allocated_window) or working_window < allocated_window
    ):
        return COMPACTION_REASON_MEMORY
    return COMPACTION_REASON_LENGTH


def _custom_event(payload: Any) -> Optional[dict]:
    """The event a payload of the turn's custom stream carries: a compaction
    announcement (``_compaction_event``) or the messages that slipped in
    (``user_injected``); ``None`` for anything else."""
    if isinstance(payload, dict) and payload.get("t") == USER_INJECTED_EVENT:
        return dict(payload)
    return _compaction_event(payload)


def _compaction_event(payload: Any) -> Optional[dict]:
    """The turn event a custom-stream payload carries, or ``None``: only a
    compaction announcement is one; anything else on that stream is ignored."""
    if (
        isinstance(payload, dict)
        and payload.get("t") == COMPACTION_EVENT
        and payload.get("phase") in _COMPACTION_PHASES
    ):
        return dict(payload)
    return None


def _cut_to_cap(message: Any, cap: int, weight_of: Any) -> Any:
    """A copy of ``message`` cut to about ``cap`` real tokens:
    ``(cap / w - 16) * 4`` characters, ``w`` the message's own weight
    (``weight_of``; the role and per-message overhead are weighed too), kept
    as the head and the tail (``_BOUND_HEAD_SHARE``) around the ASCII
    omission marker. The copy of a tool-calling message replaces each call's
    args by the marker: the args can be the whole cost of a message with no
    text, which no text cut could shrink. The message itself when the cap
    covers its whole text and it carries no calls. A message whose content
    is a list of parts keeps every image part and ``[image]`` mention after
    its cut text: an image is never cut away without a trace."""
    from src.agents.middleware import IMAGE_MARKER

    content = getattr(message, "content", None)
    kept_parts: list = []
    if isinstance(content, list):
        kept_parts = [
            p
            for p in content
            if isinstance(p, dict)
            and (
                p.get("type") == "image_url"
                or (p.get("type") == "text" and p.get("text") == IMAGE_MARKER)
            )
        ]
        text = " ".join(
            p["text"]
            for p in content
            if isinstance(p, dict)
            and p.get("type") == "text"
            and p.get("text")
            and p.get("text") != IMAGE_MARKER
        )
    else:
        text = message.text if isinstance(getattr(message, "text", None), str) else ""
    update: dict = {}
    calls = getattr(message, "tool_calls", None)
    if calls:
        update["tool_calls"] = [
            {
                **call,
                "args": {
                    "omitted": _OMITTED_MARKER.format(
                        len(json.dumps(call.get("args") or {}, ensure_ascii=False, default=str))
                    )
                },
            }
            for call in calls
        ]
    marker_room = len(_OMITTED_MARKER.format(len(text)))
    unscaled = cap / max(weight_of(message), 1e-6)
    keep = max(
        0,
        int((unscaled - _TRUNCATION_OVERHEAD_TOKENS) * _APPROX_CHARS_PER_TOKEN) - marker_room,
    )
    if keep >= len(text):
        return message.model_copy(update=update) if update else message
    head = int(keep * _BOUND_HEAD_SHARE)
    tail = keep - head
    marker = _OMITTED_MARKER.format(len(text) - keep)
    cut = text[:head] + "\n" + marker + ("\n" + text[len(text) - tail :] if tail else "")
    update["content"] = [{"type": "text", "text": cut}, *kept_parts] if kept_parts else cut
    return message.model_copy(update=update)


def _bound_for_summary(pool: list, budget: int, counter: Any, weight_of: Any) -> list:
    """``pool`` bounded to ``budget`` real tokens by fair share
    (water-filling), order preserved. A pool that fits is returned WHOLE.
    Otherwise, bisection finds the largest per-message cap whose bounded pool
    -- each message over the cap cut to it (``_cut_to_cap``), the others
    whole, so a short fact sent before an oversized document still reaches
    the summarizer (#748) -- fits the budget, verified with ``counter``
    itself. When even the floor cap (``_BOUND_FLOOR_TOKENS``) does not fit,
    the pool holds too many messages and the oldest bounded messages are
    dropped (one WARNING says how many); a single message that still cannot
    fit is cut to the largest cap that does (down to its marker alone)."""
    pool = list(pool)
    if not pool or counter(pool) <= budget:
        return pool
    costs = [counter([m]) for m in pool]

    def bounded_at(part: list, part_costs: list, cap: int) -> list:
        return [
            m if cost <= cap else _cut_to_cap(m, cap, weight_of)
            for m, cost in zip(part, part_costs)
        ]

    def largest_fitting_cap(part: list, part_costs: list, low: int, high: int) -> Optional[int]:
        """The largest cap in [low, high] whose bounded ``part`` fits the
        budget, or ``None`` when even ``low`` does not."""
        if counter(bounded_at(part, part_costs, low)) > budget:
            return None
        while low < high:
            middle = (low + high + 1) // 2
            if counter(bounded_at(part, part_costs, middle)) <= budget:
                low = middle
            else:
                high = middle - 1
        return low

    cap = largest_fitting_cap(pool, costs, _BOUND_FLOOR_TOKENS, max(costs))
    if cap is not None:
        return bounded_at(pool, costs, cap)
    # Too many messages for the budget even at the floor cap: drop the
    # oldest. The counter is additive (pinned by the compaction tests), so
    # one count per message decides the longest suffix that fits.
    bounded = bounded_at(pool, costs, _BOUND_FLOOR_TOKENS)
    total, start = 0, len(bounded)
    for i in range(len(bounded) - 1, -1, -1):
        cost = counter([bounded[i]])
        if total + cost > budget:
            break
        total, start = total + cost, i
    if start < len(bounded):
        kept = bounded[start:]
        dropped = start
    else:
        # Even the last bounded message alone exceeds the budget: cut it to
        # the largest cap that fits (down to its marker alone).
        last_cap = largest_fitting_cap(pool[-1:], costs[-1:], 0, _BOUND_FLOOR_TOKENS)
        kept = bounded_at(pool[-1:], costs[-1:], last_cap) if last_cap is not None else []
        dropped = len(pool) - len(kept)
    if dropped:
        logger.warning(
            f"Compaction summarizer input dropped its {dropped} oldest message(s): "
            f"{len(pool)} messages exceed the {budget}-token budget even at the "
            f"{_BOUND_FLOOR_TOKENS}-token floor cap"
        )
    return kept


# HTTP statuses of the summary call that are worth retrying on the NEXT turn.
_TRANSIENT_HTTP_STATUSES = frozenset({408, 409, 429})


def _is_prefill_timeout(exc: BaseException) -> bool:
    """The summary call timed out READING its input: the parent watchdog's
    first-chunk budget, or mlx_vlm.server's raw token-queue timeout."""
    if isinstance(exc, GenerationTimeoutException):
        return exc.phase == PHASE_FIRST_CHUNK
    return is_child_prefill_timeout(exc)


def _is_transient_summary_error(exc: BaseException) -> bool:
    """A failure of the summary call that the next turn can expect not to
    meet again: connection refused/reset, a client timeout, a timeout while
    DECODING, 408/409/429/5xx, a dead child. The turn then fails with the
    history intact, and the next turn retries the compaction.

    Everything else would fail every later turn identically while the main
    model is fine, so it degrades instead (``_acreate_summary``): a context
    overflow, any other 4xx, a timeout while reading the input (deterministic
    for that input size -- a smaller input is the cure), a bug.
    """
    import httpx
    import openai

    if _is_prefill_timeout(exc):
        return False
    if isinstance(exc, (EngineException, GenerationTimeoutException)):
        return True
    if isinstance(exc, CloudCallException):
        return exc.kind in CLOUD_TRANSIENT
    if parse_context_overflow(exc) is not None:
        return False
    if isinstance(exc, openai.APIConnectionError):  # includes APITimeoutError
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in _TRANSIENT_HTTP_STATUSES or exc.status_code >= 500
    # A connection that breaks mid-stream (the child died while answering)
    # surfaces from the SSE iterator as a raw httpx transport error.
    return isinstance(exc, httpx.TransportError)


def _is_rejection(exc: BaseException) -> bool:
    """A deterministic failure the app expects (an overflow, another 4xx, a
    prefill timeout), as opposed to an unexpected one."""
    import openai

    return (
        parse_context_overflow(exc) is not None
        or isinstance(exc, (openai.APIStatusError, CloudCallException))
        or _is_prefill_timeout(exc)
    )


def _pause_anchor(messages: list) -> Optional[str]:
    """The id of the user message a failed compaction pauses from: the last
    one (the question of the turn whose compaction failed)."""
    last = last_human_index(messages)
    return getattr(messages[last], "id", None) if last is not None else None


def _compaction_paused(messages: list, paused_at: Optional[str]) -> bool:
    """Whether automatic compaction is paused: ``paused_at`` (the
    ``COMPACTION_PAUSE_KEY`` value) is still in the history and at most
    ``COMPACTION_PAUSE_MESSAGES`` user messages came after it. A history that
    no longer holds it (``/compact`` rewrote it) is not paused."""
    if paused_at is None:
        return False
    for index, message in enumerate(messages):
        if getattr(message, "id", None) == paused_at:
            later = sum(
                1 for m in messages[index + 1 :] if bounds_a_turn(m) and not is_previous_summary(m)
            )
            return later <= COMPACTION_PAUSE_MESSAGES
    return False


# The records of an announcement the turn's stream could not take (ASCII).
_COMPACTION_ANNOUNCE_FAILED = (
    "Announcing a compaction to the conversation failed; the turn goes on without it"
)
_SLIPPED_ANNOUNCE_FAILED = (
    "Announcing the messages that slipped into the answer failed; "
    "they are in the conversation, and its next read shows them"
)


def _slipped_human(candidate: SlippedCandidate, rule: Optional[ImageTokenRule]) -> Any:
    """The ``HumanMessage`` a message slipped into a turn becomes: its own
    message, named by its ``queue_id``, carrying the costs its images store
    as a question's do (``cost_entries``). Blocking (each image's header is
    read): threadpool."""
    from langchain_core.messages import HumanMessage

    entries = cost_entries(candidate.content, rule) if rule is not None else []
    if entries:
        return HumanMessage(
            candidate.content,
            id=candidate.queue_id,
            additional_kwargs={IMAGE_COSTS_KWARG: entries},
        )
    return HumanMessage(candidate.content, id=candidate.queue_id)


def _with_slipped(update: Optional[dict], slipped: list) -> Optional[dict]:
    """``update`` (a hook's return that writes no message) with the messages
    that slipped in at this call appended to the thread."""
    if not slipped:
        return update or None
    return {**(update or {}), "messages": list(slipped)}


@lru_cache(maxsize=1)
def _thread_editor_model_class():
    """The chat model of a graph built only to write a thread's state as the
    ``model`` node (``AgentRunner.aremove_turn``): never called, so a turn's
    thread can be edited without resolving or loading any model. Built
    lazily (LangChain is not imported at boot, #160) and cached."""
    from langchain_core.language_models.chat_models import BaseChatModel

    class _Thread_Editor_Model(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "erudi-thread-editor"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("The thread editor never calls a model")

    return _Thread_Editor_Model


@lru_cache(maxsize=1)
def _summarization_middleware_class():
    """The per-turn compaction middleware class, built lazily (LangChain is
    not imported at boot, #160) and cached."""
    from langchain.agents.middleware import SummarizationMiddleware

    from src.agents.middleware import CompactionState

    class _Logged_Summarization_Middleware(SummarizationMiddleware):
        """The stock middleware, with what Erudi changes about compaction:

        * every count is in REAL tokens, as sent (``real_token_count``): a
          weight per message, frozen once per call from the full state
          (``_freeze``: measured ratio before the anchor, exact output tokens,
          script weights), with past KB/web results counted as their light
          copies through the frozen set of their message ids;
        * the request overhead O (system prompt, tool schemas, KB block --
          not in the state) enters the trigger (``_should_summarize``) and the
          keep and futility guard (``compaction_cutoff``), never the counter
          itself (an O larger than the summarizer's read budget would empty
          its input);
        * the cutoff is ``compaction_cutoff`` (a token bound with a known
          window, the message fallback without one);
        * a performed compaction resets the engine's prefix cache, shielded
          (``run_reset_shielded``): the old prefix is garbage once the
          history is rewritten;
        * the summarizer input always carries the previous summary, reads
          past search results as their light copies, and a summary that
          fails or is rejected (``summary_rejection``) never touches the history
          (``_acreate_summary``);
        * a new message that cannot fit the window on its own refuses the
          turn before any summary call (``_refuse_a_message_too_long``), and
          a failed automatic compaction pauses the next ones
          (``COMPACTION_PAUSE_KEY``), letting the turn go ahead when the
          request fits and refusing it otherwise (``TurnRefused``);
        * the trigger, the keep and the futility guard are sized at the
          conversation's ``compaction_threshold`` (#607);
        * the ONE aggregate log line the QA spec promises ("backend.log
          records the summarization"), with the threshold it ran at. ASCII,
          INFO: the app did its job;
        * the compaction is announced on the turn's stream (``_announce``,
          #614): ``start`` before the summary call, ``done`` after the
          rewrite;
        * ``manual=True`` (``/compact``, ``AgentRunner.acompact``): the
          caller picks the cutoff and writes the rewrite itself
          (``asummarize_head``), and a summary that cannot be written raises
          ``CompactionFailedException`` -- the user asked for a summary,
          nothing changes without one;
        * at a tool boundary (the state ends with a tool result), the
          messages sent while this answer is written slip in first
          (``mid_turn``, ``_slip_in``, #798): each one its own user message,
          and the hook goes on with them as if they had been sent -- a
          window they overflow is compacted on this very call, with no
          notice. Every exit writes each of them once: the returned update
          carries them, and a raised exit leaves them to the turn's closure
          (``slipped``, the turn's registry).
        """

        # The compaction pause rides the thread state (``CompactionState``).
        state_schema = CompactionState

        # The turn's runtime, stored by ``abefore_model`` (one instance per
        # turn): its ``stream_writer`` is the channel the announcements take.
        # ``None`` -- a direct call, a test -- is no channel, silently.
        _runtime: Any = None
        # What the compaction in flight produced, for its ``done`` event.
        _last_compaction: Optional[dict] = None
        # The announcements whose failing channel was already said this turn
        # (one WARNING each per turn, by its record).
        _announce_warned: frozenset = frozenset()

        def __init__(
            self,
            *,
            working_window: Optional[int],
            compaction_threshold: int,
            engine: Any,
            allocated_window: Optional[int] = None,
            overhead: Optional[RequestOverhead] = None,
            manual: bool = False,
            pricer: Optional[ImagePricer] = None,
            vision: bool = True,
            single_image: bool = False,
            mid_turn: Optional[MidTurnSource] = None,
            slipped: Optional[TurnSlipped] = None,
            attachments: str = "",
            **kwargs: Any,
        ):
            # The frozen per-call context, initialised before ``super()``
            # binds the counter; ``_freeze`` replaces it at every call.
            self.overhead = overhead
            # Where the messages sent while the answer is written come from,
            # and the turn's registry of the ones that slipped in.
            self.mid_turn = mid_turn
            self.slipped = slipped
            # What the message of a summary says of the files attached to the
            # conversation (``prompts.attachments_listing``).
            self.attachments = attachments
            self.pricer = pricer
            self.vision = vision
            self.single_image = single_image
            self._weights: dict = {}
            self._budget_weights: dict = {}
            self._budget_overhead = 0
            self._past_ids: frozenset = frozenset()
            # The questions stopped before any answer, read on the whole
            # history (``_freeze``): the summarizer's pool notes them too.
            self._stopped_ids: frozenset = frozenset()
            self._image_plan: dict = {}
            self._overhead = 0
            super().__init__(token_counter=self._real_count, **kwargs)
            self.working_window = working_window
            self.compaction_threshold = compaction_threshold
            self.allocated_window = allocated_window
            self.engine = engine
            self.manual = manual
            self._attempt_failures: list = []

        def _real_count(self, messages) -> int:
            return real_token_count(
                messages,
                self._weights,
                self._past_ids,
                pricer=self.pricer,
                image_plan=self._image_plan,
            )

        def _pool_count(self, messages) -> int:
            """The count of the summarizer's pool, as the summary request
            carries it (``_summary_pool``): its past search results are light
            copies already, counted as they are, never cut again (a
            document's own closing lines would go with a second cut); each
            image it keeps at its cost, each ``[image]`` mention as text."""
            return real_token_count(messages, self._weights, pricer=self.pricer)

        def _weight_of(self, message) -> float:
            weight = self._weights.get(getattr(message, "id", None))
            return weight if weight is not None else counter_weight(message)

        def _freeze(self, messages) -> None:
            """The per-call context, from the FULL raw state as sent (past
            search results as their light copies, the images the request
            leaves out as their markers): one weight per message id, the ids
            of those past results and of those messages, and O -- with
            the counter's settings (the trigger, the keep, the summarizer's
            trim) and with the output budget's, the loaded tokenizer's digit
            weight included (the refusals, ``_budget_count``)."""
            from src.agents.middleware import (
                cut_answer_followers,
                image_plan,
                note_cut_answers,
                note_stopped_questions,
                past_tool_result_ids,
                stopped_question_ids,
                strip_images,
                strip_stale_tool_results,
            )

            self._ensure_message_ids(messages)
            self._past_ids = past_tool_result_ids(messages)
            self._stopped_ids = stopped_question_ids(messages)
            images = {"vision": self.vision, "single_image": self.single_image}
            self._image_plan = image_plan(messages, **images)
            sent = note_cut_answers(
                note_stopped_questions(
                    strip_images(strip_stale_tool_results(messages), **images), self._stopped_ids
                ),
                cut_answer_followers(messages),
            )
            self._weights, ratio = frozen_weights(sent, self._past_ids)
            # The notes a request carries once messages slipped into the turn
            # are no part of the state: counted with the overhead.
            overhead, notes = self.overhead, pending_notes(messages)
            if notes:
                base = overhead or RequestOverhead()
                added = "\n\n".join([base.added_text, *(note for _index, note in notes)])
                overhead = replace(base, added_text=added)
            self._overhead = overhead_tokens(
                overhead,
                ratio,
                dense=COUNTER_DENSE_TOKENS,
                weight_floor=COUNTER_WEIGHT_FLOOR,
            )
            # A digit costs what the loaded tokenizer spends on it, as in the
            # output budget the chat client sizes (``budget_digit_tokens``).
            digits = budget_digit_tokens(self.engine)
            budget_weights, _ratio = message_weights(
                sent, dense=BUDGET_DENSE_TOKENS, digit_tokens=digits, past_ids=self._past_ids
            )
            self._budget_weights = {
                m.id: w for m, w in zip(sent, budget_weights) if getattr(m, "id", None) is not None
            }
            self._budget_overhead = overhead_tokens(
                overhead,
                ratio,
                dense=BUDGET_DENSE_TOKENS,
                digit_tokens=digits,
            )

        def _budget_count(self, messages) -> int:
            """``O`` + ``messages`` as the output budget counts them (no 1.2
            floor, CJK 0.65 token per character, a digit at the loaded
            tokenizer's ``budget_digit_tokens``): what a refusal judges on.
            The counter counts high to compact a little early; a refusal
            counted that way would turn away requests the engine serves."""
            return self._budget_overhead + real_token_count(
                messages,
                self._budget_weights,
                self._past_ids,
                pricer=self.pricer,
                image_plan=self._image_plan,
            )

        def _determine_cutoff_index(self, messages):
            return compaction_cutoff(
                messages,
                self.working_window,
                self._real_count,
                pct=self.compaction_threshold,
                overhead=self._overhead,
                allocated_window=self.allocated_window,
            )

        def _should_summarize(self, messages, total_tokens):
            # The token clause judges the whole request: the state plus O.
            return super()._should_summarize(messages, total_tokens + self._overhead)

        def _should_summarize_based_on_reported_tokens(self, messages, threshold):
            # Never: the usage a preserved AI message reports is the stale
            # total of the call that produced it, counting messages that are
            # no longer there. The trigger counts what IS there.
            return False

        def before_model(self, state, runtime):
            # The runner is async-only: no half-implemented sync path.
            raise NotImplementedError("compaction runs through abefore_model only")

        async def abefore_model(self, state, runtime):
            """LangChain's compaction, in this order: a new message too long
            on its own refuses the turn; a paused compaction is skipped (the
            turn goes ahead if the request fits, else is refused); the
            trigger and the cutoff decide; a summary that fails or is
            rejected keeps the history and starts a pause (the turn goes
            ahead if the request fits, else is refused); otherwise the
            history is rewritten, the prefix cache reset and ``done``
            announced. Returns the state update, or ``None``."""
            from langchain_core.messages import RemoveMessage
            from langgraph.graph.message import REMOVE_ALL_MESSAGES

            self._runtime = runtime
            self._last_compaction = None
            messages = state["messages"]
            # The messages sent while this answer is written, taken in at a
            # tool boundary: the rest of the hook runs on the completed state.
            slipped = await self._slip_in(messages)
            messages = [*messages, *slipped]
            self._freeze(messages)
            self._refuse_a_message_too_long(messages)
            paused_at = state.get(COMPACTION_PAUSE_KEY)
            paused = _compaction_paused(messages, paused_at)
            # A pause that ran its course is cleared with whatever this call writes.
            update = {COMPACTION_PAUSE_KEY: None} if paused_at is not None and not paused else {}
            total = self._real_count(messages)
            if paused and self._refusal(messages) is None:
                return _with_slipped(None, slipped)
            # Paused but past the window: one compaction is tried anyway.
            if not paused and not self._should_summarize(messages, total):
                return _with_slipped(update, slipped)
            cutoff = self._determine_cutoff_index(messages)
            if cutoff <= 0:
                if paused:
                    self._refuse_unless_it_fits(messages)
                return _with_slipped(update, slipped)
            messages_to_summarize, preserved = self._partition_messages(messages, cutoff)
            summary = await self._acreate_summary(messages_to_summarize)
            if summary is None:
                if paused:
                    # The pause keeps its anchor: the extra attempt does not extend it.
                    self._refuse_unless_it_fits(messages)
                    return _with_slipped(None, slipped)
                pause = {COMPACTION_PAUSE_KEY: _pause_anchor(messages)}
                logger.info(
                    f"Automatic compaction paused for the next {COMPACTION_PAUSE_MESSAGES} "
                    f"user messages: no usable summary, history kept "
                    f"({len(messages_to_summarize)} message(s) not summarized)"
                )
                self._refuse_unless_it_fits(messages, state_update=pause)
                return _with_slipped(pause, slipped)
            self._record_kept_from(preserved)
            await reset_prefix_after_rewrite(self.engine)
            self._announce_done()
            # The cutoff never passes the turn's question, so the messages
            # that slipped in after it are among ``preserved``: written once.
            result = {
                "messages": [
                    RemoveMessage(id=REMOVE_ALL_MESSAGES),
                    *self._build_new_messages(summary),
                    *preserved,
                ],
            }
            if paused_at is not None:
                # Any compaction that rewrote the history ends a pause.
                result[COMPACTION_PAUSE_KEY] = None
            return result

        async def _slip_in(self, messages) -> list:
            """The messages sent while this answer is written, as the
            ``HumanMessage``s that slip in at this call, in the order sent;
            ``[]`` unless the state ends with a tool result and a source
            gives some.

            The source reads the head of the queue (``MidTurnSource.read``);
            the leading ones that fit the window on their own are taken
            (``take``): one larger than the whole window (``_alone_figures``)
            stays queued, with every one after it, and its own turn gets the
            standard refusal. The take and the registry run to their end
            whatever cancellation arrives (``wait_shielded``): a row that is
            committed is a message the turn's closure writes. The taken ones
            are announced (``user_injected``)."""
            if (
                self.mid_turn is None
                or not messages
                or getattr(messages[-1], "type", None) != "tool"
            ):
                return []
            candidates = await self.mid_turn.read()
            if not candidates:
                return []
            rule = getattr(self.pricer, "rule", None)
            humans = [await run_in_threadpool(_slipped_human, c, rule) for c in candidates]
            self._freeze([*messages, *humans])
            fitting = []
            for candidate, human in zip(candidates, humans):
                figures = self._alone_figures(human)
                if figures is not None:
                    logger.info(
                        f"A queued message does not fit the context window on its own "
                        f"(prompt_tokens={figures[0]}, context_tokens={figures[1]}): it "
                        f"stays queued for its own turn, with the {len(candidates) - len(fitting) - 1} "
                        f"after it"
                    )
                    break
                fitting.append((candidate, human))
            if not fitting:
                return []
            task = asyncio.ensure_future(self._take(fitting))
            if await wait_shielded(task):
                raise asyncio.CancelledError()
            taken, slipped = task.result()
            if taken:
                self._announce(lambda: user_injected_event(taken), _SLIPPED_ANNOUNCE_FAILED)
            return slipped

        async def _take(self, fitting) -> tuple[list, list]:
            """Take ``fitting`` (candidates and their messages) out of the
            queue; the turn's registry holds what was taken before this
            returns. ``(taken, their HumanMessages)``."""
            taken = await self.mid_turn.take([candidate for candidate, _human in fitting])
            by_id = {human.id: human for _candidate, human in fitting}
            slipped = [by_id[m.queue_id] for m in taken if m.queue_id in by_id]
            if self.slipped is not None:
                self.slipped.add(slipped)
            return taken, slipped

        async def awrap_tool_call(self, request, handler):
            """A tool's result, cut when it would leave the answer no room
            (``src.agents.result_room``)."""
            from langchain_core.messages import ToolMessage

            result = await handler(request)
            messages = list((request.state or {}).get("messages") or [])
            if (
                not isinstance(result, ToolMessage)
                or not messages
                or not _known_window(self.allocated_window)
            ):
                return result
            room = self._result_room(messages, request.state.get(COMPACTION_PAUSE_KEY))
            cut = within_room(result.content, room, hop_ratio(messages[-1]) or 0.0)
            if cut == result.content:
                return result
            logger.warning(
                f"Tool result cut, the context window is nearly full: tool={result.name}, "
                f"room_tokens={room}, window={self.allocated_window}"
            )
            return result.model_copy(update={"content": cut})

        def _result_room(self, messages, paused_at) -> int:
            """The tokens one result of the last step may take: what the
            allocated window has left past ``answer_reserve``, shared between
            the calls of the step. What a compaction can still absorb counts
            as free, at the size of its summary: it runs before the next call
            of the model, unless one failed, in this turn or a little before
            (``paused_at``, the state's ``COMPACTION_PAUSE_KEY``)."""
            self._freeze(messages)
            # The engine's own count of the request that made the call, when it
            # gave one, then the call.
            usage = getattr(messages[-1], "usage_metadata", None) or {}
            used = usage.get("input_tokens") or (self._overhead + self._real_count(messages[:-1]))
            used += self._real_count(messages[-1:])
            question = last_human_index(messages) or 0
            # A compaction keeps the answer before the question
            # (``compaction_cutoff``).
            history = self._real_count(messages[: max(0, question - 1)])
            freed = max(0, history - summary_cap(self.allocated_window))
            if _compaction_paused(messages, paused_at):
                freed = 0
            left = self.allocated_window - answer_reserve(self.allocated_window) - used + freed
            return left // max(1, len(getattr(messages[-1], "tool_calls", None) or []))

        def _alone_figures(self, message) -> Optional[tuple[int, int]]:
            """``_refusal_figures`` of ``message`` alone with the request's
            overhead and the answer's floor, budget-counted; ``None`` when it
            fits, and when the overhead alone does not (the message is not
            what is too long then: the engine's own overflow says so)."""
            if _refusal_figures(self._budget_count([]), self.allocated_window) is not None:
                return None
            return _refusal_figures(self._budget_count([message]), self.allocated_window)

        def _refuse_a_message_too_long(self, messages) -> None:
            """Raise ``TurnRefused`` when the new message (the last user
            message that bounds a turn) does not fit the allocated window on
            its own, with the request's overhead and the answer's floor
            (``_alone_figures``, counted as the output budget counts,
            ``_budget_count``): no compaction can make room for it, so none
            runs. The memory kind when that window is the child's memory
            bound."""
            last = last_human_index(messages)
            if last is None or is_previous_summary(messages[last]):
                return
            figures = self._alone_figures(messages[last])
            if figures is None:
                return
            needed, limit = figures
            memory = _memory_bound_of(self.engine) == limit
            kind = "message_too_long_memory" if memory else "message_too_long"
            raise TurnRefused(kind, prompt_tokens=needed, context_tokens=limit)

        def _refusal(self, messages) -> Optional[tuple[int, int]]:
            """``_refusal_figures`` of the whole request, budget-counted."""
            return _refusal_figures(self._budget_count(messages), self.allocated_window)

        def _refuse_unless_it_fits(self, messages, *, state_update=None) -> None:
            """Raise ``TurnRefused`` (``summary_failed``, or
            ``summary_failed_after_steps`` once a tool of the turn ran, whose
            work the line then says is kept) when the whole
            request -- ``O`` + ``messages``, budget-counted -- does not fit the
            allocated window (``_refusal_figures``), no compaction having made
            room; ``state_update`` is what the refusal still writes."""
            figures = self._refusal(messages)
            if figures is not None:
                needed, limit = figures
                asked = last_human_index(messages) or 0
                steps = any(getattr(m, "type", None) == "tool" for m in messages[asked:])
                raise TurnRefused(
                    "summary_failed_after_steps" if steps else "summary_failed",
                    state_update=state_update,
                    prompt_tokens=needed,
                    context_tokens=limit,
                )

        async def asummarize_head(self, messages, cutoff: int) -> tuple[list, dict]:
            """The manual compaction of ``messages`` at ``cutoff``
            (``manual_compaction_cutoff``, > 0): ``(update, facts)`` -- the
            update that replaces the whole state by the summary and the kept
            tail, as ``abefore_model`` returns it, and the facts of its
            ``done`` event. Nothing is written here."""
            from langchain_core.messages import RemoveMessage
            from langgraph.graph.message import REMOVE_ALL_MESSAGES

            self._freeze(messages)
            messages_to_summarize, preserved = self._partition_messages(messages, cutoff)
            summary = await self._acreate_summary(messages_to_summarize)
            # Never ``kept_from`` on a manual compaction: its separator sits
            # under the last answer and freezes everything above it, the kept
            # exchange included (only an automatic compaction leaves its own
            # message editable),
            # so its marker must read conservatively.
            update = [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                *self._build_new_messages(summary),
                *preserved,
            ]
            return update, dict(self._last_compaction)

        def _record_kept_from(self, preserved) -> None:
            """Put the summarized-zone boundary (``first_kept_turn_id``) on
            the AUTOMATIC compaction's facts, for its ``done`` event; omitted
            when no kept user message has an id (the marker then reads
            conservatively). A manual compaction never records one."""
            kept_from = first_kept_turn_id(preserved)
            if kept_from is not None and self._last_compaction is not None:
                self._last_compaction[COMPACTION_KEPT_FROM] = kept_from

        def _announce(self, build, failure: str = _COMPACTION_ANNOUNCE_FAILED) -> None:
            """Write the event ``build()`` returns on the turn's stream. The
            announcement never costs the turn: no runtime is no channel, and
            a failing channel is one WARNING per turn and per announcement,
            ``failure`` its record (a compaction's by default)."""
            writer = getattr(self._runtime, "stream_writer", None)
            if writer is None:
                return
            try:
                writer(build())
            except Exception:
                if failure not in self._announce_warned:
                    self._announce_warned = self._announce_warned | {failure}
                    logger.warning(failure, exc_info=True)

        def _announce_done(self) -> None:
            facts = self._last_compaction
            if facts is None:
                return
            self._announce(
                lambda: {
                    "t": COMPACTION_EVENT,
                    "phase": "done",
                    "reason": compaction_reason(
                        self.engine, self.working_window, self.allocated_window
                    ),
                    **facts,
                }
            )

        async def _acreate_summary(self, messages_to_summarize):
            """Summarize, never losing what the previous summary knew.

            The previous summary is set aside from the pool, the pool is
            bounded to the budget by fair share (``_bound_for_summary``:
            short messages stay whole, only oversized ones are cut to their
            head and tail around an omission marker), and the previous
            summary is prepended back. A transient failure of the summary
            call is RAISED: the turn fails with the history intact and the
            next turn retries. A deterministic one -- or a summary
            ``summary_rejection`` turns down -- takes the size path: one
            retry at half the budget, bounded the same way. When that fails
            too: ``None`` (automatic: the caller keeps the history and
            pauses) or ``CompactionFailedException`` (manual). One WARNING
            per failed attempt; an unexpected error is one ERROR with its
            traceback (``_attempt_failed``; in manual mode those records are
            DEBUG and the causes ride the raised
            ``CompactionFailedException``).
            """
            from src.agents.middleware import (
                note_cut_answers_in_transcript,
                note_stopped_questions,
                strip_stale_tool_results,
            )

            if not messages_to_summarize:
                return "No previous conversation history."
            # The summary call may take a while (it reads the whole pool):
            # said before it starts.
            self._announce(lambda: {"t": COMPACTION_EVENT, "phase": "start"})
            previous = next((m for m in messages_to_summarize if is_previous_summary(m)), None)
            pool = [m for m in messages_to_summarize if m is not previous]
            previous = _without_listing(previous)
            # The pool holds only past turns: their KB/web results are read as
            # the light copies the model last saw (excerpts, snippets and
            # sources, no instruction lines), so what the summarizer reads is
            # what its bound counts. A question stopped before any answer is
            # read as stopped, its answer line kept or not: the summarizer
            # would otherwise answer the last one in place of a summary. An
            # answer stopped mid-way is read as cut after its line: it would
            # otherwise finish it.
            pool = note_cut_answers_in_transcript(
                note_stopped_questions(
                    strip_stale_tool_results(pool, all_past=True),
                    self._stopped_ids,
                )
            )
            # The images it may read: those the loaded model sees, never one
            # an image-blind server would refuse (the summary call runs
            # outside the request middlewares).
            pool = _summary_pool(pool, vision=self.vision, single_image=self.single_image)
            budget = self.trim_tokens_to_summarize or SUMMARY_TRIM_DEFAULT_TOKENS
            bounded = self._bound_pool(pool, budget)
            summary = await self._summarize(previous, bounded, attempt="first")
            if summary is not None:
                return self._compacted(messages_to_summarize, summary)
            retry_budget = max(1, budget // 2)
            bounded = self._bound_pool(pool, retry_budget)
            summary = await self._summarize(previous, bounded, attempt="retry")
            if summary is None and self.manual:
                raise CompactionFailedException(trace="; ".join(self._attempt_failures))
            if summary is None:
                return None
            return self._compacted(messages_to_summarize, summary)

        def _build_new_messages(self, summary: str) -> list:
            (message,) = super()._build_new_messages(summary)
            if not self.attachments:
                return [message]
            content = f"{message.content}{self.attachments}"
            return [message.model_copy(update={"content": content})]

        def _bound_pool(self, pool, budget: int) -> list:
            """``pool`` bounded to ``budget``: its oldest images first become
            their ``[image]`` mention (``_mention_oldest_images``), then, if
            it still does not fit, the text is shared out
            (``_bound_for_summary``), the mentions kept. A pool that still
            carries an image pays the image line out of its budget: the
            trim budget's margin keeps room for the template without it."""
            line = counter_text_tokens(SUMMARY_IMAGE_LINE)
            pool = _mention_oldest_images(pool, budget - line, self._pool_count)
            if any(_has_image_part(m) for m in pool):
                return pool
            return _bound_for_summary(pool, budget, self._pool_count, self._weight_of)

        async def _summarize(self, previous, bounded, *, attempt):
            """One summary call; the text, or None after a deterministic
            failure (logged). A transient failure propagates."""
            messages = ([previous] if previous is not None else []) + list(bounded)
            request = summary_request(messages, self.summary_prompt)
            try:
                response = await self.model.ainvoke(
                    request, config={"metadata": {"lc_source": SUMMARY_SOURCE_MARKER}}
                )
            except Exception as exc:
                if _is_transient_summary_error(exc):
                    raise
                if _is_rejection(exc):
                    self._attempt_failed(
                        logging.WARNING,
                        f"Compaction summary call rejected ({attempt} attempt): "
                        f"{type(exc).__name__}, status={getattr(exc, 'status_code', None)}",
                        cause=f"{attempt} attempt: {type(exc).__name__}",
                    )
                else:
                    self._attempt_failed(
                        logging.ERROR,
                        f"Compaction summary call failed ({attempt} attempt): "
                        f"{type(exc).__name__}",
                        cause=f"{attempt} attempt: {type(exc).__name__}",
                        exc_info=True,
                    )
                return None
            summary = _answer_part(response.text)
            if not summary:
                # An empty summary would replace the whole history with
                # nothing: a failure, never a success. A summary that only
                # thought (an unclosed ``<think>``) is one too.
                self._attempt_failed(
                    logging.WARNING,
                    f"Compaction summary call returned no text ({attempt} attempt)",
                    cause=f"{attempt} attempt: no text",
                )
                return None
            reason = summary_rejection(summary, messages)
            if reason is not None:
                self._attempt_failed(
                    logging.WARNING,
                    f"Compaction summary rejected ({attempt} attempt): {reason}, "
                    f"summary_chars={len(summary)}, "
                    f"read_chars={sum(len(_message_body(m)) for m in messages)}, "
                    f"read_messages={len(messages)}",
                    cause=f"{attempt} attempt: summary rejected ({reason})",
                )
                return None
            return summary

        def _attempt_failed(self, level, message, *, cause, exc_info=False) -> None:
            """The record of one failed summary attempt. Automatic: at
            ``level``. Manual: DEBUG, the cause kept for the
            ``CompactionFailedException`` the compaction then raises -- the
            endpoint's WARNING is the failure's one record."""
            if self.manual:
                self._attempt_failures.append(cause)
                logger.debug(message, exc_info=exc_info)
            else:
                logger.log(level, message, exc_info=exc_info)

        def _compacted(self, messages_to_summarize, summary):
            """Log the compaction (with the threshold it ran at) and record its
            facts for ``done``."""
            logger.info(
                f"Conversation compacted: {len(messages_to_summarize)} message(s) "
                f"summarized into {len(summary or '')} chars, "
                f"threshold={self.compaction_threshold}%"
                f"{', manual' if self.manual else ''}"
            )
            self._last_compaction = {
                "summarized": summarized_message_count(messages_to_summarize),
                "summary": summary,
            }
            return summary

    return _Logged_Summarization_Middleware


# Hard cap on LangGraph super-steps per turn (#277). Without it the graph
# defaults leave a runaway agent unbounded: a small model that keeps issuing the
# identical tool call gets the identical result back and never converges (Qwen3
# 0.6B repeated one KB search 53 times, holding the turn for ~16 minutes before
# emitting garbage). Past the bound the graph raises GraphRecursionError, which
# the turn handles gracefully below instead of letting the user stare at a
# spinner.
#
# The bound is counted in tool steps, the product's budget, and the limit
# LangGraph takes is computed from the agent each turn builds
# (``recursion_limit_for``): a step costs one superstep per node it crosses
# (the model, the tools, and each ``before_model`` and ``after_model``
# middleware node), so a constant would shrink the budget silently whenever a
# node joins the stack (the permission step did: one more per step).
MAX_TOOL_HOPS = 10


def recursion_limit_for(agent: Any, max_hops: int = MAX_TOOL_HOPS) -> int:
    """LangGraph's recursion limit that lets ``agent`` take ``max_hops``
    tool steps and its final answer: ``(2 + B + A) x (max_hops + 1)``, with
    B and A its ``before_model`` and ``after_model`` middleware nodes. A
    resumed run starts LangGraph's budget again, so a turn split by approval
    cards is bounded by the permission step's own count, from the thread
    state (``src.agents.permission_middleware``)."""
    names = list(getattr(agent, "nodes", {}) or {})
    hooks = sum(1 for n in names if n.endswith(".before_model") or n.endswith(".after_model"))
    return (2 + hooks) * (max_hops + 1)


# The generic failure: the English apology behind ``ERROR_SENTINEL`` (defined
# with the curated turns, ``src.agents.curated_turns``). It is also what closes
# a failed turn in the thread state, so the model reads it back on the next
# request whichever failure it was.
ERROR_MESSAGE = (
    f"{ERROR_SENTINEL} I apologize, but I encountered an error while generating "
    "a response. Please try asking your question again."
)

# What closes a turn the client interrupted before anything was streamed (a
# disconnect, Stop, a closed tab): the model node was cancelled before it wrote
# an answer, and the history must still alternate -- strict chat templates
# (Gemma, Mistral) reject two user messages in a row. When answer text was
# streamed, that text closes the turn instead (it is what the conversation
# service persists, stripped like its row), marked with ``CUT_ANSWER_KWARG``
# unless the model had reported the end of its answer. ASCII, addressed to the
# model.
INTERRUPTED_ANSWER_MESSAGE = "[The answer was interrupted.]"
# The mark of an answer cut off after its first words (a Stop, a closed window,
# a quit, the client's timeout), in the ``additional_kwargs`` of the message
# that closes its turn (never sent to a server): the thread holds the words
# exactly as the conversation stores them, and what the model reads of the stop
# is projected from the mark, on the user's side (``note_cut_answers``,
# ``src.agents.middleware``), never in the assistant's voice, which a model
# could copy into its own answers.
CUT_ANSWER_KWARG = "erudi_cut_answer"
# What the model reads at the start of the message after such an answer, in
# its requests and the projection of the next request (the compaction
# counter weighs its messages on the noted copies, and counts them as the
# thread holds them): without it the words read as a complete answer that
# stops mid-sentence, and a small model finishes it -- a summary then holds
# a whole answer, sources included, that was never written. It says the
# answer was cut, never who cut it. ASCII, addressed to the model.
CUT_ANSWER_USER_NOTE = "[The previous answer was cut off before it finished.]"
# What follows such an answer's line in the summarizer's transcript
# (``note_cut_answers_in_transcript``), which is text to summarize: a pool
# that ends on that answer still reads it as cut. ASCII, addressed to the
# model.
CUT_ANSWER_NOTE = "[This answer was cut off before it finished.]"
# What the model reads after a question whose turn that line closes, in its
# requests and in the transcript a summary reads (``note_stopped_questions``,
# ``src.agents.middleware``), never in the thread: without it a small model
# reads the question as still open and answers it in place of the next
# message, or writes its answer in place of a summary. ASCII, addressed to
# the model.
STOPPED_QUESTION_NOTE = "[The user stopped this message before any answer.]"
# The result written for a tool call the interruption left unanswered: a
# call without its result is as invalid to a chat template as two user
# messages in a row. ASCII, addressed to the model.
INTERRUPTED_TOOL_RESULT = "[The tool call was interrupted.]"
# The result written for a call of a paused step that a settled card never
# let run (a call the rules allowed beside an asked one). ASCII, addressed to
# the model.
NOT_RUN_TOOL_RESULT = "[The tool call was not run.]"
# How long closing an interrupted turn may take (a checkpointer write). The
# guard waits for it; past this, the turn is released with one WARNING.
INTERRUPTED_WRITE_TIMEOUT_S = 10.0
# How long taking a turn back may spend writing the thread
# (``AgentRunner.aremove_turn``): past it the take-back fails, so the
# conversation's exclusive section never hangs on a checkpointer.
RETRACT_WRITE_TIMEOUT_S = 10.0
# How long deleting a thread's older checkpoints may take
# (``AgentRunner.aforget_older_checkpoints``), after the section of a
# take-back or a regenerate: past it the ones not yet deleted stay (the
# batches already committed stay deleted), with one WARNING, and the
# take-back or the regenerate still succeeds. Measured on the real cluster:
# 0.85 s for a thread of 300 turns never compacted (1,200 checkpoints, 285 MB
# of message lists), 1 ms when its older checkpoints were already gone.
HISTORY_PRUNE_TIMEOUT_S = 30.0
# Why a take-back is refused when its turn is not the conversation's last
# (``not_last_turn_conflict``).
NOT_LAST_TURN = "not_last_turn"


@dataclass(frozen=True)
class ThreadQuestion:
    """A question as the thread holds it (``AgentRunner.athread_questions``):
    its message id, its text, and how many images rode with it."""

    id: str
    text: str
    image_count: int = 0


def not_last_turn_conflict() -> StateConflictException:
    """The 409 of a take-back whose turn is followed by another question:
    removing it would remove that later exchange too. Nothing is written."""
    return StateConflictException(
        "Only the last message of a conversation can be taken back.",
        status_code=409,
        detail={"reason": NOT_LAST_TURN},
    )


def _later_question(removed: list) -> bool:
    """Whether the thread's messages ``removed`` (a question and every
    message after it) hold a later question: a user message after an answer
    (an assistant message without tool calls). The user messages before it
    slipped into the turn's answer at its tool boundaries (#798)."""
    answered = False
    for message in removed[1:]:
        kind = getattr(message, "type", None)
        if kind == "ai" and not getattr(message, "tool_calls", None):
            answered = True
        elif kind == "human" and answered:
            return True
    return False


def _interrupted_answer(text: str, *, cut: bool = False) -> Any:
    """The AIMessage that closes an interrupted turn in the thread state:
    ``text`` stripped, as the conversation stores it, marked with
    ``CUT_ANSWER_KWARG`` when ``cut`` (the model had not reported the end of
    its answer); ``INTERRUPTED_ANSWER_MESSAGE`` when it is blank."""
    from langchain_core.messages import AIMessage

    text = text.strip()
    if not text:
        return AIMessage(content=INTERRUPTED_ANSWER_MESSAGE)
    return AIMessage(content=text, additional_kwargs={CUT_ANSWER_KWARG: True} if cut else {})


def _closing_messages(committed: list, answer_text: str, *, cut: bool = False) -> list:
    """What closes a turn the COMMITTED state leaves open, or ``[]``.

    * ends with the turn's question: the answer;
    * ends with an AI message whose tool calls are not all answered (or with
      some of their results): one result per unanswered call, then the answer;
    * ends with a tool result, every call answered: the answer;
    * ends with an AI message without tool calls: nothing -- the turn is closed.
    """
    from langchain_core.messages import ToolMessage

    if not committed:
        return []
    last = committed[-1]
    if last.type == "human":
        return [_interrupted_answer(answer_text, cut=cut)]
    if last.type not in ("ai", "tool"):
        return []
    if last.type == "ai" and not getattr(last, "tool_calls", None):
        return []
    caller_index = next(
        (
            i
            for i in range(len(committed) - 1, -1, -1)
            if committed[i].type == "ai" and getattr(committed[i], "tool_calls", None)
        ),
        None,
    )
    closing = []
    if caller_index is not None:
        answered = {
            getattr(m, "tool_call_id", None)
            for m in committed[caller_index + 1 :]
            if m.type == "tool"
        }
        closing = [
            ToolMessage(
                content=INTERRUPTED_TOOL_RESULT,
                tool_call_id=call.get("id"),
                name=call.get("name"),
            )
            for call in committed[caller_index].tool_calls
            if call.get("id") not in answered
        ]
    return closing + [_interrupted_answer(answer_text, cut=cut)]


# The curated turns (``src.agents.curated_turns``) the stream failures
# become. A context-window overflow (PR-G): both local engines reject an
# over-budget prompt with a precise 400 that names the real numbers
# (src.agents.overflow.parse_context_overflow discriminates it from a generic
# 400), and the app never silently truncates or shifts the conversation to make
# it fit. The turn names what limits the conversation: the MEMORY kind when the
# limit the engine refused on is the memory bound of the loaded child
# (``BaseEngine.memory_bound_tokens``: the bound the MLX child enforces, or the
# window a llama.cpp engine sized from its memory budget: RAM on CPU, VRAM on
# CUDA), the model-window kind otherwise (a model whose own window binds, a
# window llama-server's fit chose, a failed memory bound, an inherited
# ``MAX_KV_SIZE``). A stream out of wall-clock budget (#573): the two silences
# are not the same failure and must not read the same -- one says the model
# never started on a prompt this size (retrying makes it WORSE: the history
# only grows), the other says it started and then stopped.


def _share_tokens(overflow: ContextOverflow, share: Optional[float]) -> Optional[int]:
    """What ``share`` of the rejected request would need on its own, in the
    engine's own tokens: ``ceil(P * s) + OUTPUT_BUDGET_FLOOR_TOKENS``, with
    ``P`` the engine's prompt count (the prompt alone when the error breaks
    it out) and ``s`` the share the chat client estimated: the request
    without its history (``ContextOverflow.alone_share``), or without the
    current turn's tool rounds either (``message_share``). The estimate can
    be off in absolute terms (digits, short words); its error is about the
    same on every part of one request, so the share scales the exact count.
    ``None`` without a share."""
    if share is None or overflow.prompt_tokens is None:
        return None
    prompt = (
        overflow.prompt_only_tokens
        if overflow.prompt_only_tokens is not None
        else overflow.prompt_tokens
    )
    return math.ceil(prompt * share) + OUTPUT_BUDGET_FLOOR_TOKENS


def _context_overflow_answer(overflow: ContextOverflow, memory_bound: Optional[int]) -> dict:
    """The curated turn a parsed ``ContextOverflow`` becomes: the numbers
    when the wire error carried them, the numberless kind when it matched
    but didn't parse (still an honest overflow message, just without figures).
    ``memory_bound`` is the loaded engine's ``memory_bound_tokens()``: a limit
    equal to it is the machine's memory, not the model's window.

    When the request would still not fit without its history (``_share_tokens``
    above the limit), a new conversation would not help, and the turn names
    what is too long, with that figure: "this message alone"
    (``message_too_long``, its memory variant), or the steps of the answer
    (``steps_too_long``, its memory variant) when the message fits without
    them. The conversation kinds otherwise, with the engine's own figures."""
    if overflow.prompt_tokens is None or overflow.context_tokens is None:
        return curated_answer("context_overflow_unsized")
    memory = memory_bound is not None and overflow.context_tokens == memory_bound
    alone = _share_tokens(overflow, overflow.alone_share)
    if alone is not None and alone > overflow.context_tokens:
        message = _share_tokens(overflow, overflow.message_share)
        steps = message is not None and message <= overflow.context_tokens
        kind = "steps_too_long" if steps else "message_too_long"
        return curated_answer(
            f"{kind}_memory" if memory else kind,
            prompt_tokens=alone,
            context_tokens=overflow.context_tokens,
        )
    return curated_answer(
        "memory_overflow" if memory else "context_overflow",
        prompt_tokens=overflow.prompt_tokens,
        context_tokens=overflow.context_tokens,
    )


def _closing_line(curated: dict) -> str:
    """What the model reads back of a turn that ended on ``curated``: the
    generic failure, or the line itself when it is none (its steps ran)."""
    return ERROR_MESSAGE if curated.get("curated") else curated["text"]


def _share_field(share: Optional[float]) -> str:
    """``alone_share`` as the overflow WARNING writes it."""
    return "unknown" if share is None else f"{share:.2f}"


def _prefill_timeout_answer(budget_s: float) -> dict:
    """The curated turn of a model that did not start answering within
    ``budget_s``."""
    return curated_answer("prefill_timeout", minutes=max(1, round(budget_s / 60)))


def _stream_timeout_answer(exc: GenerationTimeoutException) -> dict:
    """The curated turn a ``GenerationTimeoutException`` becomes."""
    if exc.phase != PHASE_FIRST_CHUNK:
        return curated_answer("decode_timeout", seconds=round(INTER_CHUNK_BUDGET_S))
    # The estimated prompt size stays in the WARNING and out of the turn: it is
    # a deliberate UPPER BOUND (one token per UTF-8 byte, #573), so quoting it
    # to the user as a token count would overstate the real prompt several-fold.
    return _prefill_timeout_answer(exc.budget_s)


# What is said under an answer the model did not end, by its finish reason.
# ``content_filter`` is a cloud provider's; no local engine reports it.
_STOPPED_SHORT = {"length": "answer_too_long", "content_filter": "cloud_stopped"}

# The conversations told, since the app started, that their model does not take
# their reasoning effort: said under one answer, not under each.
_effort_said: set = set()


def _say_once(thread_id: str, llm: Any) -> bool:
    told = (thread_id, getattr(llm, "id", None))
    if told in _effort_said:
        return False
    _effort_said.add(told)
    return True


def _line_below(kind: str, **params: Any) -> dict:
    """A curated line under the text of an answer that has some."""
    event = curated_answer(kind, **params)
    return {**event, "text": f"\n\n{event['text']}"}


def _cloud_failure_answer(exc: CloudCallException, provider: str) -> dict:
    """The answer event of a cloud call that failed: the curated turn of its
    kind, naming ``provider``, or the generic failure for a request the
    provider refused for a reason of its own. Its words are the Details."""
    detail = _generic_failure_detail(exc)
    if not exc.said:
        del detail["detail"]
    if exc.kind == CLOUD_REQUEST_REFUSED:
        return {"t": "answer", "text": ERROR_MESSAGE, **detail}
    return {**curated_answer(exc.kind, provider=provider), **detail}


def _construction_error_message(exc: Exception) -> str:
    """Curated, traceback-free error turn for a failed agent construction.

    Agent construction is where the model is loaded (``build_chat_model`` ->
    ``engine.get_model_and_tokenizer``). When that load fails with an
    ``EngineException`` -- a specific, already-curated diagnostic like a missing
    model folder, no ``.gguf`` found, a corrupt GGUF, or a child server that
    died on spawn (#88) -- surface its message so the user learns what is
    actually wrong and can act (re-download / pick another model). Any other
    failure keeps the generic message. Neither path leaks a traceback:
    ``EngineException`` messages are hand-written, not stringified stack traces.
    """
    if isinstance(exc, EngineException):
        return f"{ERROR_SENTINEL} {sanitize(str(exc))}"
    return ERROR_MESSAGE


def _generic_failure_detail(exc: BaseException, child_death: Optional[str] = None) -> dict:
    """What a generic failure carries next to its headline (#615): the cleaned
    leaf cause and the id of the failing request, so the interface can show
    both under the red message and the matching Diagnostics entry is findable.
    Built where the exception is caught. When the inference child died
    (``child_death``, a ``ChildDeath`` cause), that is the cause: the
    exception is only the transport symptom of the death (#690)."""
    detail = clean_detail(child_death) if child_death else error_detail(exc)
    return {"detail": detail, "request_id": get_request_id()}


def _construction_error_event(exc: Exception) -> dict:
    """The answer event a failed agent construction becomes.

    Beyond the curated text, an ``EngineException`` that identified its cause
    carries it: ``code`` (one of
    ``src.engines.cuda_compatibility.CUDA_FAILURE_CODES``) and ``raw`` (the
    child's captured output). The conversation service copies both onto the
    wire ``error`` event, which is where the renderer picks them up to offer
    the matching remedy -- switching to the CPU engine, updating the driver --
    instead of a generic apology.

    Riding on the existing answer event rather than a new event type keeps the
    persistence path untouched: the text still accumulates into the assistant
    message exactly as before, and a client that ignores the extra keys sees
    the stream it has always seen.
    """
    event: dict = {"t": "answer", "text": _construction_error_message(exc)}
    if not isinstance(exc, EngineException):
        event.update(_generic_failure_detail(exc))
    code = getattr(exc, "engine_code", None)
    if code:
        event["code"] = code
        raw = getattr(exc, "engine_trace", None)
        if raw:
            event["raw"] = raw
    return event


# ===================== Tool-call accumulation (#90) =====================
# Tool-call args stream as JSON fragments across ``AIMessageChunk.tool_call_chunks``
# (keyed by call index). Fragments are NEVER emitted raw: they accumulate here and
# a single complete ``tool_call`` event is emitted per call once assembled (on the
# tools node's ToolMessage, or at final flush).


def _chunk_get(chunk: Any, key: str) -> Any:
    """Read a field from a ``tool_call_chunk`` (a TypedDict at runtime, but be
    defensive about object-shaped chunks from other langchain versions)."""
    if isinstance(chunk, dict):
        return chunk.get(key)
    return getattr(chunk, key, None)


def _accumulate_tool_call(pending: dict, chunk: Any) -> None:
    """Fold one streamed ``tool_call_chunk`` into the per-index buffer.

    ``name`` and ``id`` arrive once (kept on first sight); ``args`` arrive as
    string fragments and are concatenated in order.
    """
    index = _chunk_get(chunk, "index")
    if index is None:
        index = 0
    slot = pending.setdefault(index, {"name": None, "args": "", "id": None})
    name = _chunk_get(chunk, "name")
    if name:
        slot["name"] = name
    call_id = _chunk_get(chunk, "id")
    if call_id:
        slot["id"] = call_id
    frag = _chunk_get(chunk, "args")
    if frag:
        slot["args"] += frag


def _parse_tool_args(raw: str) -> dict:
    """Accumulated args JSON -> dict when it parses to an object, else
    ``{"raw": <string>}``. Empty args -> ``{}``. Never returns raw fragments."""
    raw = (raw or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {"raw": raw}
    return parsed if isinstance(parsed, dict) else {"raw": raw}


def _drain_tool_calls(pending: dict, verdicts: Optional[dict] = None) -> list:
    """Emit one complete ``tool_call`` event per accumulated call (index order),
    then clear the buffer so the next agent step accumulates fresh. A call
    the permission step let run or refused without a card (``verdicts``)
    carries its ``permission``."""
    events = []
    for index in sorted(pending):
        slot = pending[index]
        event = {
            "t": "tool_call",
            "name": slot["name"] or "",
            "args": _parse_tool_args(slot["args"]),
        }
        permission = getattr((verdicts or {}).get(slot["id"]), "permission", None)
        if permission:
            event["permission"] = permission
        events.append(event)
    pending.clear()
    return events


@dataclass(frozen=True)
class FittedTurn:
    """A turn's request as the window of the loaded model takes it: what
    ``astream_text``'s ``fit`` returns. ``notices``: the ``answer`` events that
    say what it shortened."""

    system_prompt: str
    tools: Optional[list]
    user_message: str | list
    notices: tuple = ()


@dataclass(frozen=True)
class TurnPermissions:
    """The permission step of a conversation turn: the conversation it
    decides for and where it reads the rules and records the calls it asks
    about (``src.agents.permission_middleware``)."""

    conversation_id: int
    store: Any


@dataclass
class GenParams:
    """Per-request generation parameters (resolved from payload-or-conversation)."""

    temperature: float
    top_p: float
    max_tokens: int


# How long a stream that broke on a transport error waits for the inference
# child to be seen dead, and how often it looks. The connection drops while the
# process is still being torn down: on Windows the reset can reach the client
# before the process handle reports the exit of a ``llama-server.exe`` ended
# from Task Manager. A child still running after the wait is not the cause.
CHILD_DEATH_GRACE_S = 1.0
CHILD_DEATH_POLL_S = 0.05


def _is_transport_failure(exc: BaseException) -> bool:
    """Whether ``exc`` (or what led to it) is the HTTP connection to the
    inference child breaking -- the symptom of a child that died mid-answer."""
    import httpx

    return any(isinstance(e, httpx.TransportError) for e in exception_chain(exc))


def _observe_child_death(engine) -> Any:
    """The engine's inference child's death (``ChildDeath``: ``cause`` and
    ``report``), read once, or None when it runs, when nothing is loaded or
    when the engine has no child."""
    probe = getattr(engine, "child_death", None)
    if probe is None:
        return None
    try:
        return probe()
    except Exception:  # a diagnostic must never mask the failure it describes
        return None


async def _await_child_death(engine, exc: BaseException) -> Any:
    """The death the failure's record did not see yet, for the Details leaf.

    After a transport failure the connection can drop before the process
    handle reports the exit: look again for up to ``CHILD_DEATH_GRACE_S``. Any
    other failure is answered at once (None).
    """
    if not _is_transport_failure(exc):
        return None
    death = None
    deadline = time.monotonic() + CHILD_DEATH_GRACE_S
    while death is None and time.monotonic() < deadline:
        await asyncio.sleep(CHILD_DEATH_POLL_S)
        death = _observe_child_death(engine)
    return death


def _observe_child_output_mark(engine) -> Optional[int]:
    """A position in the inference child's output (``child_output_mark``),
    taken when the turn starts; None when the engine cannot tell."""
    probe = getattr(engine, "child_output_mark", None)
    if probe is None:
        return None
    try:
        return probe()
    except Exception:  # a diagnostic must never mask the turn it describes
        return None


def _observe_child_output(engine, since_mark: Optional[int]) -> str:
    """What the inference child wrote since ``since_mark``
    (``child_output_tail``), or "" when the engine has none to read or
    reading it fails."""
    probe = getattr(engine, "child_output_tail", None)
    if probe is None:
        return ""
    try:
        return probe(since_mark=since_mark) or ""
    except Exception:  # a diagnostic must never mask the failure it describes
        return ""


def _metal_out_of_memory_in(exc: BaseException, engine, since_mark: Optional[int]) -> Optional[str]:
    """The line that says the GPU ran out of memory (#504), when it did: in
    the failure's own messages, or in what the child wrote during this turn
    (the only place a surviving child leaves it, and where a dead one's last
    words are). Never the child's older output: an earlier turn's out-of-memory
    the child survived is not this failure's cause."""
    messages = [str(e) for e in exception_chain(exc)]
    return find_metal_out_of_memory(*messages, _observe_child_output(engine, since_mark))


def _child_crash_suffix(death: Any) -> str:
    """`; llama-server child is dead (...). <last output>` for an observed
    death (``_observe_child_death``), else ""."""
    return f"; {death.report}" if death is not None else ""


@dataclass(frozen=True)
class _TurnImages:
    """What a model call's images cost (``rule``, the loaded model's, read
    from its own files), whether the model sees them (``vision``: it is
    positively vision-capable; otherwise every image is sent as its
    ``[image]`` marker) and whether it reads one image per request
    (``single_image``: then only the last image of a request is sent)."""

    rule: ImageTokenRule
    vision: bool
    single_image: bool = False

    @property
    def pricer(self) -> ImagePricer:
        return ImagePricer(self.rule)


# ``_turn_images``: read the vision capability from the model's files.
_PROBE_VISION = object()


def _turn_images(engine: Any, llm: Any, supports_vision: Any = _PROBE_VISION) -> _TurnImages:
    """The ``_TurnImages`` of ``llm`` on ``engine``: its rule
    (``engine.image_token_rule``, the unknown rule without a link or an
    engine that reads none), ``supports_vision`` (read from the model's
    files, ``engine.model_supports_vision``, when the caller has none) and,
    for a model that sees images, whether it reads only one per request
    (``engine.model_reads_one_image``). Reads local files: threadpool.
    A cloud model's images cost what the formula says, and are seen unless its
    provider says no."""
    if isinstance(engine, Cloud_Seat):
        return _TurnImages(rule=UNKNOWN_RULE, vision=engine.cloud.sees_images)
    link = getattr(llm, "link", None)
    reader = getattr(engine, "image_token_rule", None)
    rule = reader(link) if callable(reader) and link else UNKNOWN_RULE
    if supports_vision is _PROBE_VISION:
        probe = getattr(engine, "model_supports_vision", None)
        supports_vision = probe(link) if callable(probe) and link else None
    vision = supports_vision is True
    one = getattr(engine, "model_reads_one_image", None)
    single_image = vision and callable(one) and bool(link) and one(link) is True
    return _TurnImages(rule=rule, vision=vision, single_image=single_image)


@dataclass(frozen=True)
class _CompactionSetup:
    """What ``AgentRunner._compaction_setup`` built for one compaction."""

    budget: Any
    allocated_window: Optional[int]
    working_window: Optional[int]
    summary_max_tokens: int
    # ``_build_middleware``'s list; the summarization middleware is last.
    middleware: list

    @property
    def summarizer(self) -> Any:
        return self.middleware[-1]


class CompactionStore(Protocol):
    """What a manual compaction (``AgentRunner.acompact``) needs from the
    conversation's own store, the messages table. Each is called under the
    generation guard."""

    async def refuse_if_open(self) -> None:
        """Raise when the conversation cannot be compacted now (its last row
        is a question without an answer); read under the guard, since a turn
        persists its answer only after releasing it."""

    async def still_exists(self) -> bool:
        """Whether the conversation still exists, once the checkpoint is
        rewritten."""

    async def save_separator(self, event: dict) -> None:
        """Save the compaction's ``done`` event below the last answer."""


def _turn_closure(
    committed: list, answer_text: str, slipped: Optional[TurnSlipped], *, cut: bool = False
) -> list:
    """What closes a turn the COMMITTED state leaves open: the messages that
    slipped into it and ``committed`` lacks -- their rows are committed, so
    the thread must hold them, each once (``TurnSlipped.missing_from``) --
    then ``_closing_messages`` of the thread they complete; ``[]`` when
    nothing is missing and the turn is closed. Idempotent: written again, it
    finds nothing missing."""
    missing = slipped.missing_from(committed) if slipped is not None else []
    return missing + _closing_messages(committed + missing, answer_text, cut=cut)


def _closed_thread(messages: list) -> list:
    """``messages`` closed the way ``_repair_alternation`` closes a failed
    turn, when the committed thread ends open (a repair that did not land)."""
    return messages + _closing_messages(messages, ERROR_MESSAGE)


def _record_unanswered_failure(thread_id: str, failure: BaseException) -> None:
    """The record of a manual compaction's failure that no response will
    carry (its client is gone), at the level its response would have had."""
    if isinstance(failure, CompactionFailedException):
        level = logging.WARNING
    elif isinstance(failure, AppBaseException):
        level = log_level_for_status(failure.status_code)
    else:
        level = logging.ERROR
    logger.log(
        level,
        f"Manual compaction of thread {thread_id} failed while its client was gone: "
        f"{type(failure).__name__}",
        exc_info=failure if level >= logging.ERROR else None,
    )


class AgentRunner:
    """Streams a conversation's agent turn as structured events.

    ``_astream_events`` is the single capture loop (answer / thinking / tool_call /
    tool_result); ``astream_text`` hands its events to the caller (see the module
    docstring). ``checkpointer`` (the app-wide ``AsyncPostgresSaver``) holds the
    conversations' threads; without one only ``astream_oneshot`` runs.
    """

    def __init__(self, checkpointer: Optional[BaseCheckpointSaver] = None):
        self.checkpointer = checkpointer

    async def astream_text(
        self,
        *,
        llm,
        user_message: str | list,
        system_prompt: str,
        params: GenParams,
        thread_id: str,
        compaction_threshold: int,
        kb_context_block: Optional[str] = None,
        kb_language_line: str = "",
        tools: Optional[list] = None,
        context: Optional[Any] = None,
        supports_vision: Optional[bool] = None,
        effort_plan: Optional[EffortPlan] = None,
        announce_idle_reload: bool = False,
        turn_id: Optional[str] = None,
        mid_turn: Optional[MidTurnSource] = None,
        permissions: Optional[TurnPermissions] = None,
        resume: Optional[dict] = None,
        attachments: str = "",
        fit: Optional[Callable[[int, ImagePricer, Callable], Awaitable[FittedTurn]]] = None,
    ) -> AsyncIterator[dict]:
        """The turn's event stream (:meth:`_astream_events`), closed with its
        consumer.

        The conversation service frames the events as NDJSON. Error paths ride
        an ``answer`` event carrying the ERROR sentinel string, which it maps
        to an ``error`` event on the wire (DB persistence unchanged). A curated
        turn's answer event also carries ``curated_error``
        (``src.agents.curated_turns``).

        ``compaction_threshold`` is the conversation's compaction threshold
        (#607, a whole percent): it sizes the trigger, the keep and the
        futility guard, and reaches the memory brake with the turn's
        measurement.

        ``announce_idle_reload``: whether this turn may tell the user the model
        reloads because the idle delay or the Unload button unloaded it (a
        conversation that already has turns; a new one shows its first-reply
        hint). The engine's unload record is consumed either way, before the
        model is resolved, so a turn cancelled before the load loses the
        notice.

        ``turn_id``: the id the question's ``HumanMessage`` enters the thread
        with (the client's ``client_turn_id``); a generated UUID when None,
        so every question in a thread has an id known before it is written.
        ``add_messages`` keeps a provided id, and so do the checkpointer and
        a compaction (the kept tail is re-added as is): a later operation on
        the turn finds its question by that id. The question enters the
        thread only when the agent starts, so a turn stopped before (waiting
        for the generation lock, loading the model) has none there.

        ``mid_turn``: where the messages sent while this turn answers come
        from (a conversation's queue, ``src.agents.mid_turn``): each one
        slips in at the next tool boundary, announced as ``user_injected``.
        The compaction middleware takes them in; None: nothing slips in.

        ``permissions``: the conversation's permission step
        (``TurnPermissions``); None: every call runs. Only the calls of the
        tools the turn offers are decided; a name the model invented gets the
        agent's unknown-tool error. A step that asks pauses the turn: the
        stream ends on ``{"t": "approval_request", ...}`` (the card), the
        thread keeps the pending step, and nothing closes the turn.
        ``resume``: the value a card's answer resumes the paused turn with
        (``user_message`` is then not read): the run continues the thread's
        pending step instead of starting from a new question.

        ``fit``: what the turn sends once the window of the loaded model is
        known (``FittedTurn``), in place of ``system_prompt``, ``tools`` and
        ``user_message``, which were made before. It is given the window, the
        price of the images, and what reads the messages of the thread. Not
        called when the engine reports no window.
        """
        # ``aclosing``: closing THIS generator closes the capture loop (and,
        # through it, LangGraph) right away, inside the generation guard.
        async with contextlib.aclosing(
            self._astream_events(
                llm=llm,
                user_message=user_message,
                system_prompt=system_prompt,
                params=params,
                thread_id=thread_id,
                kb_context_block=kb_context_block,
                kb_language_line=kb_language_line,
                tools=tools,
                context=context,
                supports_vision=supports_vision,
                effort_plan=effort_plan,
                compaction_threshold=compaction_threshold,
                announce_idle_reload=announce_idle_reload,
                turn_id=turn_id,
                mid_turn=mid_turn,
                permissions=permissions,
                resume=resume,
                attachments=attachments,
                fit=fit,
            )
        ) as events:
            async for event in events:
                yield event

    async def _astream_events(
        self,
        *,
        llm,
        user_message: str | list,
        system_prompt: str,
        params: GenParams,
        thread_id: str,
        compaction_threshold: int,
        kb_context_block: Optional[str] = None,
        kb_language_line: str = "",
        tools: Optional[list] = None,
        context: Optional[Any] = None,
        supports_vision: Optional[bool] = None,
        effort_plan: Optional[EffortPlan] = None,
        announce_idle_reload: bool = False,
        turn_id: Optional[str] = None,
        mid_turn: Optional[MidTurnSource] = None,
        permissions: Optional[TurnPermissions] = None,
        resume: Optional[dict] = None,
        attachments: str = "",
        fit: Optional[Callable[[int, ImagePricer, Callable], Awaitable[FittedTurn]]] = None,
    ) -> AsyncIterator[dict]:
        """The single capture loop: structured events for the whole turn (#90).

        Yields ``{"t":"answer","text":...}`` (the content channel, outside any
        inline ``<think>``), ``{"t":"thinking","text":...}`` (the servers'
        dedicated reasoning channel, plus inline ``<think>`` content caught by
        the fallback splitter, #554), one
        ``{"t":"tool_call","name":...,"args":{...}}`` per call, and
        ``{"t":"tool_result","name":...,"text":...}`` per ToolMessage, and the
        compaction middleware's ``{"t":"compaction","phase":"start"|"done",...}``
        (#614) and ``{"t":"user_injected","items":[...]}`` (the messages that
        slipped in at a tool boundary, #798), read from LangGraph's custom
        stream beside the messages.

        Error paths (#252 construction failure, streaming failure, #573 stream
        budget expiry) yield a curated ERROR sentinel as an ``answer`` event --
        each one saying what actually happened. Callers map it: the
        conversation service turns a sentinel-prefixed answer into an ``error``
        wire event while still accumulating the sentinel STRING for persistence
        (DB behavior unchanged per #225-D4).
        """
        # Deferred (#160): first turn pays the agent-stack import, boot doesn't.
        from langchain.agents import create_agent
        from langchain_core.messages import HumanMessage
        from langgraph.errors import GraphRecursionError

        from src.agents.permission_middleware import ToolHopLimitException

        from src.agents.middleware import (
            ASKED_AGAIN,
            CUT_CALL,
            _AlternationSeparatorMiddleware,
            _AskAgainMiddleware,
            _FoldSystemIntoUserMiddleware,
            _ImageCostMiddleware,
            _KbBeforeWebMiddleware,
            _KbContextMiddleware,
            _LastImageOnlyMiddleware,
            _ShownImagesMiddleware,
            _StopNotesMiddleware,
            _StripImagesForTextModel,
        )
        from src.engines.alternation_capability import model_alternation_rules
        from src.engines.system_role_capability import model_supports_system_role

        # Where the turn runs: this computer's engine, or a cloud provider.
        target = turn_target(llm)
        engine = target.engine
        # The question's id in the thread (``astream_text``, ``turn_id``).
        question_id = turn_id or str(uuid.uuid4())
        # The messages that slip into this turn at its tool boundaries
        # (``mid_turn``): its bounds skip them, and its closures write them.
        slipped = TurnSlipped()
        # recursion_limit bounds a runaway agent (#277); it rides at the top level
        # of the run config, alongside (not inside) ``configurable``, computed
        # from the agent once it is built (``recursion_limit_for``).
        run_config: dict = {
            "recursion_limit": 3 * (MAX_TOOL_HOPS + 1),
            "configurable": {"thread_id": thread_id},
        }
        # The verdict of each call of the turn (the permission step's), read
        # when its ``tool_call`` event goes out; ``permission_step`` is set
        # once the turn's agent carries the step.
        verdicts: dict = {}
        permission_step: Optional[TurnPermissions] = None

        holder = GenerationHolder(HOLDER_CONVERSATION, _conversation_id_of(thread_id))
        # A request stopped while this model reloaded left the load running
        # in the background, and this turn waits for it as it takes the lock
        # below: why the model reloads is said now, before that wait (#818).
        handed_reason = target.reload_reason()
        reload_announced = bool(handed_reason) and (
            handed_reason == RELOAD_REASON_MEMORY or announce_idle_reload
        )
        if reload_announced:
            yield {"t": "memory_reload", "reason": handed_reason}
        # A load another request left running in the background is waited for
        # when it is this turn's model, stopped otherwise.
        async with target.guard(holder):
            try:
                # The loaded child may serve this turn's weights under a
                # sibling id (a KB assistant and its base, #755): re-key it
                # first, so every probe below sees this turn's model loaded.
                _adopt_loaded_model(engine, llm)
                # The memory brake unloaded this model while memory was
                # tight: resolving it below reloads it, which takes a while.
                # Said first (the conversation service's attachment notices
                # are already out), before the model is resolved.
                reload_reason: Optional[str] = None
                if _brake_reload_pending(engine, llm):
                    reload_reason = RELOAD_REASON_MEMORY
                    if not reload_announced:
                        reload_announced = True
                        yield {"t": "memory_reload", "reason": reload_reason}
                elif reason := _unload_reason_peeked(engine, llm):
                    # The idle delay or the user's Unload button unloaded it
                    # (not the brake): same state on the wire, with the
                    # reason the copy follows. The record is only read here,
                    # and taken once the model is resolved: a turn stopped
                    # during the load leaves it for the next one.
                    reload_reason = reason
                    if announce_idle_reload and not reload_announced:
                        reload_announced = True
                        yield {"t": "memory_reload", "reason": reason}
                # The brake's turn_start sample, for the child this turn will
                # use, BEFORE the model is resolved: a shrink here applies to
                # this very turn. Shielded: it may talk to the child.
                if _engine_overrides(engine, "brake_point"):
                    outcome = await run_reset_shielded(
                        functools.partial(
                            engine.brake_point, POINT_TURN_START, llm_id=getattr(llm, "id", None)
                        )
                    )
                    # llama.cpp: the sample respawned the child (or tried to,
                    # and the model reloads now): this turn re-prefills the
                    # conversation, so the reload state is said in this turn.
                    if not reload_announced and _respawned(outcome):
                        reload_reason = RELOAD_REASON_MEMORY
                        yield {"t": "memory_reload", "reason": RELOAD_REASON_MEMORY}
                # Another app already takes the graphics card from THIS
                # turn's model (the eviction gauge's cached state; the
                # turn_start sample above reads it again for a loaded child
                # unless a generation ended less than the settle delay ago):
                # said now, before the answer the user would otherwise wait
                # for unwarned. Read, never sampled here. Only when the loaded
                # child serves this turn's model: another model's contention
                # says nothing about the one this turn loads. The turn-end
                # check then does not say it again.
                contention_said = _serves_turn_model(engine, llm) and _gpu_contention_active(engine)
                if contention_said:
                    yield dict(_GPU_CONTENTION_WARNING)
                sampling = resolve_sampling_defaults(llm, engine=engine)
                # No implicit tools (#129): callers own the tool list (built by
                # ``plan_turn``); ``tools=None`` means a zero-tool agent.
                effective_tools = tools if tools is not None else []
                # What every request of this turn carries beyond the state:
                # the system prompt and the tool schemas, and the KB additions.
                # The compaction middleware and the warning projection cost it
                # in real tokens; the client stamps the KB part's size so the
                # ratio it measures excludes a block the next request drops.
                overhead = request_overhead(
                    system_prompt, kb_context_block, kb_language_line, effective_tools
                )
                # Resolving the chat model loads the child when it is not up.
                model = await target.client(
                    build_chat_model,
                    holder,
                    reload_reason=reload_reason or handed_reason,
                    temperature=params.temperature,
                    top_p=params.top_p,
                    max_tokens=params.max_tokens,
                    # Per-model extra sampling keys (#388); the user-facing
                    # three above still come from the conversation row.
                    sampling=sampling,
                    # The turn's reasoning effort (1.1.2): its wire value,
                    # when the artifact has a native lever for it.
                    effort_plan=effort_plan,
                    kb_additions=overhead.added_text,
                    # Each call's usage feeds the turn's memory measurement
                    # (MLX); the summary and title clients push nothing.
                    record_usage=True,
                    # One INFO line per model call of the turn
                    # (``Model call:``).
                    call_log_label=f"thread_id={thread_id}",
                )
                # The model is resolved: the unload record read above is
                # taken now (a stale one, the model being up, is dropped).
                _unload_reason_taken(engine, llm)
                # What this model's images cost, read from its own files, and
                # the costs the new message stores for its images (the
                # formula, until a request's usage corrects them).
                images = await run_in_threadpool(_turn_images, engine, llm, supports_vision)
                window = self._compaction_windows(engine=engine)[0]
                if fit is not None and _known_window(window):
                    # The turn was planned before the model was loaded, or
                    # before the memory brake moved its window.
                    fitted = await fit(
                        window,
                        images.pricer,
                        functools.partial(self._thread_messages, thread_id),
                    )
                    system_prompt, user_message = fitted.system_prompt, fitted.user_message
                    effective_tools = fitted.tools if fitted.tools is not None else []
                    overhead = request_overhead(
                        system_prompt, kb_context_block, kb_language_line, effective_tools
                    )
                    for notice in fitted.notices:
                        yield notice
                question = HumanMessage(user_message, id=question_id)
                entries = (
                    await run_in_threadpool(cost_entries, user_message, images.rule)
                    if resume is None
                    else None
                )
                if entries:
                    question = HumanMessage(
                        user_message,
                        id=question_id,
                        additional_kwargs={IMAGE_COSTS_KWARG: entries},
                    )
                # The compaction (memory accounting, windows, summary client
                # and middleware), built AFTER build_chat_model so the child
                # is up; also what ``acompact`` builds.
                compaction = await self._compaction_setup(
                    target,
                    params=params,
                    sampling=sampling,
                    overhead=overhead,
                    compaction_threshold=compaction_threshold,
                    images=images,
                    mid_turn=mid_turn,
                    slipped=slipped,
                    attachments=attachments,
                )
                budget = compaction.budget
                allocated_window = compaction.allocated_window
                working_window = compaction.working_window
                from src.agents.middleware import _PendingMessagesNoteMiddleware

                # The messages that slip in come through the compaction
                # middleware: the request then names every one to answer.
                middleware = [*compaction.middleware, _PendingMessagesNoteMiddleware()]
                # What the user stopped is sent as stopped: a question
                # before any answer, an answer mid-way.
                middleware = [*middleware, _StopNotesMiddleware()]
                if kb_context_block:
                    # After summarization: the merge must see the final
                    # message list that actually reaches the model.
                    middleware = [
                        *middleware,
                        _KbContextMiddleware(kb_context_block, kb_language_line),
                    ]
                tool_names = {getattr(t, "name", None) for t in effective_tools}
                if {"search_knowledge_base", "web_search"} <= tool_names:
                    # A Knowledge Base assistant with web search on searches
                    # its documents before the web (#707): the guard wraps
                    # tool execution only, so its place in the list is free.
                    middleware = [*middleware, _KbBeforeWebMiddleware()]
                if supports_vision is not True:
                    # Unless the model is POSITIVELY vision-capable, strip images
                    # (#212): unknown capability (None) is treated like False, so
                    # a maybe-text-only model never breaks on an attachment (the
                    # services prepend a user-facing notice). Outermost, so images
                    # are gone before the KB merge re-reads the last user message.
                    middleware = [_StripImagesForTextModel(), *middleware]
                else:
                    # A vision model's call that carried a new image corrects
                    # that image's stored cost from its usage (after the call).
                    # First, so it reads the header of an image without a
                    # stored cost off the event loop before the compaction
                    # counts it. A model that reads one image per request is
                    # sent the last one only: outermost among the request
                    # wrappers, so the KB merge and the fold see the request
                    # as it goes.
                    one_image = [_LastImageOnlyMiddleware()] if images.single_image else []
                    middleware = [_ImageCostMiddleware(images.rule), *one_image, *middleware]
                    # The images a command showed go in a user message.
                    middleware = [*middleware, _ShownImagesMiddleware()]
                if not await run_in_threadpool(
                    model_supports_system_role, getattr(llm, "link", None)
                ):
                    # Model's chat template rejects a system role (Gemma): fold the
                    # system prompt into the first user turn instead of 500ing every
                    # turn. Innermost (added last), so it folds the FINAL messages
                    # after the KB merge has shaped the last user message.
                    middleware = [*middleware, _FoldSystemIntoUserMiddleware()]
                alternation = await run_in_threadpool(
                    model_alternation_rules, getattr(llm, "link", None)
                )
                if alternation:
                    # The template rejects two user messages in a row, or a
                    # user message right after a tool result (Gemma,
                    # Mistral), which a conversation holds after a settle of
                    # its queue or a message slipped in at a tool boundary:
                    # an empty answer there, in the request only. Innermost,
                    # on the final messages. A model without those rules
                    # gets no middleware: its request is unchanged.
                    middleware = [*middleware, _AlternationSeparatorMiddleware(alternation)]
                if effective_tools:
                    # Innermost of all: it sends the final request again.
                    middleware = [*middleware, _AskAgainMiddleware()]
                if permissions is not None and (effective_tools or resume):
                    from src.agents.permission_middleware import _PermissionMiddleware
                    from src.agents.permissions import permission_of

                    permission_step = permissions
                    # The shell decides its own calls (``src.shell.tool``):
                    # this run's session, and the verdicts its calls go out with.
                    shell = getattr(context, "shell", None)
                    if shell is not None:
                        shell.begin_run(verdicts)
                    # Outermost: a refused call never reaches another
                    # tool wrapper (the KB-before-web guard would search).
                    middleware = [
                        _PermissionMiddleware(
                            permissions.conversation_id,
                            permissions.store,
                            max_hops=MAX_TOOL_HOPS,
                            verdicts=verdicts,
                            offered=frozenset(getattr(t, "name", None) for t in effective_tools),
                            entries={
                                t.name: entry
                                for t in effective_tools
                                if (entry := permission_of(t)) is not None
                            },
                        ),
                        *middleware,
                    ]
                agent = create_agent(
                    model,
                    tools=effective_tools,
                    system_prompt=system_prompt,
                    checkpointer=self.checkpointer,
                    middleware=middleware,
                    context_schema=type(context) if context is not None else None,
                )
                run_config["recursion_limit"] = recursion_limit_for(agent)
                logger.info(
                    f"Agent built: llm={getattr(llm, 'id', '?')} "
                    f"({getattr(llm, 'name', '?')}), "
                    f"tools={[getattr(t, 'name', str(t)) for t in effective_tools]}, "
                    f"kb_context={'yes' if kb_context_block else 'no'}"
                    + (", resumed=yes" if resume is not None else "")
                )
            except Exception as exc:
                if isinstance(exc, ModelLoadCancelledException):
                    # The shutdown stopped the load this turn still waited
                    # for (only the shutdown stops a load whose request is
                    # still there): the turn ends the way a Stop ends it,
                    # with its interrupted answer, never an error.
                    logger.info(
                        f"Agent construction stopped: llm={getattr(llm, 'id', '?')}, "
                        f"thread_id={thread_id}: {exc}"
                    )
                    raise asyncio.CancelledError() from exc
                if isinstance(exc, CloudCallException):
                    # The provider's key could not be read: nothing was sent.
                    logger.warning(
                        f"Cloud turn not started: kind={exc.kind}, "
                        f"llm={getattr(llm, 'id', '?')}, thread_id={thread_id}"
                    )
                    yield _cloud_failure_answer(exc, target.cloud.provider_name)
                    return
                logger.exception(
                    f"Agent construction failed: llm={getattr(llm, 'id', '?')} "
                    f"({getattr(llm, 'name', '?')}), thread_id={thread_id}"
                )
                # #252: construction failed (model load / spawn). Emit the curated
                # sentinel as an answer event; callers map it to an error turn.
                yield _construction_error_event(exc)
                return

            # A turn that does not end normally -- the client went away
            # (GeneratorExit at a yield, or a cancellation), or an exception
            # escaped -- flags the child it ran against, through the hook the
            # factory bound to the handle captured at BUILD time (never
            # ``cls._model`` read now): the MLX engine then sends a barrier
            # before its next prefix-cache reset. Deterministic, at guard
            # release, in addition to the client-level flag.
            abandon_hook = getattr(model, "abandon_hook", None)
            memory_token = None
            # The answer text this turn has handed to its consumer -- what the
            # conversation service persists. An interrupted turn is closed in
            # the thread state with it (``_close_interrupted_turn``), marked as
            # cut unless a model hop had reported the end of the answer
            # (``finish_reason``, below).
            streamed_answer: list = []
            finish_reason: Optional[str] = None

            def _record(event: dict) -> dict:
                if event.get("t") == "answer":
                    streamed_answer.append(event.get("text") or "")
                return event

            turn_memory_finished = False

            async def _finish_turn_memory() -> None:
                """The end of the turn's memory: close the measurement window
                (the turn ended normally), then the brake's turn_end sample,
                shielded -- at most once per turn, from whichever of its two
                sites comes first (the success path before the warning
                check; the close after the stream for the turns that
                recovered from an error)."""
                nonlocal turn_memory_finished
                if turn_memory_finished:
                    return
                turn_memory_finished = True
                if memory_token is not None:
                    await run_in_threadpool(
                        _close_memory_window,
                        engine,
                        memory_token,
                        abandoned=False,
                        compaction_threshold=compaction_threshold,
                    )
                if _engine_overrides(engine, "brake_point"):
                    await run_reset_shielded(functools.partial(engine.brake_point, POINT_TURN_END))

            try:
                # The prefix cache belongs to ONE conversation (MLX; a no-op on
                # llama.cpp): claim it for this thread now that the child is
                # resolved and before the agent sends anything. A reset it
                # needs runs shielded: the guard is never left while it still
                # talks to the child.
                if _engine_overrides(engine, "claim_prefix"):
                    await run_reset_shielded(
                        functools.partial(engine.claim_prefix, f"conv:{thread_id}")
                    )
                # What this turn really uses is measured on the child (MLX):
                # the window opens after the claim (its reset is not this
                # turn's memory) and closes at the end of the turn, inside
                # the guard. On the CPU engine opening it only tells the brake
                # a turn ran (no token, nothing measured).
                if _engine_overrides(engine, "begin_memory_window"):
                    memory_token = await run_in_threadpool(engine.begin_memory_window)

                # Aggregate-only stream accounting (never log per token): start,
                # first-token latency, then one completion line with totals.
                # ``char_count`` counts ANSWER text only -- reasoning is counted
                # apart (``reasoning_chars``) and must not inflate the answer
                # accounting nor the empty-final signal below. ``finish_reason``
                # keeps the LAST finish_reason a model hop reported (#554): it
                # picks the curated empty-answer wording and lands in the
                # completion log for field-report attribution.
                stream_start_s = time.perf_counter()
                # Where the child's output stood when the turn began: a failure
                # is attributed only to what the child wrote after it (#504).
                child_output_mark = _observe_child_output_mark(engine)
                first_token_s: Optional[float] = None
                chunk_count = 0
                char_count = 0
                reasoning_chars = 0
                # An empty final answer after a tool (#90) was asked for again
                # (``_AskAgainMiddleware``); one still empty ends on a
                # curated line. ``emitted_model_text`` tracks non-blank ANSWER
                # text ONLY (post-splitter): a model that only thinks wrote
                # nothing. ``tool_ran`` picks the line.
                emitted_model_text = False
                tool_ran = False
                splitter = ThinkSplitter()
                pending_tool_calls: dict = {}
                # Pre-tool narration (#297), tool-carrying turns only: each model
                # hop's post-splitter ANSWER text streams live and is noted here.
                # The hop's first tool_call_chunk retracts it (``_retract_hop``:
                # one ``answer_retracted`` event carrying exactly that text,
                # which moves it to the reasoning) and flips
                # ``hop_has_tool_call`` so the rest of the hop streams as
                # thinking; a ToolMessage resets the flag for the next hop. The
                # hop that ends the turn is the answer: ``emitted_model_text``
                # and ``char_count`` count its text at stream end, never a
                # retracted hop's.
                agentic = bool(effective_tools)
                hop_answer: list[str] = []
                hop_has_tool_call = False

                def _retract_hop() -> Optional[dict]:
                    """The retraction of the answer text this hop streamed, or
                    None when it streamed none. That text is the end of
                    ``streamed_answer`` (nothing else answers mid-hop), which
                    forgets it: an interrupted turn is closed without it."""
                    if not hop_answer:
                        return None
                    del streamed_answer[len(streamed_answer) - len(hop_answer) :]
                    retracted = "".join(hop_answer)
                    hop_answer.clear()
                    return {"t": ANSWER_RETRACTED_EVENT, "text": retracted}

                def _count_hop_answer() -> None:
                    """The hop that ends the turn is the answer: count its text."""
                    nonlocal emitted_model_text, char_count
                    for text in hop_answer:
                        if text.strip():
                            emitted_model_text = True
                        char_count += len(text)
                    hop_answer.clear()

                logger.info(
                    f"Agent stream started: llm={getattr(llm, 'id', '?')}, "
                    f"thread_id={thread_id}"
                )

                # LangGraph is iterated in a child task (``isolated_stream``)
                # under ``aclosing``: whether this generator is closed by its
                # consumer or cancelled by a client disconnect (anyio
                # re-delivers that cancellation at every await), LangGraph
                # receives ONE cancellation, its exit cancels and awaits the
                # in-flight node, and all of it completes before the guard is
                # released -- never later from a finalizer or a stray task.
                def _agent_source():
                    # Called in the child task that iterates the agent: the
                    # registry of what slips in is this turn's for every
                    # node of it, and for nothing outside it.
                    enter_turn(slipped)
                    if resume is not None:
                        from langgraph.types import Command

                        agent_input: Any = Command(resume=resume)
                    else:
                        agent_input = {"messages": [question]}
                    return agent.astream(
                        agent_input,
                        config=run_config,
                        context=context,
                        # ``custom`` carries the compaction middleware's
                        # announcements (``_custom_event``).
                        stream_mode=["messages", "custom"],
                    )

                async with contextlib.aclosing(isolated_stream(_agent_source)) as agent_stream:
                    try:
                        async for mode, payload in agent_stream:
                            if mode != "messages":
                                if isinstance(payload, dict) and ASKED_AGAIN in payload:
                                    # What follows is another message.
                                    if payload[ASKED_AGAIN] == CUT_CALL:
                                        # Its call never ran: no step to show,
                                        # and what came before it is narration.
                                        pending_tool_calls.clear()
                                        retraction = _retract_hop()
                                        if retraction is not None:
                                            yield retraction
                                    for event in splitter.flush():
                                        reasoning_chars += len(event["text"])
                                        yield {"t": "thinking", "text": event["text"]}
                                    splitter = ThinkSplitter()
                                    for tc_event in _drain_tool_calls(pending_tool_calls, verdicts):
                                        yield tc_event
                                    hop_has_tool_call = False
                                    # A Stop from here cuts an answer, however
                                    # the empty message ended.
                                    finish_reason = None
                                    continue
                                announced = _custom_event(payload)
                                if announced is not None:
                                    yield announced
                                continue
                            token, meta = payload
                            if getattr(token, "type", None) == "tool":
                                # ToolMessage from the tools node: the model node has
                                # finished streaming this step's tool_call_chunks, so emit
                                # the complete tool_call event(s) first, then the result.
                                tool_text = getattr(token, "text", "") or ""
                                tool_ran = True
                                # Defensive (#297): narration not yet retracted (tool
                                # calls that arrived without streamed chunks) is
                                # retracted BEFORE the tool_call events.
                                retraction = _retract_hop()
                                if retraction is not None:
                                    yield retraction
                                for tc_event in _drain_tool_calls(pending_tool_calls, verdicts):
                                    yield tc_event
                                yield {
                                    "t": "tool_result",
                                    "name": getattr(token, "name", "") or "",
                                    "text": tool_text,
                                }
                                # The hop ended with tools: the next model hop starts
                                # with no call seen (#297).
                                hop_has_tool_call = False
                                continue
                            if meta.get("langgraph_node") == "model":
                                tc_chunks = getattr(token, "tool_call_chunks", None) or []
                                for tc_chunk in tc_chunks:
                                    _accumulate_tool_call(pending_tool_calls, tc_chunk)
                                if agentic and tc_chunks and not hop_has_tool_call:
                                    # First tool_call_chunk of this hop (#297): the
                                    # answer text it streamed was pre-tool narration --
                                    # retract it NOW (before the tool_call event): it
                                    # moves to the reasoning.
                                    hop_has_tool_call = True
                                    retraction = _retract_hop()
                                    if retraction is not None:
                                        yield retraction
                                # Dedicated reasoning channel (#554): both servers
                                # extract chain-of-thought server-side and the chat
                                # client re-attaches it to the chunk. A reasoning-only
                                # chunk has EMPTY ``.text`` but is stream activity all
                                # the same: it must start the first-token clock and
                                # count in the chunk total, or an all-reasoning turn
                                # would look like a silent hang in the logs.
                                reasoning_delta = (
                                    getattr(token, "additional_kwargs", None) or {}
                                ).get("reasoning_content") or ""
                                text = getattr(token, "text", "")
                                hop_finish = (getattr(token, "response_metadata", None) or {}).get(
                                    "finish_reason"
                                )
                                if hop_finish:
                                    finish_reason = hop_finish
                                if text or reasoning_delta:
                                    if first_token_s is None:
                                        first_token_s = time.perf_counter()
                                        logger.info(
                                            f"Agent first token: llm={getattr(llm, 'id', '?')}, "
                                            f"latency_ms={(first_token_s - stream_start_s) * 1000:.0f}"
                                        )
                                    chunk_count += 1
                                if reasoning_delta:
                                    # Reasoning is thinking by definition, on every
                                    # hop: never answer text a tool call retracts (#297).
                                    reasoning_chars += len(reasoning_delta)
                                    yield {"t": "thinking", "text": reasoning_delta}
                                if text:
                                    for event in splitter.feed(text):
                                        if event["t"] != "answer":
                                            # Real <think> content (fallback splitter
                                            # families): flows immediately.
                                            reasoning_chars += len(event["text"])
                                            yield _record(event)
                                        elif agentic and hop_has_tool_call:
                                            # Post-tool-call text in a narrating hop
                                            # (#297): also narration -> thinking.
                                            yield {"t": "thinking", "text": event["text"]}
                                        elif agentic:
                                            # Tool-carrying turn, no tool call yet this
                                            # hop: the text streams live (#297) and is
                                            # noted -- it is either narration (a tool
                                            # call follows and retracts it) or the
                                            # final answer (counted at stream end).
                                            hop_answer.append(event["text"])
                                            yield _record(event)
                                        else:
                                            if event["text"].strip():
                                                emitted_model_text = True
                                            char_count += len(event["text"])
                                            yield _record(event)
                        # A step that asked paused the turn (the permission step's
                        # ``interrupt``): no answer, no curated turn
                        # and no closure -- any of them would write over the
                        # pending step and lose the card. Its calls and the card
                        # go out, and the turn ends here, its memory with it.
                        pause = await self._pending_approval(agent, run_config, permission_step)
                        if pause is not None:
                            retraction = _retract_hop()
                            if retraction is not None:
                                yield retraction
                            for tc_event in _drain_tool_calls(pending_tool_calls, verdicts):
                                yield tc_event
                            yield {"t": "approval_request", **pause}
                            await _finish_turn_memory()
                            logger.info(
                                f"Agent stream paused for approval: llm={getattr(llm, 'id', '?')}, "
                                f"thread_id={thread_id}, approval_id={pause.get('approval_id')}, "
                                f"duration_ms={(time.perf_counter() - stream_start_s) * 1000:.0f}"
                            )
                            return
                        # The final hop ended without a tool call: the text it
                        # streamed IS the final answer (#297) -- the only place a
                        # tool-carrying turn's text counts as emitted answer.
                        _count_hop_answer()
                        # Flush any buffered splitter text (a trailing partial tag, or an
                        # unclosed <think> -> thinking) BEFORE the empty-final decision.
                        for event in splitter.flush():
                            if event["t"] == "answer":
                                if event["text"].strip():
                                    emitted_model_text = True
                                char_count += len(event["text"])
                            else:
                                reasoning_chars += len(event["text"])
                            yield _record(event)
                        # A tool call that never produced a ToolMessage this turn (rare):
                        # emit it now so the trace still records the attempt.
                        for tc_event in _drain_tool_calls(pending_tool_calls, verdicts):
                            yield tc_event
                        # No answer text (#554): deliver the curated empty-answer
                        # turn as a NORMAL answer instead of yielding nothing (which
                        # crashed the downstream empty-content guard into a generic
                        # error that also dropped the trace). After a tool, the line
                        # says its work is done; else the wording follows
                        # finish_reason: ``length`` = cut mid-reasoning, anything
                        # else = the model closed its turn without an answer.
                        if not emitted_model_text:
                            curated = curated_answer(
                                "cloud_declined"
                                if finish_reason == "content_filter"
                                else "empty_answer_after_tools"
                                if tool_ran
                                else "empty_answer_length"
                                if finish_reason == "length"
                                else "empty_answer_stop"
                            )
                            logger.info(
                                f"Turn ended with no answer text: llm={getattr(llm, 'id', '?')}, "
                                f"finish_reason={finish_reason or 'unknown'}, "
                                f"reasoning_chars={reasoning_chars}; yielding the curated turn"
                            )
                            char_count += len(curated["text"])
                            # State BEFORE the yield: a client that disconnects
                            # right after receiving the curated event closes this
                            # generator at the yield, and code after it never runs
                            # -- while the conversation service's finally still
                            # persists the curated line to SQL. Writing first keeps
                            # the checkpointer consistent with what a reload shows;
                            # the reverse window (state written, client already
                            # gone) is covered by the service's interrupted-turn
                            # handling. Without the write at all, the checkpointer
                            # keeps the EMPTY AIMessage the model node committed
                            # and the next turn replays an empty assistant turn.
                            # The model reads the English line; only the
                            # interface translates it (``curated_error``).
                            await self._write_curated_empty_turn(agent, run_config, curated["text"])
                            yield _record(curated)
                        elif finish_reason in _STOPPED_SHORT:
                            # Marked first, for the same reason as above.
                            await self._mark_cut_answer(agent, run_config)
                            logger.info(
                                f"Answer stopped short: llm={getattr(llm, 'id', '?')}, "
                                f"thread_id={thread_id}, finish_reason={finish_reason}"
                            )
                            yield _record(_line_below(_STOPPED_SHORT[finish_reason]))
                        elif getattr(model, "effort_changed", False) and _say_once(thread_id, llm):
                            provider_name = target.cloud.provider_name
                            yield _record(
                                _line_below("cloud_effort_changed", provider=provider_name)
                            )
                        # The turn's memory ends here: the window closes and the
                        # memory brake takes its turn_end sample, before the warning
                        # check below reads what the brake decided.
                        await _finish_turn_memory()
                        # Amber warning check, at end of turn on the POST-turn thread
                        # state: at most one ``memory_warning`` event. The memory
                        # brake's notice comes first (consumed here): a shrink is
                        # ``pressure`` -- the bound criterion is not evaluated then,
                        # its window would be the one before the shrink --, pressure
                        # from other apps is ``pressure_external``. Then, as long as
                        # another app takes the graphics card from the child (the CUDA
                        # engine's eviction gauge, read at this turn's start or idle),
                        # ``gpu_contention``, the bound criterion not evaluated either
                        # -- not yielded again when this turn's start already said it.
                        # Otherwise the event goes out ONLY when memory bounds the
                        # child's window and even a compaction down to the keep-tail
                        # would leave the next request at 85 % of the working window
                        # or more (``bound``; see ``_memory_warning_event`` for the
                        # projection). The conversation service forwards it to the
                        # wire and never persists it (it is a statement about NOW, on
                        # THIS machine). Its start and end per conversation are one
                        # INFO line each (``_track_memory_warning``).
                        notice = _consume_brake_notice(engine)
                        warning = (
                            dict(_BRAKE_WARNINGS[notice]) if notice in _BRAKE_WARNINGS else None
                        )
                        if warning is None and _gpu_contention_active(engine):
                            warning = dict(_GPU_CONTENTION_WARNING)
                        if warning is None:
                            warning = await self._memory_warning_event(
                                agent,
                                run_config,
                                budget,
                                working_window,
                                # The KB block of the turn just answered is not
                                # in the next request: the fixed part only.
                                overhead=RequestOverhead(
                                    fixed_est=overhead.fixed_est,
                                    fixed_text=overhead.fixed_text,
                                ),
                                allocated_window=allocated_window,
                                engine=engine,
                                compaction_threshold=compaction_threshold,
                                images=images,
                            )
                        if budget.used_fraction(0) is not None:
                            _track_memory_warning(engine, thread_id, warning is not None)
                        if warning is not None and not (
                            contention_said and warning == _GPU_CONTENTION_WARNING
                        ):
                            yield warning
                        duration_ms = (time.perf_counter() - stream_start_s) * 1000
                        logger.info(
                            f"Agent stream completed: llm={getattr(llm, 'id', '?')}, "
                            f"duration_ms={duration_ms:.0f}, chunks={chunk_count} (~tokens), "
                            f"reasoning_chars={reasoning_chars}, answer_chars={char_count}, "
                            f"finish_reason={finish_reason or 'unknown'}"
                        )
                    except TurnRefused as refusal:
                        # #690: the compaction middleware refused the turn
                        # before any model call (a message too long on its
                        # own, or a request that does not fit with its
                        # summary failed or paused). The app degraded on its
                        # own: one WARNING with the numbers, no traceback.
                        logger.warning(
                            f"Agent turn refused before generation: kind={refusal.kind}, "
                            f"llm={getattr(llm, 'id', '?')} ({getattr(llm, 'name', '?')}), "
                            f"thread_id={thread_id}, "
                            f"prompt_tokens={refusal.params.get('prompt_tokens')}, "
                            f"context_tokens={refusal.params.get('context_tokens')}"
                        )
                        curated = curated_answer(refusal.kind, **refusal.params)
                        await self._repair_alternation(
                            agent, run_config, slipped, text=_closing_line(curated)
                        )
                        if refusal.state_update:
                            await self._write_compaction_state(
                                agent, run_config, refusal.state_update
                            )
                        yield _record(curated)
                    except RunawayToolCallException as exc:
                        # A tool call that is not whole never runs
                        # (``tool_call_bound``), and the model, told so once
                        # (``_AskAgainMiddleware``), wrote another. What it
                        # wrote before is narration: the answer is the line.
                        logger.warning(
                            f"Agent stopped on a tool call that never came whole: "
                            f"reason={exc.reason}, kept=0, dropped={exc.dropped}, "
                            f"llm={getattr(llm, 'id', '?')}, thread_id={thread_id}"
                        )
                        retraction = _retract_hop()
                        if retraction is not None:
                            yield retraction
                        for event in splitter.flush():
                            yield {"t": "thinking", "text": event["text"]}
                        curated = curated_answer("tool_call_cut")
                        await self._repair_alternation(
                            agent, run_config, slipped, text=curated["text"]
                        )
                        yield _record(curated)
                    except (GraphRecursionError, ToolHopLimitException) as exc:
                        # #277: the agent hit its recursion limit (a small model looping
                        # on the same tool call). Degrade gracefully instead of surfacing a
                        # generic error after a long hang: keep the answer text streamed
                        # so far, or, if the model never produced usable text, a curated
                        # loop-limit turn; never a tool's result, which is no answer.
                        # The model reads that line on the next message, so it can go on.
                        logger.warning(
                            f"Agent hit recursion limit ({MAX_TOOL_HOPS} tool steps): "
                            f"{type(exc).__name__}, "
                            f"llm={getattr(llm, 'id', '?')}, thread_id={thread_id}"
                        )
                        # Deliver what was gathered: the text an interrupted hop
                        # streamed (#297) had no tool call yet, so it is answer.
                        _count_hop_answer()
                        for event in splitter.flush():
                            if event["t"] == "answer":
                                if event["text"].strip():
                                    emitted_model_text = True
                                char_count += len(event["text"])
                            yield _record(event)
                        curated = curated_answer("loop_limit")
                        await self._repair_alternation(
                            agent, run_config, slipped, text=curated["text"]
                        )
                        if not emitted_model_text:
                            yield _record(curated)
                    except GenerationTimeoutException as exc:
                        # #573: the stream stayed silent past its budget. Nothing
                        # crashed -- the watchdog ended the turn on a budget WE chose --
                        # so this is a degradation, logged at WARNING with the numbers
                        # behind the decision and no traceback (docs/logging.md), and
                        # the user gets a turn that names the actual cause.
                        logger.warning(
                            f"Agent stream timed out: llm={getattr(llm, 'id', '?')} "
                            f"({getattr(llm, 'name', '?')}), thread_id={thread_id}, "
                            f"phase={exc.phase}, budget_s={exc.budget_s:.0f}, "
                            f"est_prompt_tokens={exc.estimated_prompt_tokens}"
                        )
                        await self._repair_alternation(
                            agent, run_config, slipped, written="".join(streamed_answer)
                        )
                        # Text streamed before the timeout stays ahead of the
                        # curated turn.
                        yield _record(
                            curated_answer("cloud_overloaded", provider=target.cloud.provider_name)
                            if isinstance(engine, Cloud_Seat)
                            else _stream_timeout_answer(exc)
                        )
                    except Exception as exc:
                        # What a refusal says of a cloud model is kept for the
                        # next message (its window, that it reads no image).
                        await target.learn(exc)
                        overflow = parse_context_overflow(exc)
                        if overflow is not None:
                            # PR-G: the engine's own 400 already named the real
                            # numbers -- nothing crashed, the app degraded on its
                            # own, so WARNING (not exception) with the numbers and no
                            # traceback (docs/logging.md).
                            logger.warning(
                                f"Agent stream hit a context-window overflow: llm={getattr(llm, 'id', '?')} "
                                f"({getattr(llm, 'name', '?')}), thread_id={thread_id}, "
                                f"prompt_tokens={overflow.prompt_tokens}, "
                                f"context_tokens={overflow.context_tokens}, "
                                f"alone_share={_share_field(overflow.alone_share)}"
                            )
                            curated = _context_overflow_answer(overflow, _memory_bound_of(engine))
                            await self._repair_alternation(
                                agent,
                                run_config,
                                slipped,
                                text=_closing_line(curated),
                                written="".join(streamed_answer),
                            )
                            yield _record(curated)
                        elif isinstance(exc, CloudCallException):
                            # The provider's own words are the turn's Details,
                            # never a traceback: the app did what it could.
                            logger.warning(
                                f"Cloud turn failed: kind={exc.kind}, status={exc.http_status}, "
                                f"llm={getattr(llm, 'id', '?')}, thread_id={thread_id}: "
                                f"{exc.message}"
                            )
                            await self._repair_alternation(
                                agent, run_config, slipped, written="".join(streamed_answer)
                            )
                            yield _record(_cloud_failure_answer(exc, target.cloud.provider_name))
                        elif is_child_prefill_timeout(exc):
                            # Defense in depth (#573 alignment): the MLX child's
                            # token-queue timeout is sized ABOVE the parent's first-chunk
                            # ceiling (src.engines.mlx_engine), so this branch should
                            # never fire -- but if mlx_vlm.server's raw "Increase
                            # MLX_VLM_TOKEN_QUEUE_TIMEOUT ..." error ever surfaces, the
                            # child out-waited the parent (worth a WARNING) and the user
                            # must get the SAME curated prefill turn, never the internal
                            # env var name. Reported at WARNING with no traceback: the
                            # app degraded on its own (docs/logging.md).
                            window_probe = getattr(engine, "effective_context_tokens", None)
                            window = window_probe() if callable(window_probe) else None
                            ceiling = first_chunk_ceiling_s(window)
                            logger.warning(
                                f"Child token-queue timeout surfaced past the aligned budget: "
                                f"llm={getattr(llm, 'id', '?')} ({getattr(llm, 'name', '?')}), "
                                f"thread_id={thread_id}, ceiling_s={ceiling:.0f}"
                            )
                            await self._repair_alternation(agent, run_config, slipped)
                            # Reuse the parent watchdog's curated first-chunk turn.
                            yield _record(_prefill_timeout_answer(ceiling))
                        else:
                            # A stream that breaks because the inference child died shows
                            # up here as a connection error; the engine knows the exit
                            # code and the child's last lines, so ask it, once: the
                            # record and the turn's Details (#690) read the same
                            # observation. The record is written before anything
                            # waits, so a client gone meanwhile cannot lose it; only
                            # the Details leaf waits for a death not visible yet.
                            death = _observe_child_death(engine)
                            metal_line = _metal_out_of_memory_in(exc, engine, child_output_mark)
                            metal_note = (
                                f"; Metal out of memory: {sanitize(metal_line)}"
                                if metal_line
                                else ""
                            )
                            failure_record = (
                                f"Agent streaming failed: llm={getattr(llm, 'id', '?')} "
                                f"({getattr(llm, 'name', '?')}), thread_id={thread_id}"
                                f"{_child_crash_suffix(death)}{metal_note}"
                            )
                            if metal_line:
                                # #504: the app answers it with its own curated turn
                                # (like the other curated kinds): WARNING, no
                                # traceback, and no bug badge (docs/logging.md).
                                logger.warning(failure_record)
                            else:
                                logger.exception(failure_record)
                            if death is None:
                                death = await _await_child_death(engine, exc)
                            child_death = death.cause if death is not None else None
                            await self._repair_alternation(agent, run_config, slipped)
                            if metal_line:
                                # #504: the model is probably too large for this
                                # machine's graphics memory right now. The curated
                                # turn says so; Details keeps the technical cause
                                # (the process that stopped, when it did, then
                                # the engine's own line).
                                cause = (
                                    f"{child_death}: {metal_line}" if child_death else metal_line
                                )
                                yield _record(
                                    {
                                        **curated_answer("metal_out_of_memory"),
                                        **_generic_failure_detail(exc, cause),
                                    }
                                )
                            else:
                                yield _record(
                                    {
                                        "t": "answer",
                                        "text": ERROR_MESSAGE,
                                        **_generic_failure_detail(exc, child_death),
                                    }
                                )
            except BaseException as exit_in_flight:
                _flag_abandoned(abandon_hook)
                # Synchronous on purpose: the exit in flight (a closed
                # consumer, a cancellation) must not wait on a thread. It
                # reads two process counters and writes one small file.
                _close_memory_window(
                    engine,
                    memory_token,
                    abandoned=True,
                    compaction_threshold=compaction_threshold,
                )
                # The cancelled model node never committed this turn's
                # answer: close the turn in the thread state, inside the
                # guard, or the next question makes two user messages in
                # a row. A cancellation absorbed while that write ran is
                # not lost: re-raised, unless one is already in flight.
                absorbed = await self._close_interrupted_turn(
                    agent,
                    run_config,
                    "".join(streamed_answer),
                    slipped,
                    cut=finish_reason not in ("stop", "length"),
                )
                if absorbed and not isinstance(exit_in_flight, asyncio.CancelledError):
                    raise asyncio.CancelledError()
                raise
            # A turn that recovered from an error ends its memory here (a
            # no-op when the success path already did).
            await _finish_turn_memory()

    async def astream_oneshot(
        self,
        *,
        llm,
        prompt_text: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        conversation_id: Optional[int] = None,
    ) -> AsyncIterator[str]:
        """Stateless one-shot stream (no agent/checkpointer), e.g. title generation.

        Still routed through ``engine.generation_guard`` so it serializes with
        conversation generations and keeps the model pinned while streaming.
        Failures are swallowed (the caller falls back to a default).

        Yields ANSWER text only (#266): inline ``<think>`` reasoning is stripped
        by a ``ThinkSplitter``, mirroring the two other streaming paths.
        """
        from langchain_core.messages import HumanMessage

        target = turn_target(llm)
        engine = target.engine
        holder = GenerationHolder(HOLDER_TITLE, conversation_id)
        async with target.guard(holder):
            try:
                # The title of a new conversation is what loads the model: a
                # Stop during that load ends the title at once, so the
                # message's request (which waits for it) goes on, and the
                # load finishes in the background for it (#818).
                model = await target.client(
                    build_chat_model,
                    holder,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    # One-shot calls (titles) never want reasoning -- it
                    # would burn the whole tiny token budget inside
                    # <think>. The splitter below is the safety net for
                    # models/engines where chat-template-level suppression
                    # does not apply.
                    disable_thinking=True,
                    # ...and the native effort field says the same thing to
                    # the templates ``enable_thinking`` does not reach
                    # (1.1.2): a template that grades its reasoning reads
                    # "none" here and nothing at all from the
                    # chat-template kwarg.
                    effort_plan=NO_REASONING_PLAN,
                    # ...and that tiny budget is the point: the caller sized
                    # it for a 2-4 word title, so the automatic
                    # window-sized budget must not replace it.
                    auto_output_budget=False,
                    sampling=resolve_sampling_defaults(llm, engine=engine),
                    # A title falls back to its default name: a load that
                    # failed in the background is left for the turn, which
                    # shows it to the user.
                    report_failure=False,
                )
            except ModelLoadCancelledException as exc:
                # The shutdown stopped the load: the caller keeps its default.
                logger.info(f"One-shot model construction stopped: llm={llm.id}: {exc}")
                return
            except Exception:
                # The caller falls back to a default title: recovered, but the
                # cause is worth the traceback.
                logger.warning(
                    f"One-shot model construction failed: llm={getattr(llm, 'id', '?')} "
                    f"({getattr(llm, 'name', '?')}); using the default",
                    exc_info=True,
                )
                return
            splitter = ThinkSplitter()
            # Same rule as a conversation turn: a title that does not end
            # normally (its caller went away) flags the child it ran against,
            # through the hook bound to the build-time handle. ``aclosing``
            # closes ``BaseChatModel.astream`` here, but that generator does
            # not close the client's own stream deterministically, so the
            # HTTP response may close -- and the client-level flag may land --
            # only after the guard is released. This flag makes the next
            # prefix reset send a barrier first, which waits for that request.
            abandon_hook = getattr(model, "abandon_hook", None)
            try:
                try:
                    async with contextlib.aclosing(
                        model.astream([HumanMessage(prompt_text)])
                    ) as chunks:
                        async for chunk in chunks:
                            text = getattr(chunk, "text", "")
                            if not text:
                                continue
                            for event in splitter.feed(text):
                                if event["t"] == "answer":
                                    yield event["text"]
                except Exception:
                    logger.warning(
                        f"One-shot streaming failed: llm={getattr(llm, 'id', '?')} "
                        f"({getattr(llm, 'name', '?')}); using the default"
                        f"{_child_crash_suffix(_observe_child_death(engine))}",
                        exc_info=True,
                    )
                    return
            except BaseException:
                _flag_abandoned(abandon_hook)
                raise
            # Stream completed normally: drain the splitter. An unclosed
            # <think> flushes as thinking and is dropped on purpose -- the
            # caller then falls back to its default title.
            for event in splitter.flush():
                if event["t"] == "answer":
                    yield event["text"]

    async def acompact(
        self,
        *,
        llm,
        thread_id: str,
        params: GenParams,
        compaction_threshold: int,
        store: CompactionStore,
        attachments: str = "",
    ) -> dict:
        """Summarize the conversation's history now (``/compact``, #585).

        Returns the compaction's ``done`` event -- the automatic one's keys
        (``reason``, ``summarized``, ``summary``) plus
        ``manual: True`` -- or ``{"summarized": 0}`` when there is nothing
        to compact. ``store`` is the conversation's own store
        (``CompactionStore``).

        The cutoff is ``manual_compaction_cutoff`` on the COMMITTED thread
        (``_committed_messages``), closed first when it ends open -- a turn
        whose repair did not land leaves its question (or tool calls) last:
        ``_closing_messages`` closes it as ``_repair_alternation`` would, in
        the same write as the summary. The answer before the last question
        onward is kept. Nothing to compact (a single exchange, nothing new
        since the last manual compaction) is decided before the guard and
        again under it, before any model is loaded, and nothing is written.

        Under ``try_generation_guard`` (busy: ``EngineBusyException``):
        ``store.refuse_if_open()`` (a turn persists its answer only after it
        releases the guard, so the conversation's last row is read here),
        then a turn's order -- the brake's turn_start sample before the model
        is resolved, the chat model (which loads the child), the prefix-cache
        claim for this conversation, the memory window a turn opens
        (``begin_memory_window``: the brake sees a turn, a respawn of the
        start sample is accounted), the summary client and the middleware
        through ``_compaction_setup`` (``manual``), and the summary call,
        bounded by ``manual_summary_timeout_s``. A summary that fails or runs
        past the bound raises ``CompactionFailedException``: nothing is
        written. Then, in one task awaited through ``wait_shielded``
        (``_write_manual_compaction``): the checkpoint rewritten as the
        ``model`` node, the conversation's existence checked (deleted
        meanwhile: its thread is deleted again and
        ``ConversationNotFoundException``), the prefix cache reset like
        after an automatic compaction, the separator saved. A client that
        goes away meanwhile cannot leave the stores half-written; its
        cancellation is re-raised once they are.

        The end mirrors a turn's: on success or failure the memory window is
        closed and the turn_end sample taken (``_end_manual_compaction``,
        which records the failure itself if a cancellation cuts it short);
        a client gone before the write flags the child (``abandon_hook``),
        closes the window as abandoned and takes no end sample.
        """
        target = turn_target(llm)
        engine = target.engine
        run_config = {"configurable": {"thread_id": thread_id}}
        nothing = {"summarized": 0}
        messages = await self._committed_messages(run_config)
        # What the model's images cost and whether it sees them, read from its
        # files: the cutoff counts the images as the request would carry them.
        images = await run_in_threadpool(_turn_images, engine, llm)

        def cutoff_of(thread: list) -> Awaitable[int]:
            # May read an image's header: off the event loop.
            return run_in_threadpool(
                functools.partial(
                    manual_compaction_cutoff,
                    thread,
                    compaction_threshold,
                    pricer=images.pricer,
                    vision=images.vision,
                    single_image=images.single_image,
                )
            )

        if await cutoff_of(_closed_thread(messages)) <= 0:
            return nothing
        holder = GenerationHolder(HOLDER_COMPACT, _conversation_id_of(thread_id))
        async with target.try_guard(holder):
            # The loaded child may serve this compaction's weights under a
            # sibling id (a KB assistant and its base, #755): re-key it
            # first, like a turn, so the brake sample below is not skipped.
            _adopt_loaded_model(engine, llm)
            # A turn may have run while the guard was awaited.
            messages = _closed_thread(await self._committed_messages(run_config))
            await store.refuse_if_open()
            cutoff = await cutoff_of(messages)
            if cutoff <= 0:
                return nothing
            if _engine_overrides(engine, "brake_point"):
                await run_reset_shielded(
                    functools.partial(
                        engine.brake_point, POINT_TURN_START, llm_id=getattr(llm, "id", None)
                    )
                )
            memory_token = None
            abandon_hook = None
            try:
                sampling = resolve_sampling_defaults(llm, engine=engine)
                # Like a turn: a client gone during the load leaves at once,
                # and the load finishes in the background (#818).
                try:
                    model = await target.client(
                        build_chat_model,
                        holder,
                        temperature=params.temperature,
                        top_p=params.top_p,
                        max_tokens=params.max_tokens,
                        sampling=sampling,
                    )
                except ModelLoadCancelledException as exc:
                    # Only the shutdown stops a load whose request is still
                    # there: the engine is going away, not failing -- the
                    # neutral 409, never a 500, and nothing written.
                    raise EngineBusyException(trace=str(exc)) from exc
                abandon_hook = getattr(model, "abandon_hook", None)
                if _engine_overrides(engine, "claim_prefix"):
                    await run_reset_shielded(
                        functools.partial(engine.claim_prefix, f"conv:{thread_id}")
                    )
                if _engine_overrides(engine, "begin_memory_window"):
                    memory_token = await run_in_threadpool(engine.begin_memory_window)
                compaction = await self._compaction_setup(
                    target,
                    params=params,
                    sampling=sampling,
                    overhead=None,
                    compaction_threshold=compaction_threshold,
                    images=images,
                    manual=True,
                    attachments=attachments,
                )
                try:
                    update, facts = await asyncio.wait_for(
                        compaction.summarizer.asummarize_head(messages, cutoff),
                        timeout=manual_summary_timeout_s(
                            compaction.allocated_window, compaction.summary_max_tokens
                        ),
                    )
                except CompactionFailedException:
                    raise
                except Exception as exc:
                    # A transient failure, or the bound expired (the summary
                    # stream was cancelled: its child is flagged).
                    if isinstance(exc, asyncio.TimeoutError):
                        _flag_abandoned(abandon_hook)
                    raise CompactionFailedException(trace=type(exc).__name__) from exc
                event = {
                    "t": COMPACTION_EVENT,
                    "phase": "done",
                    "manual": True,
                    "reason": compaction_reason(
                        engine, compaction.working_window, compaction.allocated_window
                    ),
                    **facts,
                }
                write = asyncio.get_running_loop().create_task(
                    self._write_manual_compaction(
                        model, run_config, update, engine, store, event, thread_id
                    )
                )
                cancelled = await wait_shielded(write)
                failure = None if write.cancelled() else write.exception()
                if cancelled:
                    if failure is not None:
                        # Nobody is left to answer: this is the failure's only record.
                        _record_unanswered_failure(thread_id, failure)
                    raise asyncio.CancelledError()
                if failure is not None:
                    raise failure
            except Exception as exc:
                await self._end_manual_compaction(
                    engine, memory_token, compaction_threshold, thread_id, failure=exc
                )
                raise
            except BaseException:
                # The client went away (or the process is stopping) before the
                # write, or after it was finished: the turn is abandoned.
                _flag_abandoned(abandon_hook)
                _close_memory_window(
                    engine,
                    memory_token,
                    abandoned=True,
                    compaction_threshold=compaction_threshold,
                )
                raise
            await self._end_manual_compaction(engine, memory_token, compaction_threshold, thread_id)
        return event

    async def _write_manual_compaction(
        self,
        model,
        run_config: dict,
        update: list,
        engine: Any,
        store: CompactionStore,
        event: dict,
        thread_id: str,
    ) -> None:
        """The stores of a manual compaction, in order: the checkpoint (as
        the ``model`` node), the conversation's existence, the prefix-cache
        reset, the separator. A checkpoint that cannot be written changed
        nothing (``CompactionFailedException``); a conversation deleted
        while the summary ran has its thread deleted again -- its id may be
        reused -- and is ``ConversationNotFoundException``."""
        from langchain.agents import create_agent

        from src.agents.middleware import CompactionState

        # The compaction state schema, so the write also ends a pause.
        agent = create_agent(
            model, tools=[], checkpointer=self.checkpointer, state_schema=CompactionState
        )
        try:
            await agent.aupdate_state(
                run_config,
                {"messages": update, COMPACTION_PAUSE_KEY: None},
                as_node="model",
            )
        except Exception as exc:
            raise CompactionFailedException(
                message="The summarized history could not be saved; nothing was changed.",
                trace=type(exc).__name__,
            ) from exc
        if not await store.still_exists():
            await self.checkpointer.adelete_thread(thread_id)
            raise ConversationNotFoundException(thread_id)
        await reset_prefix_after_rewrite(engine)
        await store.save_separator(event)

    async def aappend_questions(self, thread_id: str, questions: list) -> None:
        """Append ``questions`` (``HumanMessage``s) at the end of the thread,
        as the ``model`` node, without running anything: the queued messages
        the settle puts back (``src.domains.conversations.queue``). A thread
        that does not exist yet is created. No model is built or called and
        the generation guard is not taken; the prefix cache needs no reset,
        since the history it holds is extended, never rewritten. A message
        whose id is already in the thread replaces it in place
        (``add_messages``), so writing the same questions again adds nothing.
        Raises when the checkpointer cannot write."""
        await self._write_thread_messages(thread_id, list(questions))

    async def aclose_paused_turn(
        self, thread_id: str, asked_ids: frozenset, refusal: str, answer: str
    ) -> bool:
        """Close the step a paused turn left open, as the ``model`` node,
        without running anything (the settle of a card, #902): one error
        result per unanswered call -- ``refusal`` for the asked ones
        (``asked_ids``, the ids as ``tool_approvals`` records them,
        ``recorded_id``), ``NOT_RUN_TOOL_RESULT`` for the others -- then
        ``answer``. Decided on the COMMITTED thread, whose pending step the
        new checkpoint leaves behind with its interrupt. Only a thread whose
        last AI message has unanswered calls is written; returns whether one
        was. Raises when the checkpointer cannot write."""
        from langchain_core.messages import AIMessage, ToolMessage

        from src.agents.permissions import recorded_id

        committed = await self._committed_messages({"configurable": {"thread_id": thread_id}})
        caller = next(
            (
                i
                for i in range(len(committed) - 1, -1, -1)
                if committed[i].type == "ai" and getattr(committed[i], "tool_calls", None)
            ),
            None,
        )
        if caller is None or any(m.type in ("ai", "human") for m in committed[caller + 1 :]):
            return False
        answered = {getattr(m, "tool_call_id", None) for m in committed[caller + 1 :]}
        closing = [
            ToolMessage(
                content=(
                    refusal if recorded_id(call.get("id")) in asked_ids else NOT_RUN_TOOL_RESULT
                ),
                tool_call_id=call.get("id"),
                name=call.get("name"),
                status="error",
            )
            for call in committed[caller].tool_calls
            if call.get("id") not in answered
        ]
        await self._write_thread_messages(thread_id, [*closing, AIMessage(content=answer)])
        return True

    async def ahas_open_step(self, thread_id: str) -> bool:
        """Whether the committed thread ends with an AI message whose tool
        calls are not all answered: the step a paused turn waits on."""
        committed = await self._committed_messages({"configurable": {"thread_id": thread_id}})
        for index in range(len(committed) - 1, -1, -1):
            message = committed[index]
            if message.type == "human":
                return False
            if message.type == "ai":
                calls = {c.get("id") for c in getattr(message, "tool_calls", None) or []}
                answered = {getattr(m, "tool_call_id", None) for m in committed[index + 1 :]}
                return bool(calls - answered)
        return False

    async def aremove_questions(self, thread_id: str, ids: list) -> None:
        """Remove the messages ``ids`` from the thread (``RemoveMessage``), as
        the ``model`` node, without running anything: a settle whose rows
        could not be written takes back the questions it appended. Raises
        when the checkpointer cannot write."""
        from langchain_core.messages import RemoveMessage

        await self._write_thread_messages(thread_id, [RemoveMessage(id=i) for i in ids])

    async def _write_thread_messages(self, thread_id: str, messages: list) -> None:
        from langchain.agents import create_agent

        from src.agents.middleware import CompactionState, UnusedChatModel

        # The compaction state schema, as a turn's agent has it, so the
        # write keeps the compaction pause the thread may hold.
        agent = create_agent(
            UnusedChatModel(),
            tools=[],
            checkpointer=self.checkpointer,
            state_schema=CompactionState,
        )
        await agent.aupdate_state(
            {"configurable": {"thread_id": thread_id}},
            {"messages": messages},
            as_node="model",
        )

    @staticmethod
    async def _end_manual_compaction(
        engine: Any,
        memory_token: Any,
        compaction_threshold: int,
        thread_id: str,
        *,
        failure: Optional[BaseException] = None,
    ) -> None:
        """The end of a manual compaction that was not abandoned, as a
        turn's: the memory window closed, then the brake's turn_end sample
        (shielded). A cancellation that arrives meanwhile is re-raised once
        they are done; the ``failure`` in flight, which nobody will then
        answer, is recorded first."""
        try:
            if memory_token is not None:
                await run_in_threadpool(
                    _close_memory_window,
                    engine,
                    memory_token,
                    abandoned=False,
                    compaction_threshold=compaction_threshold,
                )
            if _engine_overrides(engine, "brake_point"):
                await run_reset_shielded(functools.partial(engine.brake_point, POINT_TURN_END))
        except asyncio.CancelledError:
            if failure is not None:
                _record_unanswered_failure(thread_id, failure)
            raise

    async def aremove_turn(self, thread_id: str, turn_id: str) -> int:
        """Remove a turn from the thread: its question -- the ``HumanMessage``
        whose id is ``turn_id`` (``astream_text``) -- and every message after
        it; returns how many messages were removed. The messages that
        slipped into the turn's answer at its tool boundaries (#798) come
        before its answer and go with it.

        Found by identity on the COMMITTED checkpoint (read as
        ``_committed_messages`` reads it), never by position: a question that never entered the thread (its turn
        was stopped while it waited for the generation lock or loaded the
        model) is 0 and no write at all -- removing "from the last question"
        would remove the exchange before it. Otherwise one ``aupdate_state``
        as the ``model`` node, a ``RemoveMessage`` per id (``add_messages``
        removes by id), like the turn's own surgical writes
        (``_repair_alternation``), on a graph of the compaction state schema
        built for the write (its model is never called), bounded by
        ``RETRACT_WRITE_TIMEOUT_S`` (past it: ``DatabaseException``). A
        question followed by another one -- a user message after an answer
        of the turn (``_later_question``) -- is refused before anything is
        written (``not_last_turn_conflict``). A summary never holds the
        question: the cutoff never passes the current question and never
        lands on it (``compaction_cutoff``, rules 2 and 3), so the thread
        still starts with the summary and the answer before the question. A
        compaction pause anchored on a removed message
        (``COMPACTION_PAUSE_KEY``) is cleared in the same write: the next
        turn tries the compaction again. Every other state value is left as
        it is. The thread's older checkpoints still hold the removed
        messages: the caller deletes them once its section is over
        (``aforget_older_checkpoints``).

        Not under the generation lock: the caller holds the conversation
        alone (``ConversationTurns.exclusive``), and a turn of another
        conversation never reads this thread. The engine's prefix cache, when
        it is this conversation's, is only marked stale (``forget_prefix``):
        the next claim resets it, under the lock.
        """
        return await self._truncate_committed(
            thread_id,
            turn_id,
            refuse_later_questions=True,
            pending=None,
            failure="the message was not taken back",
        )

    async def atruncate_thread(
        self, thread_id: str, anchor_id: str, *, pending: Optional[dict], failure: str
    ) -> int:
        """Truncate the thread from the question ``anchor_id`` (an edit, a
        regenerate): the ``HumanMessage`` of that id and every message after
        it leave, later questions included -- the one difference with
        ``aremove_turn``, whose guard protects the take-back of the last
        exchange only. ``pending`` (``PENDING_TRUNCATION_KEY``) is written in
        the same checkpoint: the caller writes the table next and clears it
        then (``aclear_pending_truncation``); a failure between the two
        leaves the key for the next gesture or turn to finish the table
        truncation. ``failure`` is what the gesture did not do, said in the
        error of a write past its bound ("the message was not edited").
        Everything else is ``aremove_turn``: found by identity on the
        committed checkpoint (0 and no write at all when the question never
        reached the thread -- the caller then truncates the table alone, and
        no key is needed: that one write is atomic), the compaction pause
        cleared when its anchor leaves, the write bounded, the prefix cache
        marked stale."""
        return await self._truncate_committed(
            thread_id,
            anchor_id,
            refuse_later_questions=False,
            pending=pending,
            failure=failure,
        )

    async def _thread_messages(self, thread_id: str) -> list:
        """The messages of the thread as they were last committed."""
        if self.checkpointer is None:
            return []
        found = await self.checkpointer.aget_tuple({"configurable": {"thread_id": thread_id}})
        values = (found.checkpoint or {}).get("channel_values") or {} if found else {}
        return list(values.get("messages") or [])

    async def _truncate_committed(
        self,
        thread_id: str,
        anchor_id: str,
        *,
        refuse_later_questions: bool,
        pending: Optional[dict],
        failure: str,
    ) -> int:
        if self.checkpointer is None:
            return 0
        from langchain.agents import create_agent
        from langchain_core.messages import RemoveMessage

        from src.agents.middleware import CompactionState

        run_config = {"configurable": {"thread_id": thread_id}}
        checkpoint = await self.checkpointer.aget_tuple(run_config)
        values = ((checkpoint.checkpoint or {}).get("channel_values") or {}) if checkpoint else {}
        messages = list(values.get("messages") or [])
        start = next(
            (
                index
                for index, message in enumerate(messages)
                if getattr(message, "type", None) == "human"
                and getattr(message, "id", None) == anchor_id
            ),
            None,
        )
        if start is None:
            return 0
        removed = messages[start:]
        if refuse_later_questions and _later_question(removed):
            raise not_last_turn_conflict()
        update: dict = {"messages": [RemoveMessage(id=message.id) for message in removed]}
        if values.get(COMPACTION_PAUSE_KEY) in {message.id for message in removed}:
            update[COMPACTION_PAUSE_KEY] = None
        if pending is not None:
            # Before the write: a reader never finds the cache clean while
            # the key is committed.
            _NO_PENDING_TRUNCATION.discard(thread_id)
            update[PENDING_TRUNCATION_KEY] = pending
        agent = create_agent(
            _thread_editor_model_class()(),
            tools=[],
            checkpointer=self.checkpointer,
            state_schema=CompactionState,
        )
        try:
            await asyncio.wait_for(
                agent.aupdate_state(run_config, update, as_node="model"),
                timeout=RETRACT_WRITE_TIMEOUT_S,
            )
        except asyncio.TimeoutError as exc:
            raise DatabaseException(
                f"The conversation's history could not be updated in time; {failure}.",
                trace=f"thread write past {RETRACT_WRITE_TIMEOUT_S:g} s",
            ) from exc
        engine = config.LLM_Engine
        if _engine_overrides(engine, "forget_prefix"):
            engine.forget_prefix(f"conv:{thread_id}")
        return len(removed)

    async def apending_truncation(
        self, thread_id: str, *, cache_clean: bool = False
    ) -> Optional[dict]:
        """The thread's pending truncation (``PENDING_TRUNCATION_KEY``), read
        on the committed checkpoint, or None: no key, or no checkpointer.

        A thread known clean (``_NO_PENDING_TRUNCATION``) is answered without
        reading anything. ``cache_clean`` records a clean read there -- only
        for a caller that holds the conversation alone (a gesture's entry, a
        turn's start), where no truncation can be writing the key alongside
        the read; the message fetch, which can run alongside a gesture,
        never records. On the PostgreSQL saver the key is read alone
        (``checkpoint.read_channel_value``): ``aget_tuple`` would deserialize
        the whole message list on the event loop for one small key. The
        in-memory saver of the tests keeps the ``aget_tuple`` read."""
        if self.checkpointer is None:
            return None
        if thread_id in _NO_PENDING_TRUNCATION:
            return None
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        if isinstance(self.checkpointer, AsyncPostgresSaver):
            from src.agents.checkpoint import read_channel_value

            pending = await read_channel_value(self.checkpointer, thread_id, PENDING_TRUNCATION_KEY)
        else:
            checkpoint = await self.checkpointer.aget_tuple(
                {"configurable": {"thread_id": thread_id}}
            )
            values = (
                ((checkpoint.checkpoint or {}).get("channel_values") or {}) if checkpoint else {}
            )
            pending = values.get(PENDING_TRUNCATION_KEY)
        if pending is None and cache_clean:
            _NO_PENDING_TRUNCATION.add(thread_id)
        return pending

    async def aclear_pending_truncation(
        self, thread_id: str, *, timeout: Optional[float] = None
    ) -> None:
        """Clear the thread's pending truncation, once the table side of the
        truncation (an edit's, a regenerate's) is committed (or found already
        done). Bounded (``timeout``; default ``PENDING_CLEAR_TIMEOUT_S``, the
        short bound of the repair inside a gesture's exclusive section, whose
        budget stays under ``turns.SECTION_WAIT_S``; the clear after a
        truncation's commit, out of the section, passes
        ``PENDING_CLEAR_SETTLED_TIMEOUT_S``); a failure
        raises -- the caller tolerates it, the key is cleared at the next
        gesture or turn (``_settle_pending_truncation``).

        On the PostgreSQL saver the key's stored versions are overwritten in
        place (``checkpoint.overwrite_channel_value``): the clear runs
        outside the conversation's exclusive section, where a compaction can
        write the thread alongside it, and a clear through ``aupdate_state``
        -- read then write, two lock acquisitions -- would make its own
        checkpoint the latest and lose the compaction's. The in-memory saver
        of the tests keeps the ``aupdate_state`` write (its callers hold the
        conversation; the race needs the real app's writers)."""
        if self.checkpointer is None:
            return
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        if isinstance(self.checkpointer, AsyncPostgresSaver):
            from src.agents.checkpoint import overwrite_channel_value

            await asyncio.wait_for(
                overwrite_channel_value(self.checkpointer, thread_id, PENDING_TRUNCATION_KEY, None),
                timeout=timeout if timeout is not None else PENDING_CLEAR_TIMEOUT_S,
            )
            _NO_PENDING_TRUNCATION.add(thread_id)
            return
        from langchain.agents import create_agent

        from src.agents.middleware import CompactionState

        agent = create_agent(
            _thread_editor_model_class()(),
            tools=[],
            checkpointer=self.checkpointer,
            state_schema=CompactionState,
        )
        await asyncio.wait_for(
            agent.aupdate_state(
                {"configurable": {"thread_id": thread_id}},
                {PENDING_TRUNCATION_KEY: None},
                as_node="model",
            ),
            timeout=timeout if timeout is not None else PENDING_CLEAR_TIMEOUT_S,
        )
        _NO_PENDING_TRUNCATION.add(thread_id)

    async def aforget_older_checkpoints(self, thread_id: str) -> None:
        """Delete every checkpoint of the thread but its latest
        (``keep_latest_checkpoint``), after a take-back or a regenerate
        removed messages from it (``aremove_turn``): each older one still
        holds them, and nothing ever reads them again.

        Called once the caller's exclusive section is over, so the work
        waiting for the section never waits for it: a turn that starts
        meanwhile is safe, since each batch of the deletion runs in one
        transaction under the saver's lock and keeps whatever checkpoint is
        the latest then. Bounded by ``HISTORY_PRUNE_TIMEOUT_S``; a failure or
        a timeout is one WARNING and never fails the take-back or the
        regenerate, whose write is done: the older checkpoints not yet
        deleted then stay until the next turn that ends normally prunes them
        (``src.domains.conversations.checkpoint_prunes``), or the
        conversation is deleted."""
        if self.checkpointer is None:
            return
        try:
            deleted = await asyncio.wait_for(
                keep_latest_checkpoint(self.checkpointer, thread_id),
                timeout=HISTORY_PRUNE_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"Thread {thread_id}: deleting the older checkpoints timed out after "
                f"{HISTORY_PRUNE_TIMEOUT_S:g} s; those left keep the removed messages "
                f"until the next turn or the conversation is deleted"
            )
            return
        except Exception:
            logger.warning(
                f"Thread {thread_id}: deleting the older checkpoints failed; those left keep "
                f"the removed messages until the next turn or the conversation is deleted",
                exc_info=True,
            )
            return
        if deleted:
            logger.info(
                f"Thread {thread_id}: older checkpoints deleted: "
                + ", ".join(f"{table}={rows}" for table, rows in deleted.items())
            )

    async def athread_questions(self, thread_id: str) -> list[ThreadQuestion]:
        """The thread's questions on the COMMITTED checkpoint, in order (a
        summary is not one): each one's id, its text parts joined and its
        number of image parts -- what the model received.

        A regenerate tells from them whether, and where, the question it
        rewrites reached the thread (``src.domains.conversations.regenerate``)
        before it removes it by id (``aremove_turn``)."""
        if self.checkpointer is None:
            return []
        messages = await self._committed_messages({"configurable": {"thread_id": thread_id}})
        questions = []
        for message in messages:
            if getattr(message, "type", None) != "human" or is_previous_summary(message):
                continue
            content = message.content
            if isinstance(content, str):
                text, images = content, 0
            else:
                parts = [part for part in content if isinstance(part, dict)]
                text = " ".join(
                    part.get("text") or "" for part in parts if part.get("type") == "text"
                )
                images = sum(1 for part in parts if part.get("type") == "image_url")
            questions.append(ThreadQuestion(id=message.id, text=text, image_count=images))
        return questions

    async def acontext_usage(
        self,
        *,
        llm,
        thread_id: str,
        system_prompt: str,
        tools: list,
        compaction_threshold: int,
    ) -> dict:
        """What the conversation's NEXT request would carry, by category,
        against the window it works with (``/context``, #608).

        Read only: no lock, no model load, no write. ``used`` is
        ``project_next_request`` over the COMMITTED thread with ``system_prompt``
        and ``tools`` as O -- the counting the compaction and the amber
        warning use, in real tokens, weighed once on the whole set and then
        split: the system prompt and the tool schemas share O's weight in
        proportion to their estimates, and the previous summary is never
        inside the messages.

        ``W`` is the working window (``_compaction_windows``: the allocated
        window folded with the memory ceiling) when this conversation's
        model is the loaded one, else the model's trained window; ``T =
        trigger_tokens(W, compaction_threshold)``. ``free = max(0, T - used)``
        and the auto-compaction reserve ``max(0, W - max(T, used))``, so the
        blocks add up to ``W`` while ``used <= W`` (``over_window`` past it).
        Unknown ``W``: both are 0. ``reduced_by_memory`` says the machine's
        memory bounds the loaded child's window (``compaction_reason``);
        ``cut_by_estimate`` says the CUDA or CPU engine cut it below the
        trained window by its conservative sliding-window estimate of the
        model's memory needs (``spawn_cut_by_estimate``), memory not binding;
        ``reduced_by_brake`` says the memory brake's cap put the allocated
        window under the one sized at spawn, neither of the others applying.

        The loaded child is read ONCE: its handle is taken, checked to serve
        this conversation's model (``loaded_child_serves``: by its id, or by
        this conversation's weights when the child is keyed to a sibling row
        on the same artifact, #755 -- the window belongs to the artifact, and
        this gauge runs outside the generation lock, so it never re-keys)
        and to still be the engine's handle after that check, and the
        allocated window, the memory bound and the memory budget all come
        from that one snapshot -- a model swapped meanwhile never lends its
        window to this one.
        """
        engine = turn_target(llm).engine
        messages = await self._committed_messages({"configurable": {"thread_id": thread_id}})
        trained = trained_context_window(llm)
        handle = getattr(engine, "_model", None)
        probe = getattr(engine, "loaded_child_serves", None)
        loaded = (
            isinstance(handle, dict)
            and callable(probe)
            and bool(probe(getattr(llm, "id", None), getattr(llm, "link", None)))
            and getattr(engine, "_model", None) is handle
        )
        allocated, working, reduced, estimated, braked = None, None, False, False, False
        if loaded:
            budget = await run_in_threadpool(MemoryBudget.from_engine, engine, handle)
            allocated, working = self._fold_windows(
                _positive_window(handle.get("context_tokens")), budget
            )
            bound = (
                _positive_window(handle.get("memory_bound_tokens"))
                if allocated is not None
                else None
            )
            reduced = _compaction_reason_of(bound, working, allocated) == COMPACTION_REASON_MEMORY
            # Cut by Erudi's conservative sliding-window estimate, apart from
            # memory (``memory_bound_tokens`` stays the brake's criterion):
            # the note shows only when memory is not what bounds the window.
            estimated = (
                bool(handle.get("spawn_cut_by_estimate")) and allocated is not None and not reduced
            )
            # The brake's cap put the window under the one Erudi sized at
            # spawn (``static_window_tokens``, stamped by the llama.cpp
            # engines; MLX stamps none): explained when neither memory nor
            # the estimate is the note.
            sized = _positive_window(handle.get("static_window_tokens"))
            braked = (
                allocated is not None
                and sized is not None
                and allocated < sized
                and not reduced
                and not estimated
            )
        window = working if _known_window(working) else trained
        overhead = request_overhead(system_prompt, None, "", tools)
        # The images at what this conversation's model costs them, read from
        # its files (no model load): a cost stored under another model is
        # recomputed by this one's formula.
        images = await run_in_threadpool(_turn_images, engine, llm)
        # May read an image's header (a message sent before costs were
        # stored): off the event loop.
        projection = await run_in_threadpool(
            functools.partial(
                project_next_request,
                messages,
                window,
                overhead=overhead,
                allocated_window=allocated,
                compaction_threshold=compaction_threshold,
                pricer=images.pricer,
                vision=images.vision,
                single_image=images.single_image,
            )
        )
        system_tokens = overhead_tokens(
            RequestOverhead(
                fixed_est=request_overhead(system_prompt).fixed_est,
                fixed_text=overhead.fixed_text,
            ),
            projection.ratio,
            dense=COUNTER_DENSE_TOKENS,
            weight_floor=COUNTER_WEIGHT_FLOOR,
        )
        used = projection.conversation_tokens
        free = buffer = 0
        if _known_window(window):
            trigger = trigger_tokens(window, compaction_threshold)
            free = max(0, trigger - used)
            buffer = max(0, window - max(trigger, used))
        return {
            "categories": {
                "system_prompt": system_tokens,
                "tools": projection.overhead_tokens - system_tokens,
                "messages": projection.message_tokens,
                "summary": projection.summary_tokens,
                "free": free,
                "autocompaction_buffer": buffer,
            },
            "window": {
                "working": window,
                "allocated": allocated,
                "trained": trained,
                "reduced_by_memory": reduced,
                "cut_by_estimate": estimated,
                "reduced_by_brake": braked,
                "model_loaded": loaded,
            },
            "over_window": _known_window(window) and used > window,
        }

    async def _compaction_setup(
        self,
        target,
        *,
        params: GenParams,
        sampling: Any,
        overhead: Optional[RequestOverhead],
        compaction_threshold: int,
        images: "_TurnImages",
        manual: bool = False,
        mid_turn: Optional[MidTurnSource] = None,
        slipped: Optional[TurnSlipped] = None,
        attachments: str = "",
    ) -> _CompactionSetup:
        """What a compacting turn -- or ``/compact`` (``manual``) -- runs its
        compaction with on ``target`` (``turn_target``), built once the child
        is up (the turn's chat model was built first). ``images`` says what the model's images cost and
        whether it sees them (``_turn_images``).

        Memory accounting for the compaction ceiling and the amber warning:
        the handle carries the loaded artifact and its measured base; file
        I/O and hardware probes -> threadpool. ``from_engine`` never raises;
        an unaccountable model just carries None facts.

        The compaction summary ALWAYS runs at effort "none" (1.1.2):
        summarizing is machine work, and a reasoning model would spend the
        call deliberating about it instead of writing it. Same child, same
        everything else -- only the reasoning field and the length differ,
        so the second client costs a cached handle lookup. Its length is
        BOUNDED to ``summary_cap(W)``, with no automatic output budget (which
        would hand it the whole window) and no preflight retry (a smaller
        cap would silently truncate the summary; a rejection takes the
        summarizer's size path instead): the keep arithmetic reserves exactly
        that much for it. No known window: today's budget. ``mid_turn`` and
        ``slipped`` are a conversation turn's messages sent while it answers
        (``_build_middleware``).
        """
        budget = await run_in_threadpool(MemoryBudget.from_engine, target.engine)
        allocated_window, working_window = self._compaction_windows(budget, target.engine)
        known = _known_window(working_window)
        summary_max_tokens = summary_cap(working_window) if known else params.max_tokens
        summary_model = await target.second_client(
            build_chat_model,
            temperature=params.temperature,
            top_p=params.top_p,
            max_tokens=summary_max_tokens,
            sampling=sampling,
            effort_plan=NO_REASONING_PLAN,
            auto_output_budget=not known,
            preflight_retry=False,
        )
        middleware = self._build_middleware(
            summary_model,
            budget,
            overhead=overhead,
            compaction_threshold=compaction_threshold,
            manual=manual,
            pricer=images.pricer,
            vision=images.vision,
            single_image=images.single_image,
            mid_turn=mid_turn,
            slipped=slipped,
            attachments=attachments,
            engine=target.engine,
        )
        return _CompactionSetup(
            budget=budget,
            allocated_window=allocated_window,
            working_window=working_window,
            summary_max_tokens=summary_max_tokens,
            middleware=middleware,
        )

    def _build_middleware(
        self,
        model,
        memory_budget=None,
        *,
        overhead: Optional[RequestOverhead] = None,
        compaction_threshold: int,
        manual: bool = False,
        pricer: Optional[ImagePricer] = None,
        vision: bool = True,
        single_image: bool = False,
        mid_turn: Optional[MidTurnSource] = None,
        slipped: Optional[TurnSlipped] = None,
        attachments: str = "",
        engine: Any = None,
    ):
        """Auto-summarization using the SAME model, on token pressure.

        Runs per turn, after the child spawned, so the allocated window
        (``effective_context_tokens``) and the memory accounting are fresh for
        THIS model on THIS machine. The middleware rewrites the checkpointer
        state (drops old turns, inserts a summary) so the agent's context stays
        bounded; the Message table is untouched, so the UI still shows the full
        conversation.

        ``model`` here is the summary client -- the same child served by a
        second ``ChatOpenAI`` pinned to ``reasoning_effort="none"`` (1.1.2), so
        the summary is written rather than deliberated about, and capped at
        ``summary_cap(W)`` tokens.

        With a known working window the middleware triggers on token pressure
        alone (``trigger_tokens(W, compaction_threshold)``: the conversation's
        share of the window, #607), keeps a TOKEN budget (``compaction_cutoff``)
        and reads up to ``summarize_trim_budget`` tokens of history; without one it
        falls back to the message pair -- it triggers at
        ``SUMMARY_TRIGGER_MESSAGES`` messages and keeps the last
        ``SUMMARY_KEEP_MESSAGES`` -- with a 4000-token read budget.
        Every count -- trigger, cutoff, the summarizer's bound -- goes through ONE
        counter in real tokens (``real_token_count``), and ``overhead`` (the
        request's system prompt, tool schemas and KB additions) enters the
        trigger and the keep. Each image costs what ``pricer`` (the loaded
        model's) gives it, and one the request does not carry -- all but the
        last when the model reads one image per request (``single_image``),
        every image when ``vision`` is False -- counts as its marker; the
        summary reads the images of the part it absorbs on the same terms
        (``_acreate_summary``). ``manual`` builds the ``/compact`` variant
        (``acompact``): the caller picks the cutoff, and a summary that
        cannot be written fails instead of degrading. ``mid_turn`` is where
        the messages sent while a conversation turn answers come from, taken
        in at its tool boundaries, and ``slipped`` the turn's registry of
        the ones that slipped in (``src.agents.mid_turn``). ``attachments``
        is what the message of a summary says of the files attached to the
        conversation. ``engine`` is the turn's (``turn_target``); this
        computer's when None.
        """
        from src.agents.middleware import _StripStaleToolResults

        engine = engine if engine is not None else config.LLM_Engine
        allocated_window, working_window = self._compaction_windows(memory_budget, engine)
        keep = (
            ("tokens", keep_token_budget(working_window, compaction_threshold))
            if _known_window(working_window)
            else ("messages", SUMMARY_KEEP_MESSAGES)
        )
        return [
            _StripStaleToolResults(),
            _summarization_middleware_class()(
                model=model,
                trigger=summarization_triggers(working_window, compaction_threshold),
                keep=keep,
                summary_prompt=SUMMARY_PROMPT,
                trim_tokens_to_summarize=summarize_trim_budget(
                    working_window, allocated_window, compaction_threshold
                ),
                working_window=working_window,
                compaction_threshold=compaction_threshold,
                allocated_window=allocated_window,
                overhead=overhead,
                engine=engine,
                manual=manual,
                pricer=pricer,
                vision=vision,
                single_image=single_image,
                mid_turn=mid_turn,
                slipped=slipped,
                attachments=attachments,
            ),
        ]

    @staticmethod
    def _compaction_windows(
        memory_budget=None, engine: Any = None
    ) -> tuple[Optional[int], Optional[int]]:
        """``(allocated window, working window)`` for this turn's compaction.

        The allocated window is the loaded child's (``effective_context_tokens``);
        the working window folds it with the memory ceiling into the ONE
        canonical value the memory consumers share (``_fold_windows``).
        """
        engine = engine if engine is not None else config.LLM_Engine
        window_probe = getattr(engine, "effective_context_tokens", None)
        effective_window = window_probe() if callable(window_probe) else None
        return AgentRunner._fold_windows(effective_window, memory_budget)

    @staticmethod
    def _fold_windows(
        effective_window: Optional[int], memory_budget=None
    ) -> tuple[Optional[int], Optional[int]]:
        """``(allocated window, working window)`` from an allocated window and
        a memory budget (``None``: no memory ceiling)."""
        memory_token_ceiling = (
            memory_budget.tokens_at_ceiling() if memory_budget is not None else None
        )
        # Compact-ASAP safety net: a non-positive ceiling means the child's
        # fixed part alone already fills the memory budget. Clamp it up to 1 so
        # the working window is 1 and compaction fires as early as it can --
        # replacing N messages with one summary shrinks the live KV, which is
        # exactly what relieves such a machine. This clamp is DELIBERATELY only
        # on the compaction path: the output budget (working_context_tokens,
        # which does NOT clamp) keeps sizing from the allocated window in this
        # corner.
        if memory_token_ceiling is not None:
            memory_token_ceiling = max(1, memory_token_ceiling)
        # Fold the allocated window and the memory ceiling into the ONE
        # canonical working window (the memory consumer's value); the raw
        # allocated window stays with the time/bound consumers elsewhere.
        return effective_window, canonical_working_window(effective_window, memory_token_ceiling)

    async def _project_next_request(
        self,
        agent,
        run_config,
        working_window: int,
        *,
        overhead: Optional[RequestOverhead] = None,
        allocated_window: Optional[int] = None,
        compaction_threshold: int,
        images: Optional[_TurnImages] = None,
    ) -> Optional[tuple[int, int]]:
        """``(projected_tokens, conversation_tokens)`` of the NEXT request
        (``project_next_request`` over the post-turn thread state, its images
        at what the turn's model costs them, ``images``), or ``None`` on an
        empty thread.

        The summarization middleware runs in ``before_model``, so the growth
        of THIS turn is compacted on the NEXT turn -- judging the warning on
        the current size would flag every conversation for exactly one turn
        and then flicker off once compaction ran. Instead the post-turn thread
        state is projected the way the NEXT request will see it. The
        projection does not check whether the trigger fires: between the keep
        budget (about ``0.4 W``) and the trigger ``T`` (``trigger_tokens(W,
        compaction_threshold)``) it projects a compaction the next request
        will not run yet. Up to an 85 % threshold that request is then under
        ``T``, below the warning's 85 %, so the projection can warn up to one
        turn early, never late. At 90 % a next request between 85 % and ``T``
        is not compacted yet, and the projection still counts the compaction
        the threshold will run: the warning speaks of what compaction cannot
        save, never of growth the user's threshold allows.
        ``conversation_tokens`` is ``O + count(all)``, the request before any
        compaction.
        """
        state = await agent.aget_state(run_config)
        messages = (state.values or {}).get("messages", []) if state else []
        if not messages:
            return None
        # May read an image's header (a message sent before costs were
        # stored): off the event loop.
        projection = await run_in_threadpool(
            functools.partial(
                project_next_request,
                messages,
                working_window,
                overhead=overhead,
                allocated_window=allocated_window,
                compaction_threshold=compaction_threshold,
                pricer=images.pricer if images is not None else None,
                vision=images.vision if images is not None else True,
                single_image=images.single_image if images is not None else False,
            )
        )
        return projection.projected_tokens, projection.conversation_tokens

    async def _memory_warning_event(
        self,
        agent,
        run_config,
        budget,
        working_window: Optional[int] = None,
        *,
        overhead: Optional[RequestOverhead] = None,
        allocated_window: Optional[int] = None,
        engine: Any = None,
        compaction_threshold: int,
        images: Optional[_TurnImages] = None,
    ) -> Optional[dict]:
        """The ``memory_warning`` event for this turn, or ``None``.

        Warn ONLY IF memory is what limits this conversation AND compaction
        cannot save it. Memory limits it when the engine bounded the loaded
        child's window by memory (``engine.memory_bound_tokens()`` is set: the
        memory ceiling is the binding side of ``W = min(model window, memory
        ceiling)``); when the model's own window binds, memory is not the
        limiting factor and no memory warning applies, however full the budget
        is in bytes. Compaction cannot save it when even the projected NEXT
        request (``_project_next_request``: after a compaction to the kept
        budget, when one would happen) reaches ``MEMORY_WARNING_FRACTION`` of
        the working window ``W`` -- the compaction path's window, whose memory
        ceiling is clamped to 1, so a model that alone fills the budget (a
        ceiling at or below zero: ``W`` is 1) warns from the first turn; any
        other memory-bound model warns once the projection reaches 85 % of
        its ceiling. The payload is ``reason: "bound"`` and the one number the
        copy quotes, ``footprint_bytes``: the loaded model and the projected
        conversation together (``MemoryBudget.footprint_bytes``); no number to
        quote, no event. The projection's numbers go to the log. Evaluated
        only when the memory brake has no notice for this turn (a brake
        notice takes precedence, see the turn's end). Advisory only: a
        failure here is logged and never sinks the turn.
        """
        try:
            if _memory_bound_of(engine) is None or not _known_window(working_window):
                return None
            projection = await self._project_next_request(
                agent,
                run_config,
                working_window,
                overhead=overhead,
                allocated_window=allocated_window,
                compaction_threshold=compaction_threshold,
                images=images,
            )
            if projection is None:
                return None
            projected_tokens, conversation_tokens = projection
            if projected_tokens < MEMORY_WARNING_FRACTION * working_window:
                return None
            # What the warning copy quotes: the conversation AND its loaded
            # model together (the two things the user can act on). On
            # llama.cpp, where nothing is accounted per token, the child's
            # whole allocation at load (KV for the window, compute, weights).
            footprint = budget.footprint_bytes(projected_tokens)
            if footprint is None:
                footprint = _bound_footprint_of(engine)
            if footprint is None:
                return None
            logger.warning(
                f"Memory-bound conversation over 85 % of the working window even after "
                f"a projected compaction: projected_tokens={projected_tokens}, "
                f"working_window={working_window}, "
                f"conversation_tokens={conversation_tokens}"
            )
            return {"t": "memory_warning", "reason": "bound", "footprint_bytes": footprint}
        except Exception:
            # Advisory signal: losing it costs one warning, never the answer.
            logger.exception("Memory warning evaluation failed; skipping the warning")
            return None

    async def _pending_approval(
        self, agent, run_config, permissions: Optional[TurnPermissions]
    ) -> Optional[dict]:
        """The card a paused turn waits on (the permission step's interrupt
        value), or None when the turn did not pause. Read from the graph
        that just ran, in the same process, so its permission node is the
        one that raised the interrupt; a later start finds pending cards from
        ``tool_approvals`` instead, never from here."""
        if permissions is None or "configurable" not in run_config:
            return None
        state = await agent.aget_state(run_config)
        for pending in getattr(state, "interrupts", None) or ():
            value = getattr(pending, "value", None)
            if isinstance(value, dict) and value.get("approval_id"):
                return dict(value)
        return None

    async def _close_interrupted_turn(
        self,
        agent,
        run_config,
        streamed_text: str,
        slipped: Optional[TurnSlipped] = None,
        *,
        cut: bool = False,
    ) -> bool:
        """Close an interrupted turn in the thread state, shielded;
        returns whether a native cancellation arrived meanwhile.

        Runs while a cancellation or a ``GeneratorExit`` is in flight, inside
        the generation guard: the write runs in its own task, awaited through
        ``wait_shielded`` (the pattern of the prefix-cache reset), so the
        cancellation that triggered it cannot cut it short. The caller
        re-raises its own exit afterwards (and a cancellation absorbed here);
        a failed or timed-out write is one WARNING inside
        ``_write_interrupted_turn`` and never replaces that exit.
        """
        task = asyncio.get_running_loop().create_task(
            self._write_interrupted_turn(agent, run_config, streamed_text, slipped, cut=cut)
        )
        return await wait_shielded(task)

    async def _write_interrupted_turn(
        self,
        agent,
        run_config,
        streamed_text: str,
        slipped: Optional[TurnSlipped] = None,
        *,
        cut: bool = False,
    ) -> None:
        """``_append_closure``, bounded by ``INTERRUPTED_WRITE_TIMEOUT_S``."""
        try:
            await asyncio.wait_for(
                self._append_closure(agent, run_config, streamed_text, slipped, cut=cut),
                timeout=INTERRUPTED_WRITE_TIMEOUT_S,
            )
        except asyncio.TimeoutError:
            # Degraded, one record: the thread may end with the turn's
            # question unanswered; the turn itself is released.
            logger.warning(
                f"Closing an interrupted turn in the thread state timed out after "
                f"{INTERRUPTED_WRITE_TIMEOUT_S:.0f} s; its question may stay unanswered"
            )
        except Exception:
            # The exit in flight is what propagates; this record says the
            # thread may now end with the turn's question unanswered.
            logger.warning("Closing an interrupted turn in the thread state failed", exc_info=True)

    async def _committed_messages(self, run_config) -> list:
        """The thread's messages as COMMITTED in its latest checkpoint.

        Not ``agent.aget_state``: it also applies the PENDING writes of the
        interrupted step (a model node that finished while nobody read its
        stream leaves its answer there), which the next turn's input discards
        -- deciding on them would skip a closure the history needs. And not
        ``aget_state`` at an explicit checkpoint id either: it applies that
        checkpoint's pending writes the same way. ``aupdate_state`` builds on
        exactly this committed checkpoint.
        """
        checkpoint = await self.checkpointer.aget_tuple(run_config)
        if checkpoint is None:
            return []
        values = (checkpoint.checkpoint or {}).get("channel_values") or {}
        return list(values.get("messages") or [])

    async def _append_closure(
        self,
        agent,
        run_config,
        answer_text: str,
        slipped: Optional[TurnSlipped] = None,
        *,
        cut: bool = False,
    ) -> None:
        """Append what closes the turn the committed state leaves open
        (``_turn_closure``), as the ``model`` node -- one update, so the
        messages that slipped in, the tool results and the answer (marked as
        cut when ``cut``) land together."""
        closing = _turn_closure(
            await self._committed_messages(run_config), answer_text, slipped, cut=cut
        )
        if closing:
            await agent.aupdate_state(run_config, {"messages": closing}, as_node="model")

    async def _write_curated_empty_turn(self, agent, run_config, text: str) -> None:
        """Write the curated empty-answer line into the thread state (#554).

        A turn that ended with no answer text has committed an EMPTY
        ``AIMessage`` to the checkpointer (the model node aggregates the
        streamed chunks, reasoning excluded). Mirror of ``_repair_alternation``:
        update the state as the ``model`` node -- replacing the trailing empty
        assistant message in place (same id, LangGraph's ``add_messages``
        replaces on id match) so the next turn's template sees the curated
        line, not an empty turn; append instead when the last message is
        something else (defensive: the state is then already well-formed).
        """
        from langchain_core.messages import AIMessage

        try:
            state = await agent.aget_state(run_config)
            messages = (state.values or {}).get("messages", []) if state else []
            curated = AIMessage(content=text)
            if messages:
                last = messages[-1]
                if (
                    last.type == "ai"
                    and not getattr(last, "tool_calls", None)
                    and not str(getattr(last, "text", "") or "").strip()
                ):
                    # A copy of the empty message: same id (replaced in
                    # place), and its usage and stamp survive -- the request
                    # it answered is still a measurement. Its output count is
                    # the replaced generation's (a whitespace loop can be 20k
                    # tokens), not the curated line's: none is kept.
                    usage = dict(last.usage_metadata or {})
                    if usage:
                        usage["output_tokens"] = 0
                        usage["total_tokens"] = usage.get("input_tokens", 0)
                    curated = last.model_copy(
                        update={"content": text, "usage_metadata": usage or None}
                    )
            await agent.aupdate_state(run_config, {"messages": [curated]}, as_node="model")
        except Exception:
            # Accepted trade: a failed state write leaves SQL ahead of the
            # thread state (the user still gets the curated line; the next
            # turn replays an empty assistant message instead of it). There is
            # no better recovery than proceeding -- retrying here would block
            # the turn on a checkpointer that just failed.
            logger.exception("Failed to write the curated empty-answer turn into the thread state")

    async def _mark_cut_answer(self, agent, run_config) -> None:
        """Mark the answer the turn just committed as cut, like one a Stop cut
        (``CUT_ANSWER_KWARG``): the model reads of it on the next request."""
        try:
            state = await agent.aget_state(run_config)
            messages = (state.values or {}).get("messages", []) if state else []
            if not messages or messages[-1].type != "ai" or messages[-1].tool_calls:
                return
            last = messages[-1]
            kwargs = {**last.additional_kwargs, CUT_ANSWER_KWARG: True}
            marked = last.model_copy(update={"additional_kwargs": kwargs})
            await agent.aupdate_state(run_config, {"messages": [marked]}, as_node="model")
        except Exception:
            # The user still reads the line under the answer; the model reads
            # an answer that stops mid-sentence.
            logger.warning("Marking a cut answer in the thread state failed", exc_info=True)

    async def _write_compaction_state(self, agent, run_config, values: dict) -> None:
        """Write the compaction's own state values (the pause) that a refused
        turn's middleware could not return. A failure costs the pause only:
        the next turn retries the compaction."""
        try:
            await agent.aupdate_state(run_config, values, as_node="model")
        except Exception:
            logger.warning(
                "Recording the compaction pause in the thread state failed; "
                "the next turn retries the compaction",
                exc_info=True,
            )

    async def _repair_alternation(
        self,
        agent,
        run_config,
        slipped: Optional[TurnSlipped] = None,
        *,
        text: str = ERROR_MESSAGE,
        written: str = "",
    ) -> None:
        """Preserve role alternation in the checkpointer after a failed turn.

        Decided on the COMMITTED checkpoint (``_committed_messages``): when the
        failed super-step left the turn open -- its question last, or tool
        calls without their results -- the next turn would send two
        consecutive user messages (or unanswered calls) and the local chat
        template would 400 ("roles must alternate"). The messages that
        slipped into the turn and the committed thread lacks (a hook that
        raised after taking them), the closing tool results and an
        ``AIMessage`` are appended (``_turn_closure``) so the thread stays
        well-formed and holds every slipped message once. That message is what
        the model had ``written`` of its answer, marked as cut like a stopped
        one, else ``text`` (the generic error, or a curated line). A turn
        already closed is left alone.
        """
        try:
            closing = _turn_closure(
                await self._committed_messages(run_config),
                written if written.strip() else text,
                slipped,
                cut=bool(written.strip()),
            )
            if closing:
                # as_node="model" is required: updating a non-empty thread is
                # otherwise "ambiguous". "model" is the create_agent node name.
                await agent.aupdate_state(run_config, {"messages": closing}, as_node="model")
        except Exception:
            logger.exception("Failed to repair conversation alternation after error")
