"""Per-turn agent middleware (KB merge, image/tool-result hygiene, KB before web,
system-role fold, alternation separators).

Factored out of ``runner.py`` so the runner module itself stays free of
module-level LangChain imports: this module subclasses ``AgentMiddleware`` at
class-definition time, so it is imported LAZILY (inside the runner's methods)
and the whole LangChain agent stack only loads on the first turn, not at boot
(issue #160).
"""

from __future__ import annotations

import asyncio
from typing import Annotated, Optional

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.middleware.types import AgentState, PrivateStateAttr
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, ToolMessage
from typing_extensions import NotRequired

from src.agents.permissions import SHELL_TOOL
from src.agents.prompts import (
    ANSWER_LANGUAGE_LINES,
    ANSWER_NOW_LINE,
    CUT_CALL_LINE,
    CUT_COMMAND_LINE,
    answer_language_line,
)
from src.agents.think_splitter import ThinkSplitter
from src.agents.token_accounting import SUMMARY_SOURCE_MARKER, last_human_index
from src.agents.tools import LIGHT_COPY_TOOLS, past_result_text, turn_question
from src.core.exceptions import RunawayToolCallException
from src.core.logging import logger
from src.core.logutils import truncate_for_log


# What an image a request does not carry is sent as, in its message.
IMAGE_MARKER = "[image]"


class CompactionState(AgentState):
    """The agent state of a compacting turn: the messages, plus the
    compaction pause (``src.agents.runner.COMPACTION_PAUSE_KEY``), the id of
    the user message whose automatic compaction failed, and the pending
    truncation (``src.agents.runner.PENDING_TRUNCATION_KEY``), the identity
    of the user row an edit or a regenerate removed from the thread whose table write has
    not committed yet. Private to the middleware, persisted with the thread
    by the checkpointer."""

    erudi_compaction_paused_at: NotRequired[Annotated[Optional[str], PrivateStateAttr]]
    erudi_pending_truncation: NotRequired[Annotated[Optional[dict], PrivateStateAttr]]


def _split_multimodal(content):
    """Split message content into (joined_text, image_parts).

    For plain-string content, returns (content, []). For OpenAI multimodal
    content (a list of ``{"type": "text"|"image_url", ...}`` parts), returns
    the joined text of the text parts and the list of image parts.
    """
    if isinstance(content, str):
        return content, []
    text = " ".join(
        p["text"]
        for p in content
        if isinstance(p, dict) and p.get("type") == "text" and p.get("text")
    )
    images = [p for p in content if isinstance(p, dict) and p.get("type") == "image_url"]
    return text, images


def _flatten_without_images(content) -> str:
    """Plain-text rendering of multimodal content; each image -> ``[image]``."""
    if isinstance(content, str):
        return content
    out = []
    for p in content:
        if isinstance(p, dict):
            if p.get("type") == "text" and p.get("text"):
                out.append(p["text"])
            elif p.get("type") == "image_url":
                out.append(IMAGE_MARKER)
    return " ".join(out).strip()


class _KbContextMiddleware(AgentMiddleware):
    """Merge the per-turn KB block into the model request's LAST user message.

    Request-time only (``request.override``): the checkpointer keeps the
    clean question, so past turns never re-expose stale excerpts (no
    context pollution, no parroting fuel). Rationale: on small local
    models, grounding/language instructions dissolve with turn depth when
    they live in the system prompt (chat templates prepend it before the
    whole history) — the tail of the last user message is the one spot
    that always stays inside the effective window.

    Layout: excerpts+rules block, then the question, then the answer-
    language request LAST in the user's voice — pre-question language
    lines are ignored as block metadata (run-4 eval), in-question
    requests are honored (T5).
    """

    def __init__(self, context_block: str, language_line: str):
        super().__init__()
        self.context_block = context_block
        self.language_line = language_line

    def _merge(self, request):
        messages = list(request.messages)
        last = messages[-1]
        # No "Question:" label: any English structural string near the
        # question feeds the English attractor (run-5 eval finding).
        question_text, image_parts = _split_multimodal(last.content)
        merged_text = f"{self.context_block}\n\n{question_text}\n\n{self.language_line}"
        # Multimodal turn: merge the KB block into the text part and keep the
        # screenshot(s) attached for the VLM. A copy, not a new message: the
        # question's id and kwargs survive the merge.
        content = (
            [{"type": "text", "text": merged_text}, *image_parts] if image_parts else merged_text
        )
        merged = last.model_copy(update={"content": content})
        return request.override(messages=[*messages[:-1], merged])

    def wrap_model_call(self, request, handler):
        return handler(self._merge(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._merge(request))


def image_indexes(message) -> list:
    """The positions of the image parts in ``message``'s content."""
    content = getattr(message, "content", None)
    if not isinstance(content, list):
        return []
    return [
        i for i, p in enumerate(content) if isinstance(p, dict) and p.get("type") == "image_url"
    ]


def _has_images(message) -> bool:
    return bool(image_indexes(message))


def reduced_positions(messages, *, vision: bool, single_image: bool = False) -> dict:
    """``{message position: the image parts it keeps}`` for every message
    the image middlewares change (the image part index among its images, in
    order; ``()``: it keeps none). A model positively vision-capable keeps
    every image (nothing changes); one that reads one image per request
    (``single_image``) keeps the last image of the request only, so every
    other image-bearing message keeps none and the last keeps its last; any
    other model keeps none, and every message whose content is a list of
    parts is flattened (``_StripImagesForTextModel``)."""
    if not vision:
        return {
            i: () for i, m in enumerate(messages) if isinstance(getattr(m, "content", None), list)
        }
    if not single_image:
        return {}
    bearing = [i for i, m in enumerate(messages) if _has_images(m)]
    if not bearing:
        return {}
    plan = {i: () for i in bearing[:-1]}
    last = bearing[-1]
    count = len(image_indexes(messages[last]))
    if count > 1:
        plan[last] = (count - 1,)
    return plan


def images_flattened(message):
    """``message`` with each image replaced by its ``[image]`` marker (a copy
    keeping its id and kwargs)."""
    return message.model_copy(update={"content": _flatten_without_images(message.content)})


def images_as_sent(message, kept: tuple, *, flatten: bool = True):
    """``message`` as a request carries it when it keeps the image parts
    ``kept`` (their index among its images): flattened to text when it keeps
    none (``images_flattened``); otherwise a copy whose other images are
    ``[image]`` text parts in their place, with the stored costs of the kept
    images only and, for each, its index in the original message
    (``image_costs.IMAGE_PART_INDEXES_KWARG``), so a usage correction lands
    on the right image. ``flatten=False`` keeps a message that keeps no
    image a list of parts too (the summarizer's pool: the mentions are parts
    of their own its text cut keeps)."""
    if not kept and flatten:
        return images_flattened(message)
    from src.agents.image_costs import IMAGE_COSTS_KWARG, IMAGE_PART_INDEXES_KWARG

    content = []
    image = 0
    for part in message.content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            content.append(part if image in kept else {"type": "text", "text": IMAGE_MARKER})
            image += 1
        else:
            content.append(part)
    kwargs = dict(message.additional_kwargs or {})
    entries = kwargs.get(IMAGE_COSTS_KWARG)
    if isinstance(entries, list) and len(entries) == image and kept:
        kwargs[IMAGE_COSTS_KWARG] = [entries[i] for i in kept]
    else:
        kwargs.pop(IMAGE_COSTS_KWARG, None)
    kwargs[IMAGE_PART_INDEXES_KWARG] = list(kept)
    return message.model_copy(update={"content": content, "additional_kwargs": kwargs})


def strip_images(messages, *, vision: bool, single_image: bool = False) -> list:
    """``messages`` as the image middlewares send them (``vision``: the
    model is positively vision-capable; ``single_image``: it reads one image
    per request). Pure: copies, never mutates."""
    messages = list(messages)
    for i, kept in reduced_positions(messages, vision=vision, single_image=single_image).items():
        messages[i] = images_as_sent(messages[i], kept)
    return messages


def image_plan(messages, *, vision: bool, single_image: bool = False) -> dict:
    """``{message id: the image parts it keeps}`` of the messages
    ``strip_images`` changes: the compaction counter costs their copy as
    sent (``images_as_sent``: an image left out as its marker, never its
    cost), so it counts any list it is handed -- suffixes, the summarizer's
    pool -- as the request sends it."""
    messages = list(messages)
    return {
        messages[i].id: kept
        for i, kept in reduced_positions(messages, vision=vision, single_image=single_image).items()
        if getattr(messages[i], "id", None) is not None
    }


def stopped_question_ids(messages) -> frozenset:
    """Ids of the user messages whose turn the interrupted-answer line closes
    (``runner.INTERRUPTED_ANSWER_MESSAGE``: a turn stopped before any word of
    its answer): the question, and the messages that slipped into its turn.
    Read on a whole history: a compaction's pool can end on a question whose
    answer line stays in the kept part. A previous summary is no question."""
    from src.agents.runner import INTERRUPTED_ANSWER_MESSAGE

    stopped: set = set()
    waiting: list = []
    for message in messages:
        kind = getattr(message, "type", None)
        if kind == "human":
            kwargs = getattr(message, "additional_kwargs", None) or {}
            if kwargs.get("lc_source") != SUMMARY_SOURCE_MARKER:
                waiting.append(getattr(message, "id", None))
        elif kind == "ai" and not getattr(message, "tool_calls", None):
            if message.content == INTERRUPTED_ANSWER_MESSAGE:
                stopped.update(i for i in waiting if i is not None)
            waiting = []
    return frozenset(stopped)


def _with_stopped_note(message):
    from src.agents.runner import STOPPED_QUESTION_NOTE

    content = message.content
    if isinstance(content, list):
        noted = [*content, {"type": "text", "text": STOPPED_QUESTION_NOTE}]
    else:
        noted = f"{content}\n\n{STOPPED_QUESTION_NOTE}"
    return message.model_copy(update={"content": noted})


def note_stopped_questions(messages, stopped_ids: Optional[frozenset] = None) -> list:
    """``messages`` with ``runner.STOPPED_QUESTION_NOTE`` after each question
    of ``stopped_ids`` (by default ``stopped_question_ids(messages)``). The
    projection of what the model reads of a stopped question: the chat
    request (``_StopNotesMiddleware``), the compaction counter and
    the summarizer's pool, and the projection of the next request. The
    thread keeps the question as it was asked. ``messages`` itself when no
    question is noted."""
    ids = stopped_question_ids(messages) if stopped_ids is None else stopped_ids
    if not ids:
        return messages
    # The ids are user messages' only (``stopped_question_ids``).
    return [_with_stopped_note(m) if getattr(m, "id", None) in ids else m for m in messages]


def _is_cut_answer(message) -> bool:
    """Whether ``message`` is an answer cut off after its first words
    (``runner.CUT_ANSWER_KWARG``, set by the closure of that turn)."""
    from src.agents.runner import CUT_ANSWER_KWARG

    kwargs = getattr(message, "additional_kwargs", None) or {}
    return getattr(message, "type", None) == "ai" and kwargs.get(CUT_ANSWER_KWARG) is True


def cut_answer_followers(messages) -> frozenset:
    """Ids of the user messages that follow an answer cut off after its first
    words: the question of the next turn (``bounds_a_turn``), never a
    previous summary. Read on a whole history, like ``stopped_question_ids``."""
    from src.agents.mid_turn import bounds_a_turn

    followers: set = set()
    after_cut = False
    for message in messages:
        if _is_cut_answer(message):
            after_cut = True
        elif after_cut and bounds_a_turn(message):
            kwargs = getattr(message, "additional_kwargs", None) or {}
            if kwargs.get("lc_source") != SUMMARY_SOURCE_MARKER:
                if getattr(message, "id", None) is not None:
                    followers.add(message.id)
                after_cut = False
    return frozenset(followers)


def _with_cut_note(message):
    """``message`` with ``runner.CUT_ANSWER_USER_NOTE`` before its words: in
    its first text part when it is a list of parts (the parts keep their
    places, which the image costs index), else as a part of its own after
    them. ``message`` itself when it already carries the note."""
    from src.agents.runner import CUT_ANSWER_USER_NOTE

    content = message.content
    texts = (
        [content]
        if isinstance(content, str)
        else [p.get("text") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        if isinstance(content, list)
        else []
    )
    if any(isinstance(t, str) and t.startswith(CUT_ANSWER_USER_NOTE) for t in texts):
        return message
    if isinstance(content, list):
        first = next(
            (
                i
                for i, p in enumerate(content)
                if isinstance(p, dict)
                and p.get("type") == "text"
                and isinstance(p.get("text"), str)
            ),
            None,
        )
        if first is None:
            noted = [*content, {"type": "text", "text": CUT_ANSWER_USER_NOTE}]
        else:
            part = content[first]
            noted = list(content)
            noted[first] = {**part, "text": f"{CUT_ANSWER_USER_NOTE}\n\n{part['text']}"}
    else:
        noted = f"{CUT_ANSWER_USER_NOTE}\n\n{content}"
    return message.model_copy(update={"content": noted})


def note_cut_answers(messages, follower_ids: Optional[frozenset] = None) -> list:
    """``messages`` with ``runner.CUT_ANSWER_USER_NOTE`` at the start of each
    user message of ``follower_ids`` (by default
    ``cut_answer_followers(messages)``). The projection of what the model
    reads after an answer stopped mid-way, wherever ``note_stopped_questions``
    projects: the chat request (``_StopNotesMiddleware``), the compaction
    counter's weights and the projection of the next request. The thread
    keeps the answer as the conversation stores it and the message as it was
    sent. A message that already carries the note keeps it once.
    ``messages`` itself when no message is noted."""
    ids = cut_answer_followers(messages) if follower_ids is None else follower_ids
    if not ids:
        return messages
    # The ids are user messages' only (``cut_answer_followers``).
    return [_with_cut_note(m) if getattr(m, "id", None) in ids else m for m in messages]


def note_cut_answers_in_transcript(messages) -> list:
    """``messages`` with ``runner.CUT_ANSWER_NOTE`` after the text of each
    answer stopped mid-way: the summarizer's transcript, which is text to
    summarize, not the model's voice, so the note follows the answer's line
    there, and a pool that ends on that answer reads it as cut. ``messages``
    itself when none was cut."""
    from src.agents.runner import CUT_ANSWER_NOTE

    if not any(_is_cut_answer(m) for m in messages):
        return messages
    return [
        m.model_copy(update={"content": f"{m.content}\n\n{CUT_ANSWER_NOTE}"})
        if _is_cut_answer(m) and isinstance(m.content, str)
        else m
        for m in messages
    ]


class _StopNotesMiddleware(AgentMiddleware):
    """Send what was stopped as stopped: each question stopped before any
    answer with ``runner.STOPPED_QUESTION_NOTE`` after it
    (``note_stopped_questions``), and the message after an answer cut off
    mid-way with ``runner.CUT_ANSWER_USER_NOTE`` before it
    (``note_cut_answers``).

    A question's turn is closed in the thread by the interrupted-answer line
    alone, which a small model reads as an answer cut short: it then answers
    the stopped question in place of the message just sent. An answer stopped
    mid-way is closed by its words alone, which read as a complete answer that
    stops mid-sentence: a summary or a later answer then finishes it. Said on
    the user's side, never in the assistant's voice, which the model could
    copy into its answers. In the
    request only: the checkpointer keeps the messages as the conversation
    stores them, and a regenerate or a take-back of that turn removes the
    note with it.
    """

    def _note(self, request):
        messages = list(request.messages)
        noted = note_cut_answers(note_stopped_questions(messages))
        return request if noted is messages else request.override(messages=noted)

    def wrap_model_call(self, request, handler):
        return handler(self._note(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._note(request))


def _with_note(message, note: str):
    """``message``'s content with ``note`` appended: a text part of its own
    in a multimodal content, else after a blank line, except in a tool result
    that ends with its answer-language line, where it goes before that line."""
    content = message.content
    if isinstance(content, list):
        return [*content, {"type": "text", "text": note}]
    if getattr(message, "type", None) == "tool":
        head, sep, last = content.rpartition("\n\n")
        if sep and last in ANSWER_LANGUAGE_LINES:
            return f"{head}\n\n{note}\n\n{last}"
    return f"{content}\n\n{note}"


class _PendingMessagesNoteMiddleware(AgentMiddleware):
    """Send the last message that slipped into the running turn with the note
    that names every message the turn still has to answer, and the result of
    a tool called since with the reminder of them (``mid_turn.pending_notes``).

    The messages a turn answers stand apart in its request, the question
    before the tool calls and each slipped message after their results: a
    model then answers the last one only. In the request only: the thread
    keeps the messages as they were sent, and no later turn carries the note.
    The note stays after the same message while the turn calls more tools, so
    that part of the request's prefix does not change until another message
    slips in. The reminder follows the last result only, where the model
    reads it last: it moves to the newest result at every hop, so from the
    previous result on the request's prefix differs from the previous hop's
    (the prefix cache is reused up to there). In a result that ends with its
    answer-language line the reminder goes before that line, which stays last
    (the spot small models honour, ``format_kb_tool_result``). The compaction
    counts both with the request's overhead (``_freeze``).

    What the model writes beside a tool call is shown as its thinking, never
    as the answer (#297). After the note it often is the answer to the first
    question ("E47 means..., now the warranty"), which the model then does not
    repeat: the tool calls made since a message slipped in are sent without
    that text, so the answer that follows covers every message.
    """

    def _note(self, request):
        from src.agents.mid_turn import pending_notes, slipped_positions

        messages = list(request.messages)
        notes = pending_notes(messages)
        if not notes:
            return request
        for index, note in notes:
            noted = _with_note(messages[index], note)
            messages[index] = messages[index].model_copy(update={"content": noted})
        for i in range(slipped_positions(messages)[0] + 1, len(messages)):
            if getattr(messages[i], "tool_calls", None) and messages[i].content:
                messages[i] = messages[i].model_copy(update={"content": ""})
        return request.override(messages=messages)

    def wrap_model_call(self, request, handler):
        return handler(self._note(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._note(request))


class _LastImageOnlyMiddleware(AgentMiddleware):
    """Send a model that reads one image per request its last image only.

    The servers of some families take a single image per request (mlx-vlm's
    ``SINGLE_IMAGE_ONLY_MODELS``: Llama 3.2 Vision, LLaVA 1.6, ...) and raise
    on a second. On such a model every image of the conversation but the
    last becomes its ``[image]`` marker in the request (the checkpointer keeps
    them all), the second image of a message included. The caller adds this
    when the loaded model is positively vision-capable and reads one image
    (``BaseEngine.model_reads_one_image``). The substitution is
    ``strip_images(single_image=True)``, which the counters share: an image
    left out counts as its marker.
    """

    def _strip(self, request):
        messages = list(request.messages)
        if not reduced_positions(messages, vision=True, single_image=True):
            return request
        return request.override(messages=strip_images(messages, vision=True, single_image=True))

    def wrap_model_call(self, request, handler):
        return handler(self._strip(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._strip(request))


class _StripImagesForTextModel(AgentMiddleware):
    """Flatten ALL image content when the model is not known to see images (#133).

    A text-only model (no MLX ``vision_config`` / no llama.cpp ``mmproj``) would
    either crash or silently ignore image parts, so every ``image_url`` part —
    the current turn included — collapses to an ``[image]`` text marker before
    the request reaches the model server. The answer stays clean text instead of
    broken inference. The caller adds this whenever ``supports_vision is not
    True`` (#212): unknown capability (None) strips too — the services prepend a
    user-facing notice — and only a positively-detected vision model keeps its
    images. The substitution is ``strip_images(vision=False)``: the counters
    count every image of such a model as its marker.
    """

    def _strip(self, request):
        messages = list(request.messages)
        if not reduced_positions(messages, vision=False):
            return request
        return request.override(messages=strip_images(messages, vision=False))

    def wrap_model_call(self, request, handler):
        return handler(self._strip(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._strip(request))


class _ImageCostMiddleware(AgentMiddleware):
    """Correct the cost of the new images a model call carried, from its usage.

    Runs after every model call of a vision model's turn. The call's stamp
    names the images that had no measured cost for the loaded model's family
    (``image_costs.REQUEST_NEW_IMAGES_KEY``); the share of the reported
    prompt tokens that is not text -- the text at the conversation's last
    measured ratio (the history's own script weight when nothing is measured
    yet), less the images already measured -- is theirs, bounded to [0.5x,
    2x] their formula (``image_costs.image_corrections``). Each message
    concerned (the user's, or the result of a command that showed images) is written back under its own id with its corrected
    ``erudi_image_costs`` (``add_messages`` replaces it in place, content
    untouched), so the next call of the turn, and every later turn, reads
    the measured cost. A call with no new image changes nothing.

    The first measurement of a conversation has no measured text ratio: the
    text then counts at the script weight of the history's own text, which
    does not see the chat template's tokens nor the system prompt and tool
    schemas the request also carried. What it misses is attributed to the
    new images, so a first measurement leans high (compaction a little
    early), within the 2x bound; the next request with no new image measures
    the text ratio and later corrections use it.

    Before every model call (``abefore_model``), the images whose message
    stores no cost -- sent before costs were stored -- have their header read
    in a worker thread (``image_costs.warm_image_facts``), so the compaction
    counter and the chat client, which price them on the event loop, never
    read one there. The caller puts this middleware first, so that runs
    before the compaction's own count.
    """

    def __init__(self, rule):
        super().__init__()
        self.rule = rule

    def before_model(self, state, runtime):
        # The runner is async-only: no half-implemented sync path.
        raise NotImplementedError("image facts are read through abefore_model only")

    async def abefore_model(self, state, runtime):
        from src.agents.image_costs import needs_facts, warm_image_facts

        messages = list(state.get("messages") or [])
        if needs_facts(messages):
            await asyncio.to_thread(warm_image_facts, messages)
        return None

    def after_model(self, state, runtime):
        # The runner is async-only: no half-implemented sync path.
        raise NotImplementedError("image costs are corrected through aafter_model only")

    async def aafter_model(self, state, runtime):
        from src.agents.image_costs import (
            IMAGE_COSTS_KWARG,
            REQUEST_NEW_IMAGES_KEY,
            corrected_entries,
            image_corrections,
        )
        from src.agents.token_accounting import (
            BUDGET_DENSE_TOKENS,
            REQUEST_EST_KEY,
            REQUEST_KB_EST_KEY,
            REQUEST_KB_REAL_KEY,
            measured_anchor,
            message_text,
            script_weight,
        )

        messages = list(state.get("messages") or [])
        if not messages or getattr(messages[-1], "type", None) != "ai":
            return None
        answer = messages[-1]
        stamp = getattr(answer, "response_metadata", None) or {}
        if not stamp.get(REQUEST_NEW_IMAGES_KEY):
            return None
        usage = getattr(answer, "usage_metadata", None) or {}
        input_tokens = usage.get("input_tokens")
        if not isinstance(input_tokens, int) or input_tokens <= 0:
            return None
        history = messages[:-1]
        _anchor, ratio = measured_anchor(history)
        if ratio is None:
            ratio = script_weight(
                "".join(message_text(m) for m in history), dense=BUDGET_DENSE_TOKENS
            )
        kb_est, kb_real = stamp.get(REQUEST_KB_EST_KEY), stamp.get(REQUEST_KB_REAL_KEY)
        if not isinstance(kb_est, int) or not isinstance(kb_real, int):
            kb_est = kb_real = 0
        corrections = image_corrections(
            stamp,
            input_tokens,
            ratio,
            est=stamp.get(REQUEST_EST_KEY) or 0,
            kb_est=kb_est,
            kb_real=kb_real,
        )
        formulas = {
            (item[0], item[1]): item[2]
            for item in stamp[REQUEST_NEW_IMAGES_KEY]
            if isinstance(item, list) and len(item) == 3
        }
        by_message: dict = {}
        for message_id, index, cost in corrections:
            by_message.setdefault(message_id, {})[index] = cost
            logger.debug(
                f"Image cost measured: family={self.rule.family} "
                f"formula={formulas.get((message_id, index))} measured={cost}"
            )
        updated = []
        for message in history:
            measured = by_message.get(getattr(message, "id", None))
            if not measured or getattr(message, "type", None) not in ("human", "tool"):
                continue
            # An image without a stored entry has its header read: off the loop.
            entries = await asyncio.to_thread(corrected_entries, message, measured, self.rule)
            kwargs = {**(message.additional_kwargs or {}), IMAGE_COSTS_KWARG: entries}
            updated.append(message.model_copy(update={"additional_kwargs": kwargs}))
        return {"messages": updated} if updated else None


# On the user message a request carries for the images of a tool result: it is
# no message of the user's, and bounds no turn (``mid_turn.bounds_a_turn``).
SHOWN_IMAGES_KWARG = "erudi_shown_images"
# What the model reads before them. ASCII, addressed to it.
SHOWN_LINE = "[What the commands above show, in their order. Go on with my question.]"


def show_images(messages) -> list:
    """``messages`` with the images of each tool result in a user message of
    their own, after the last result of its step. That message carries the
    result's id and stored costs, so a usage corrects them there. Pure."""
    from src.agents.image_costs import IMAGE_COSTS_KWARG, IMAGE_PART_INDEXES_KWARG

    sent, shown = [], []
    for message in messages:
        if message.type != "tool":
            sent, shown = [*sent, *shown], []
        elif _has_images(message):
            text = "\n\n".join(p["text"] for p in message.content if p.get("type") == "text")
            images = [message.content[i] for i in image_indexes(message)]
            kwargs = {
                key: value
                for key, value in (message.additional_kwargs or {}).items()
                if key in (IMAGE_COSTS_KWARG, IMAGE_PART_INDEXES_KWARG)
            }
            shown.append(
                HumanMessage(
                    content=[{"type": "text", "text": SHOWN_LINE}, *images],
                    id=message.id,
                    additional_kwargs={**kwargs, SHOWN_IMAGES_KWARG: True},
                )
            )
            message = message.model_copy(update={"content": text})
        sent.append(message)
    return [*sent, *shown]


class _ShownImagesMiddleware(AgentMiddleware):
    """Send the images a command showed (``look``, #890) where the model reads
    them. The thread keeps them in the tool's result; mlx-vlm reads the images
    of user messages alone and drops one in a tool message without a word, and
    llama-server leaves it to each template's tool branch. A user message is
    what both read an image from, and one after a tool result is what a message
    slipped into an answer already is. In the request only, after the
    middlewares that decide which images it carries, before the one that keeps
    a strict template's alternation.
    """

    def _show(self, request):
        messages = list(request.messages)
        if not any(m.type == "tool" and _has_images(m) for m in messages):
            return request
        return request.override(messages=show_images(messages))

    def wrap_model_call(self, request, handler):
        return handler(self._show(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._show(request))


class _FoldSystemIntoUserMiddleware(AgentMiddleware):
    """Fold the system prompt into the first user turn for models with no system role.

    Some chat templates reject the ``system`` role outright (Gemma's raises
    ``System role not supported``), so passing our system prompt as a real
    ``SystemMessage`` 500s every turn. The caller adds this middleware ONLY when
    the model is positively detected as not system-role-capable
    (``model_supports_system_role`` is False) — system-role-capable models keep
    the intended behavior (a proper system message per their template).

    ``create_agent`` carries the prompt as ``request.system_message`` and the
    model node prepends it to the messages; we clear it and prepend its text to
    the first human message instead, so the template never sees a system role.
    Runs innermost (added last) so it folds the FINAL message list, after the KB
    merge has shaped the last user message.
    """

    _JOIN = "\n\n"

    def _fold(self, request):
        sys_msg = getattr(request, "system_message", None)
        if sys_msg is None:
            return request
        sys_text = (sys_msg.text or "").strip()
        if not sys_text:
            return request.override(system_message=None)

        messages = list(request.messages)
        first_human = next((i for i, m in enumerate(messages) if m.type == "human"), None)
        if first_human is None:
            # No user turn to attach to (rare): keep the instruction as a plain
            # user message so the model still receives it, just not as a system role.
            return request.override(
                system_message=None, messages=[HumanMessage(content=sys_text), *messages]
            )

        target = messages[first_human]
        text, image_parts = _split_multimodal(target.content)
        folded_text = f"{sys_text}{self._JOIN}{text}" if text else sys_text
        content = (
            [{"type": "text", "text": folded_text}, *image_parts] if image_parts else folded_text
        )
        # A copy, not a new message: the target's metadata and id (the
        # summary's ``lc_source``) survive the fold.
        messages[first_human] = target.model_copy(update={"content": content})
        return request.override(system_message=None, messages=messages)

    def wrap_model_call(self, request, handler):
        return handler(self._fold(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._fold(request))


class _AlternationSeparatorMiddleware(AgentMiddleware):
    """Put an empty assistant message where a strict chat template needs
    one, in the model REQUEST only.

    A conversation can hold several user messages in a row -- the queued
    messages the settle put back after a reload or a quit
    (``src.domains.conversations.queue``), then the next question; two
    messages slipped into an answer at a tool boundary (#798) -- and a user
    message right after a tool result (the slipped message, or a new turn on
    a thread a take-back left on a tool result). Strict templates (Gemma,
    Mistral) raise on that ("Conversation roles must alternate"). ``rules``
    are the junctions the model's template rejects, each probed on its own
    (``src.engines.alternation_capability.model_alternation_rules``):
    ``user_user`` puts the empty answer between two user messages in a row,
    ``tool_user`` between a tool result and the user message after it. The
    caller adds this middleware ONLY when a rule was positively detected:
    every other model receives its messages exactly as before.

    Never stored: the checkpointer keeps the user messages as they were sent,
    so the compaction, the summary and the export see no invented turn, and a
    conversation switched to a strict model later still renders. Runs
    innermost (added last), on the final message list.
    """

    def __init__(self, rules):
        super().__init__()
        from src.engines.alternation_capability import TOOL_USER, USER_USER

        self.after = frozenset(
            kind for rule, kind in ((USER_USER, "human"), (TOOL_USER, "tool")) if rule in set(rules)
        )

    def _separate(self, request):
        from langchain_core.messages import AIMessage

        messages = list(request.messages)
        separated = []
        for message in messages:
            if (
                separated
                and message.type == "human"
                and getattr(separated[-1], "type", None) in self.after
            ):
                separated.append(AIMessage(content=""))
            separated.append(message)
        if len(separated) == len(messages):
            return request
        return request.override(messages=separated)

    def wrap_model_call(self, request, handler):
        return handler(self._separate(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._separate(request))


# On the turn's custom stream, between a model call that gave nothing and the
# request that follows it: what the runner reads next is another message.
ASKED_AGAIN = "asked_again"
EMPTY_ANSWER = "empty_answer"
CUT_CALL = "cut_call"


def _after_a_tool(messages) -> bool:
    """Whether a tool ran since the last answer (an AI message with text and
    no call)."""
    for message in reversed(messages):
        if message.type == "tool":
            return True
        if message.type == "ai" and message.text.strip() and not message.tool_calls:
            return False
    return False


def _wrote_nothing(response) -> bool:
    """Whether the model neither called a tool nor wrote an answer: no text,
    or only an inline ``<think>`` the runner shows as reasoning."""
    message = response.result[-1]
    if message.type != "ai" or message.tool_calls:
        return False
    splitter = ThinkSplitter()
    events = splitter.feed(message.text) + splitter.flush()
    return not any(e["t"] == "answer" and e["text"].strip() for e in events)


def _with_line(request, line: str, *, on_result: bool):
    """``request`` with ``line`` at the end of its last message, or of its
    last tool result (``on_result``), followed by the answer-language line
    the search results carry, in the user's language: small models read an
    English line as a request for English. No message is added, so a strict
    template keeps its alternation, and the thread never holds the line."""
    messages = list(request.messages)
    at = len(messages) - 1
    while on_result and messages[at].type != "tool":
        at -= 1
    message = messages[at]
    text = f"{line} {answer_language_line(turn_question(request.state))}"
    if isinstance(message.content, str):
        content = f"{message.content}\n\n{text}"
    else:
        content = [*message.content, {"type": "text", "text": text}]
    messages[at] = message.model_copy(update={"content": content})
    return request.override(messages=messages)


class _AskAgainMiddleware(AgentMiddleware):
    """Ask the model again when its call gave the turn nothing to go on with:
    once for each of two cases, in one run of a turn.

    * **Its tool call was not whole** (``RunawayToolCallException``: cut by
      the token cap, the window or the bound of ``src.agents.tool_call_bound``,
      or not readable). Nothing of it ran; the model reads so, and writes a
      shorter one.
    * **It wrote nothing after its tools**: some models end their turn empty
      after a result, or write the answer inside their reasoning (#90: Gemma;
      Qwen3.5 4B on 4 file tasks of 20). A result is no answer (``[exit code
      0]``, a page of excerpts), so the model is asked for one, without
      reasoning (``reasoning_effort="none"``, what titles and summaries use)
      and with a line saying so, for the models no effort value reaches.

    The request is the same but for its last lines (``_with_line``), so what
    precedes them is still in the server's prompt cache. The model may answer
    or call a tool and go on; the same case again ends the turn on the
    runner's curated line. Innermost, on the request as it goes: neither the
    empty message nor the cut call reaches the thread.
    """

    def __init__(self):
        super().__init__()
        self._asked: set = set()

    def _ask(self, request, why: str) -> None:
        self._asked.add(why)
        request.runtime.stream_writer({ASKED_AGAIN: why})

    async def _call(self, request, handler):
        try:
            return await handler(request)
        except RunawayToolCallException as exc:
            if CUT_CALL in self._asked:
                raise
            logger.warning(
                f"Tool call not run, the model is told and asked again: "
                f"reason={exc.reason}, dropped={exc.dropped}"
            )
            self._ask(request, CUT_CALL)
            shell = any(getattr(t, "name", None) == SHELL_TOOL for t in request.tools)
            line = f"{CUT_CALL_LINE} {CUT_COMMAND_LINE}" if shell else CUT_CALL_LINE
            return await handler(_with_line(request, line, on_result=False))

    async def awrap_model_call(self, request, handler):
        response = await self._call(request, handler)
        if (
            EMPTY_ANSWER in self._asked
            or not _after_a_tool(request.messages)
            or not _wrote_nothing(response)
        ):
            return response
        logger.info("Empty answer after a tool result; asking for it again without reasoning")
        self._ask(request, EMPTY_ANSWER)
        settings = {**request.model_settings, "reasoning_effort": "none"}
        again = _with_line(request, ANSWER_NOW_LINE, on_result=True)
        return await self._call(again.override(model_settings=settings), handler)


class UnusedChatModel(BaseChatModel):
    """The model of an agent built only to write its thread state
    (``AgentRunner.aappend_questions``): ``create_agent`` needs one, and
    nothing ever calls it. A call is a defect, and raises."""

    @property
    def _llm_type(self) -> str:
        return "erudi-unused"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError("This agent only writes its thread state; no model may be called")


def past_result_copy(message):
    """``message`` as a later turn sends it: a Knowledge Base or web search
    result, or a shell command's output, becomes its light copy (``src.agents.tools.past_result_text``: the
    content and its sources, without the instruction lines), a copy keeping
    its id, name and call id, and the images it shows; any other message, and a result with nothing
    to cut, is returned as is (the same object)."""
    if getattr(message, "type", None) != "tool":
        return message
    content = past_result_text(
        getattr(message, "name", None), message.content, getattr(message, "status", None)
    )
    if content == message.content:
        return message
    return message.model_copy(update={"content": content})


def strip_stale_tool_results(messages, *, all_past: bool = False) -> list:
    """``messages`` as sent: past turns' KB/web results as their light copy.

    Pure (copies, never mutates). A result is past when it lies before the
    last user message -- the positional rule ``_StripStaleToolResults``
    applies to every request. ``all_past=True`` lightens every such result:
    the summarizer's pool holds only past turns, and the amber-warning
    projection judges the NEXT request, where the turn just answered is past.
    """
    messages = list(messages)
    if all_past:
        keep = len(messages)
    else:
        keep = last_human_index(messages)
        if keep is None:
            return messages
    for i, message in enumerate(messages[:keep]):
        messages[i] = past_result_copy(message)
    return messages


def past_tool_result_ids(messages) -> frozenset:
    """Message ids of the past search results ``strip_stale_tool_results``
    sends as their light copy.

    Message ids, not tool-call ids: a parser with deterministic call ids
    (mlx_vlm's kimi_k2 parser emits ``functions.<name>:0``) reuses the same
    call id every turn, while message ids are unique once
    ``_ensure_message_ids`` ran. The compaction counter designates past
    results through this set, so it counts any list it is handed --
    suffixes, the summarizer's bounded pool, partial copies -- as
    sent, without knowing where the list came from.
    """
    messages = list(messages)
    keep = last_human_index(messages)
    if keep is None:
        return frozenset()
    return frozenset(
        message.id
        for message in messages[:keep]
        if message.type == "tool"
        and message.id is not None
        and getattr(message, "name", None) in LIGHT_COPY_TOOLS
    )


class _StripStaleToolResults(AgentMiddleware):
    """Send PAST turns' search results (KB search, web search) and shell
    outputs as their light copy.

    The checkpointer persists every ToolMessage, and a past search's
    excerpts and snippets stay in every request until a compaction absorbs
    their turn: the model can come back to them on a later turn without
    searching again. What leaves is the plumbing written for the turn that
    searched -- the grounding reminder, the citation or arbitration line,
    the answer-language line, the order of an empty search
    (``src.agents.tools.past_result_text``) -- so a past result never
    carries an instruction into a later turn. The CURRENT turn's results are
    sent whole, instructions included. Content only, never a dropped
    message, so the ``AIMessage(tool_calls) -> ToolMessage`` pairing the
    chat template requires stays valid; the checkpointer keeps the result
    as the tool returned it. The substitution is the pure
    ``strip_stale_tool_results``, which the compaction counter, the
    summarizer's pool and the amber-warning projection share, so what they
    count is what this middleware sends.
    """

    def _strip(self, request):
        messages = list(request.messages)
        stripped = strip_stale_tool_results(messages)
        changed = any(new is not old for new, old in zip(stripped, messages))
        return request.override(messages=stripped) if changed else request

    def wrap_model_call(self, request, handler):
        return handler(self._strip(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._strip(request))


# The artifact of a web result the guard preceded with a Knowledge Base
# search: never sent to the model, it tells a later ``web_search`` of the
# same turn that the documents were already searched.
KB_FIRST_ARTIFACT = {"kb_searched_first": True}

_KB_TOOL = "search_knowledge_base"
_WEB_TOOL = "web_search"


def _kb_searched_this_turn(messages) -> bool:
    """Whether the current turn (what follows the last user message) holds a
    ``search_knowledge_base`` call, or a web result the guard preceded with
    one. The tool node runs after the model's message joined the state, so a
    call made beside ``web_search`` in that same message counts."""
    start = last_human_index(messages) or 0
    for message in messages[start:]:
        if message.type == "ai" and any(
            call.get("name") == _KB_TOOL for call in getattr(message, "tool_calls", None) or []
        ):
            return True
        if message.type == "tool" and getattr(message, "artifact", None) == KB_FIRST_ARTIFACT:
            return True
    return False


class _KbBeforeWebMiddleware(AgentMiddleware):
    """A Knowledge Base assistant searches its documents before the web (#707).

    On a turn that carries both ``search_knowledge_base`` and ``web_search``,
    a ``web_search`` call made before any Knowledge Base search of the turn
    is run by the guard itself: the Knowledge Base search first, with the
    same query, then the web search (``run_kb_search`` / ``run_web_search``,
    the bodies of the two tools, so the log reads ``Tool invoked:
    search_knowledge_base`` then ``Tool invoked: web_search``). The model's
    call gets ONE tool result under its own id and name holding both
    (``kb_then_web_result``: the excerpts, the snippets, one arbitration
    line, the answer-language line last), so the ``AIMessage(tool_calls) ->
    ToolMessage`` pairing the chat template needs is untouched and the
    history holds no call the model did not make. Neither search raises:
    a failed one stands as its text beside the other's result.

    Never a block: the web search the model asked for always runs, and once
    the documents were searched in the turn -- by the model, beside the web
    call or on an earlier hop, or by this guard -- every ``web_search`` goes
    to the tool node as it is. So does a call with no query (nothing to
    search the documents with: the tool's own validation answers it).

    Several ``web_search`` calls in one message run side by side, each
    unaware of the others' results: each searches the documents first, and
    calls with the same query share one search (``_searches``, keyed by
    query; the middleware is built per turn, so the sharing never outlives
    it).

    On a later turn this result, like every past search result, is sent as
    its light copy: the document excerpts and the web snippets with their
    sources stay, the arbitration and answer-language lines leave
    (``src.agents.tools.past_result_text``). The guard runs again on that
    turn's first web search that precedes any Knowledge Base search.

    Why a guard and not words: the system prompt already says document
    questions go to ``search_knowledge_base`` (``_WEB_KB_ARBITRATION`` in
    ``src.agents.prompts``), and Qwen3 4B called ``web_search`` instead, then
    said the information was not in the documents it had not searched.

    Async only: both tools are coroutines, and every turn runs the agent
    through ``astream``.
    """

    def __init__(self):
        super().__init__()
        self._searches: dict = {}

    @staticmethod
    def _guarded_query(request) -> Optional[str]:
        """The query to search the documents with first, or ``None`` when the
        call goes to the tool node as it is."""
        call = request.tool_call
        if call.get("name") != _WEB_TOOL:
            return None
        query = (call.get("args") or {}).get("query")
        if not isinstance(query, str) or not query.strip():
            return None
        if _kb_searched_this_turn(list((request.state or {}).get("messages", []))):
            return None
        return query

    def _kb_search(self, query: str, ctx):
        """The documents' search for ``query``, shared by the calls of this
        turn that carry the same query."""
        from src.agents.tools import run_kb_search

        if query not in self._searches:
            self._searches[query] = asyncio.ensure_future(run_kb_search(query, ctx))
        return self._searches[query]

    async def awrap_tool_call(self, request, handler):
        query = self._guarded_query(request)
        if query is None:
            return await handler(request)
        from src.agents.tools import kb_then_web_result, run_web_search, turn_question

        logger.info(
            "KB-first guard: web_search called before any knowledge base search "
            f"this turn, searching the knowledge base first (query={truncate_for_log(query, 200)})"
        )
        ctx = request.runtime.context
        excerpts = await self._kb_search(query, ctx)
        web_results = await run_web_search(query, ctx)
        call = request.tool_call
        return ToolMessage(
            content=kb_then_web_result(
                turn_question(request.state), excerpts, web_results, ctx.web_token_budget
            ),
            name=_WEB_TOOL,
            tool_call_id=call["id"],
            artifact=KB_FIRST_ARTIFACT,
        )
