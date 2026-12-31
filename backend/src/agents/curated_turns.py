"""Curated turns: the app's own sentence for a turn it could not answer normally.

A curated turn names why a turn has no regular answer -- a prompt that does
not fit the window or the computer's memory, a model that did not start
answering in time or went silent, the tool-loop limit, a Metal out-of-memory, a turn that ended
during reasoning -- in words the app chose, never a traceback.

Each kind is one entry of ``CURATED_KINDS``:

* its English line, ASCII, with ``{name}`` placeholders for its numbers and names. That
  line is what the database stores as the message content (what an older
  interface shows) and, for the empty-answer kinds, what the model reads back
  on the next request; the failed kinds are closed in the thread state with
  the generic ``ERROR_MESSAGE`` (``AgentRunner._repair_alternation``);
* whether it is a failed turn (red, behind ``ERROR_SENTINEL``) or a normal
  answer line (the empty-answer kinds, whose reasoning trace is kept).

The answer event of a curated turn carries ``curated_error: {kind, params,
text}`` next to the English line (``text`` is that line without the sentinel);
the conversation service persists it in the message's trace as
``{"t": "curated_error", "kind", "params", "text"}`` and the interface
translates the turn at display from ``chat:curated.<kind>`` in its language,
the numbers formatted for it, replacing exactly ``text`` in the stored content
(whatever came after it in the same turn, a failure or an interrupted stream,
stays). Adding a kind is one entry here and ``chat:curated.<kind>`` in the four
locales; a kind the interface does not know shows its stored English line.
"""

from __future__ import annotations

import string
from dataclasses import dataclass, field

# Frontend detects this prefix (substring match) to render an error turn in red.
# Keep it; the message intentionally carries NO traceback (avoids info leak).
ERROR_SENTINEL = "[ERROR_MESSAGE_SYSTEM]"

# The trace event of a curated turn, persisted with its message.
CURATED_ERROR_EVENT = "curated_error"


@dataclass(frozen=True)
class CuratedKind:
    """One curated sentence: its English line and whether it is a failure."""

    template: str
    error: bool = True
    params: tuple = field(init=False)

    def __post_init__(self) -> None:
        names = tuple(
            name for _, name, _, _ in string.Formatter().parse(self.template) if name is not None
        )
        object.__setattr__(self, "params", names)


CURATED_KINDS: dict[str, CuratedKind] = {
    # The engine refused the prompt on the model's window (a window the model
    # itself binds, one llama-server's fit chose, an inherited MAX_KV_SIZE).
    "context_overflow": CuratedKind(
        "This conversation no longer fits the model's context window "
        "(the request needs about {prompt_tokens} tokens; the window holds {context_tokens}). "
        "Start a new conversation or send less at once."
    ),
    # The same refusal when its numbers did not parse.
    "context_overflow_unsized": CuratedKind(
        "This conversation no longer fits the model's context window. "
        "Start a new conversation or send less at once."
    ),
    # The limit refused on is the loaded child's memory bound
    # (``BaseEngine.memory_bound_tokens``).
    "memory_overflow": CuratedKind(
        "This conversation no longer fits what your computer's memory can "
        "hold for this model (the request needs about {prompt_tokens} tokens; memory allows "
        "{context_tokens}). Start a new conversation, send less at once, or switch to a "
        "smaller model."
    ),
    # The new message alone, with the request's instructions, tools and the
    # answer's floor, does not fit the allocated window (#690): refused before
    # any compaction, which could not make room for it. ``_memory`` when that
    # window is the child's memory bound.
    "message_too_long": CuratedKind(
        "This message alone is too long for the model's context window (with the app's "
        "instructions and room for an answer it needs about {prompt_tokens} tokens; the "
        "window holds {context_tokens}). Send a shorter message or split it into several, "
        "or switch to a model with a larger window."
    ),
    "message_too_long_memory": CuratedKind(
        "This message alone is too large for what your computer's memory can hold for this "
        "model (with the app's instructions and room for an answer it needs about "
        "{prompt_tokens} tokens; memory allows {context_tokens}). Send a shorter message or "
        "split it into several, or switch to a smaller model."
    ),
    # The message fits, and what the turn's own steps read and wrote after it
    # does not, whatever the history. A normal line, its trace kept: the
    # steps ran.
    "steps_too_long": CuratedKind(
        "The steps of this answer filled the model's context window before it was written "
        "(with your message, the app's instructions and room for an answer they need about "
        "{prompt_tokens} tokens; the window holds {context_tokens}). Anything they did is kept. "
        "Ask for less at once, such as a few pages at a time, or switch to a model with a "
        "larger window.",
        error=False,
    ),
    "steps_too_long_memory": CuratedKind(
        "The steps of this answer filled what your computer's memory can hold for this model "
        "before it was written (with your message, the app's instructions and room for an "
        "answer they need about {prompt_tokens} tokens; memory allows {context_tokens}). "
        "Anything they did is kept. Ask for less at once, such as a few pages at a time, or "
        "switch to a smaller model.",
        error=False,
    ),
    # The summary that would have made room was rejected or could not be
    # written (#690), and the request does not fit without it; automatic
    # compaction is paused for the next few messages. The copy names the
    # Compact button of the conversation's settings, never a slash command.
    "summary_failed": CuratedKind(
        "This conversation no longer fits the model's context window, and its earlier "
        "messages could not be summarized to make room (with room for an answer the request "
        "needs about {prompt_tokens} tokens; the window holds {context_tokens}). Start a new "
        'conversation, or choose "Compact the conversation" in the + menu beside the message box '
        "to summarize it now."
    ),
    # The same once a tool of the turn ran: a normal line, its trace kept.
    "summary_failed_after_steps": CuratedKind(
        "The answer stopped: this conversation no longer fits the model's context window, and "
        "its earlier messages could not be summarized to make room (with room for an answer "
        "the request needs about {prompt_tokens} tokens; the window holds {context_tokens}). "
        "Anything its steps did is kept. Start a new conversation, or choose "
        '"Compact the conversation" in the + menu beside the message box to summarize it now.',
        error=False,
    ),
    # The MLX child's GPU ran out of memory (#504): the model is probably too
    # large for this computer's memory right now. No numbers: the engine's own
    # line travels as the turn's Details.
    "metal_out_of_memory": CuratedKind(
        "The graphics memory of this computer ran out while the model was answering: "
        "this model is probably too large for it right now. Close other apps that use a "
        "lot of memory, or switch to a smaller model, then try again."
    ),
    # No first chunk within the budget (#573): retrying makes it worse, the
    # history only grows.
    "prefill_timeout": CuratedKind(
        "This model did not start answering within {minutes} minutes on this "
        "computer. Before writing a word it has to read everything this turn sends it -- "
        "the whole conversation so far -- and it did not get through that in time. "
        "Sending the same thing again will take longer, not less: start a new "
        "conversation, send less at once, or pick a smaller model."
    ),
    # Tokens flowed, then silence past the inter-chunk budget (#573).
    "decode_timeout": CuratedKind(
        "This model started answering, then went silent for "
        "{seconds} seconds, so the turn was stopped. Anything it had "
        "already written is kept above. Please try asking your question again."
    ),
    # The tool-step limit, with no answer written: a model that repeats one
    # call (#277), or one that was getting there, a file at a time. A normal
    # line, its trace kept: what its steps did stays.
    "loop_limit": CuratedKind(
        "The model reached the limit of steps for one answer before writing it. "
        "Anything its steps did is kept. Send a follow-up asking it to go on, or ask for "
        "less at once.",
        error=False,
    ),
    # A cloud provider could not answer (#901, ``src.cloud.failures``). Its own
    # sentence, when it gave one, travels as the turn's Details.
    "cloud_key_refused": CuratedKind(
        "{provider} refused the API key. Check it in Settings, under Cloud providers."
    ),
    "cloud_key_unavailable": CuratedKind(
        "The API key of {provider} could not be read from this computer. Unlock its credential "
        "store, or enter the key again in Settings, under Cloud providers."
    ),
    "cloud_not_allowed": CuratedKind(
        "{provider} does not allow this request for your account. Details holds its answer."
    ),
    "cloud_no_credit": CuratedKind(
        "Your {provider} account has no credit left, or reached its spending limit. Add credit "
        "or raise the limit on its website, then try again."
    ),
    "cloud_rate_limited": CuratedKind(
        "{provider} is receiving too many requests from your account. Wait a moment, then try "
        "again."
    ),
    "cloud_overloaded": CuratedKind(
        "{provider} is overloaded or has a problem of its own. Try again in a few minutes, or "
        "switch to another model."
    ),
    "cloud_unreachable": CuratedKind(
        "{provider} could not be reached. Check your connection and the address of the provider "
        "in Settings, or switch to a model of this computer."
    ),
    "cloud_cut": CuratedKind(
        "The connection to {provider} ended before the answer did. What came is above: ask it to "
        "go on, or send your message again."
    ),
    "cloud_wrong_address": CuratedKind(
        "What answers at the address of {provider} does not serve this model through this type of "
        "API. Check the address in Settings, under Cloud providers: an OpenAI-compatible one "
        "usually ends with /v1."
    ),
    "cloud_model_gone": CuratedKind(
        "{provider} no longer offers this model to your account. Pick another one."
    ),
    "cloud_images_refused": CuratedKind(
        "This model of {provider} does not read images. Your next messages will be sent without "
        "them: ask your question again, or switch to another model."
    ),
    "cloud_tools_refused": CuratedKind(
        "This model of {provider} does not use tools. Your next messages will be sent without "
        "them: ask your question again, or switch to another model."
    ),
    "cloud_image_rejected": CuratedKind(
        "{provider} refused an image of this conversation, for its size or its format: Details "
        "says which. Take back the message that carries it and send a smaller one or a PNG, or "
        "switch to another model."
    ),
    "cloud_stopped": CuratedKind(
        "The provider's safety system stopped the answer here. Rephrase your question, or switch "
        "to another model.",
        error=False,
    ),
    "cloud_effort_changed": CuratedKind(
        "This model does not offer the reasoning effort chosen here, so {provider} used another "
        "one.",
        error=False,
    ),
    "cloud_declined": CuratedKind(
        "The provider's safety system declined to answer. Rephrase your question, or switch to "
        "another model.",
        error=False,
    ),
    # No answer text (#554). Normal answers, not
    # failures: a failed turn is persisted without its reasoning, which is
    # exactly what explains these. ``length``: cut mid-reasoning (the line
    # never names the removed Max Tokens control); ``stop``: the model closed
    # its turn without writing an answer.
    # Under what the model wrote (``finish_reason`` ``length``), on every engine.
    "answer_too_long": CuratedKind(
        "The answer stops here: there was no room to write more at once. Ask for the rest to go "
        "on.",
        error=False,
    ),
    "empty_answer_length": CuratedKind(
        "Generation stopped during reasoning, before an answer was written. "
        "Send a follow-up asking for the final answer directly, or lower the reasoning effort.",
        error=False,
    ),
    "empty_answer_stop": CuratedKind(
        "The model finished its turn without writing an answer. "
        "Send a follow-up asking it to continue.",
        error=False,
    ),
    # The same after a tool was called, asked for once more in vain (#90): the
    # files the shell changed stay changed, if any.
    "empty_answer_after_tools": CuratedKind(
        "The model called its tools, then finished its turn without writing an answer. "
        "Anything they changed is kept. Send a follow-up asking what it did or found.",
        error=False,
    ),
    # A tool call that never came whole, told once and written again so: not
    # run. A normal line, its trace kept: earlier steps may have run.
    "tool_call_cut": CuratedKind(
        "The model's last tool call was cut before its end or could not be read, so it was not "
        "run. Anything done before it is kept. Ask for the rest in smaller steps.",
        error=False,
    ),
}


def _checked_params(kind: str, params: dict) -> dict:
    spec = CURATED_KINDS[kind]
    if set(params) != set(spec.params):
        raise ValueError(f"Curated kind {kind} takes {sorted(spec.params)}, got {sorted(params)}")
    return dict(params)


def _english_line(kind: str, params: dict) -> str:
    return CURATED_KINDS[kind].template.format(**_checked_params(kind, params))


def curated_text(kind: str, **params: int | str) -> str:
    """The English line of ``kind`` with its numbers, sentinel-prefixed for a
    failed turn."""
    text = _english_line(kind, params)
    return f"{ERROR_SENTINEL} {text}" if CURATED_KINDS[kind].error else text


def curated_answer(kind: str, **params: int | str) -> dict:
    """The answer event of a curated turn: the English line and its trace.

    ``curated: True`` marks a failed kind (it rides to the wire ``error``
    event, where the renderer logs it at WARNING instead of ERROR); an
    empty-answer line is a normal answer and carries only ``curated_error``.
    """
    spec = CURATED_KINDS[kind]
    event: dict = {
        "t": "answer",
        "text": curated_text(kind, **params),
        CURATED_ERROR_EVENT: {
            "kind": kind,
            "params": _checked_params(kind, params),
            "text": _english_line(kind, params),
        },
    }
    if spec.error:
        event["curated"] = True
    return event


def curated_trace_event(curated_error: dict) -> dict:
    """The trace event persisted for a curated turn's ``curated_error``."""
    return {
        "t": CURATED_ERROR_EVENT,
        "kind": curated_error["kind"],
        "params": dict(curated_error.get("params") or {}),
        "text": curated_error["text"],
    }
