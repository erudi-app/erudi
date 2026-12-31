"""The chat clients of the cloud providers: one per protocol, none per provider.

``build_cloud_chat_model`` is the cloud half of the chat model factory
(``src.agents.model_factory``). Both clients carry the behaviours every model
call has (``chat_model.erudi_client``) over a thin layer of their own:

* **one shape of message**. The Anthropic client turns each event into the
  chunk a local model gives: text as a string, tool call chunks, the reasoning
  in ``additional_kwargs["reasoning_content"]``, a ``finish_reason``. The
  runner, the conversation's thread and the next model, whatever it is, read
  the same thing;
* **Anthropic's thinking blocks never go back.** Their signature holds every
  message before them, and the app rewrites the history (compaction, messages
  taken back, notes on what was stopped); a request without any is valid;
* **``reasoning_content`` goes back to the provider that wrote it**, on the
  OpenAI side: some (DeepSeek) refuse a conversation with tools without it;
* **a field the provider refuses is given up**. The fields of ``_OPTIONAL``
  differ from one compatible service, or one model, to the next. A 400 that
  names one, before any text, sends the request again without it, and the
  choice holds for that model until the app quits;
* **every failure is a ``CloudCallException``**, raised ``from None``: the
  SDKs' own hold the request, and its headers the key.
"""

from __future__ import annotations

import contextlib
from functools import lru_cache
from typing import Any, Optional

from src.agents.chat_model import erudi_client
from src.agents.image_costs import ImagePricer
from src.agents.reasoning_effort import EffortPlan
from src.agents.reasoning_stream import REASONING_KWARG, extract_reasoning_delta
from src.agents.token_accounting import messages_have_images
from src.cloud import reachability
from src.cloud.failures import UNREACHABLE, failure_of
from src.cloud.http import SILENCE_S, async_client
from src.cloud.model import CloudModel
from src.core.logging import logger
from src.entities.Provider import PROTOCOL_ANTHROPIC, PROTOCOL_OPENAI

# The output of a model whose provider does not say how much it can write:
# Anthropic's API requires a figure.
DEFAULT_OUTPUT_TOKENS = 8192
# A title's. A model that reasons first would stop before its first word on the
# dozen tokens a local one gets with its reasoning off.
TITLE_OUTPUT_TOKENS = 2048

# Retries of a request the provider did not start to answer (429, 5xx, a
# connection lost), with the delay it asks for: the SDKs' own.
MAX_RETRIES = 2

# The provider whose reasoning a message holds, beside the reasoning itself.
REASONING_FROM_KWARG = "reasoning_provider"

# The request fields the app can do without, by protocol. ``reasoning_content``
# is one of the messages' (``_pass_reasoning_back``).
_OPTIONAL = {
    PROTOCOL_OPENAI: (
        "stream_options",
        "reasoning_effort",
        "temperature",
        "top_p",
        REASONING_KWARG,
    ),
    PROTOCOL_ANTHROPIC: ("cache_control", "thinking", "output_config"),
}
# What each (address, model) refused so far, until the app quits.
_given_up: dict[tuple, set] = {}

_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}


def _cloud_wire(base):
    """``base`` with the request and the failures of a cloud provider."""

    class Cloud_Wire(base):
        cloud: Any = None
        cloud_key: Any = None

        def _fields_given_up(self) -> set:
            return _given_up.setdefault((self.cloud.base_url, self.cloud.model), set())

        async def _astream(self, messages, *args, **kwargs):
            tagged = False
            tried: set = set()
            while True:
                started = False
                try:
                    async with contextlib.aclosing(
                        super()._astream(messages, *args, **kwargs)
                    ) as stream:
                        async for chunk in stream:
                            started = True
                            extra = chunk.message.additional_kwargs
                            if extra.get(REASONING_KWARG) and not tagged:
                                # Once: merging the chunks joins their strings.
                                tagged = True
                                extra[REASONING_FROM_KWARG] = str(self.cloud.provider_id)
                            yield chunk
                    reachability.note(self.cloud.provider_id, True)
                    return
                except Exception as exc:
                    failure = failure_of(
                        exc,
                        key=self.cloud_key,
                        has_images=messages_have_images(messages),
                        has_tools=bool(kwargs.get("tools")),
                        optional_fields=_OPTIONAL[self.cloud.protocol],
                    )
                    if failure is None:
                        raise
                reachability.note(self.cloud.provider_id, failure.kind != UNREACHABLE)
                field = failure.refused_field
                if started or field is None or field in tried:
                    raise failure from None
                tried.add(field)
                # Given up; or, refused while it was given up, sent again.
                self._fields_given_up().symmetric_difference_update({field})
                logger.info(
                    f"Provider {self.cloud.provider_id} refused the field {field}; "
                    f"asking again without the disagreement: model={self.cloud.model}"
                )

        def _get_request_payload(self, input_, *, stop=None, **kwargs):
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            for name in self._fields_given_up():
                payload.pop(name, None)
            return payload

    return Cloud_Wire


@lru_cache(maxsize=1)
def _openai_class():
    from langchain_openai import ChatOpenAI

    class Erudi_Cloud_OpenAI(erudi_client(_cloud_wire(ChatOpenAI))):
        """The client of an OpenAI-compatible provider."""

        def _get_request_payload(self, input_, *, stop=None, **kwargs):
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            self._pass_reasoning_back(self._convert_input(input_).to_messages(), payload)
            return payload

        def _pass_reasoning_back(self, messages: list, payload: dict) -> None:
            """Its own reasoning to the provider that wrote some, on every
            answer of the conversation (empty where it wrote none). A provider
            that asks for the field when nothing says it wrote any
            (a conversation begun with another model), or that refuses it, is
            in ``_fields_given_up`` with it."""
            own = str(self.cloud.provider_id)
            written = [m.additional_kwargs.get(REASONING_FROM_KWARG) == own for m in messages]
            if any(written) is (REASONING_KWARG in self._fields_given_up()):
                return
            for message, mine, sent in zip(messages, written, payload["messages"]):
                if sent.get("role") == "assistant":
                    sent[REASONING_KWARG] = (
                        message.additional_kwargs.get(REASONING_KWARG, "") if mine else ""
                    )

        def _convert_chunk_to_generation_chunk(
            self, chunk, default_chunk_class, base_generation_info
        ):
            """The reasoning some services stream beside the text, which
            LangChain drops, kept as a local server's is."""
            generation_chunk = super()._convert_chunk_to_generation_chunk(
                chunk, default_chunk_class, base_generation_info
            )
            reasoning = extract_reasoning_delta(chunk)
            if generation_chunk is not None and reasoning:
                generation_chunk.message.additional_kwargs[REASONING_KWARG] = reasoning
            return generation_chunk

    return Erudi_Cloud_OpenAI


@lru_cache(maxsize=1)
def _anthropic_class():
    from functools import cached_property

    import anthropic
    import httpx2
    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import AIMessageChunk

    class Erudi_Cloud_Anthropic(erudi_client(_cloud_wire(ChatAnthropic))):
        """The client of an Anthropic-compatible provider."""

        @property
        def model_name(self) -> str:
            return self.model

        @cached_property
        def _async_client(self):
            key = self.anthropic_api_key.get_secret_value()
            return anthropic.AsyncAnthropic(
                api_key=key,
                base_url=self.anthropic_api_url,
                max_retries=self.max_retries,
                http_client=async_client(httpx2),
                # The SDK sends the key as a bearer token; many compatible
                # services read only this header, and Anthropic reads either.
                default_headers={"x-api-key": key},
            )

        def _make_message_chunk_from_anthropic_event(self, event, **kwargs):
            chunk, block = super()._make_message_chunk_from_anthropic_event(event, **kwargs)
            return (None if chunk is None else self._plain(chunk)), block

        @staticmethod
        def _plain(chunk) -> Optional[AIMessageChunk]:
            """``chunk`` in the shape of a local model's; None when it holds
            nothing (a thinking block's signature, an opening block)."""
            blocks = chunk.content if isinstance(chunk.content, list) else []
            text = chunk.content if isinstance(chunk.content, str) else ""
            text += "".join(b.get("text") or "" for b in blocks if b.get("type") == "text")
            thinking = "".join(b.get("thinking") or "" for b in blocks)
            stop = chunk.response_metadata.get("stop_reason")
            finish = {"finish_reason": _FINISH_REASONS.get(stop, stop)} if stop else {}
            if not (text or thinking or chunk.tool_call_chunks or chunk.usage_metadata or finish):
                return None
            return AIMessageChunk(
                content=text,
                additional_kwargs={REASONING_KWARG: thinking} if thinking else {},
                tool_call_chunks=chunk.tool_call_chunks,
                usage_metadata=chunk.usage_metadata,
                response_metadata=finish,
                chunk_position=chunk.chunk_position,
            )

    return Erudi_Cloud_Anthropic


def build_cloud_chat_model(
    cloud: CloudModel,
    key: Optional[str],
    *,
    sampling: Optional[dict] = None,
    effort_plan: Optional[EffortPlan] = None,
    title: bool = False,
    call_log_label: Optional[str] = None,
):
    """The client of ``cloud``. ``sampling`` holds the settings the user moved
    (``temperature``, ``top_p``); ``title`` is a one-shot call whose output is
    a few words."""
    # Never empty: both SDKs would look for a key in the user's environment.
    key = key or "no-key"
    common = dict(
        cloud=cloud,
        cloud_key=key,
        model=cloud.model,
        max_retries=MAX_RETRIES,
        effective_context_tokens=cloud.window,
        silence_budget_s=SILENCE_S,
        image_pricer=ImagePricer(None),
        call_log_label=call_log_label,
        streaming=True,
        stream_usage=True,
    )
    effort = effort_plan.wire_effort if effort_plan is not None else None
    logger.info(
        f"Cloud model: provider={cloud.provider_id}, protocol={cloud.protocol}, "
        f"model={cloud.model}, effort={effort or 'unset'}, "
        f"sampling={sorted(sampling) if sampling else 'unset'}, title={title}"
    )
    if cloud.protocol == PROTOCOL_ANTHROPIC:
        most = cloud.facts.get("max_output_tokens") or DEFAULT_OUTPUT_TOKENS
        extra: dict = {}
        level = _anthropic_effort(effort, cloud.facts.get("effort_levels"))
        if level:
            extra["output_config"] = {"effort": level}
        if cloud.facts.get("adaptive_thinking"):
            # Shown as it is thought; by default the recent models hide it.
            extra["thinking"] = {"type": "adaptive", "display": "summarized"}
        return _anthropic_class()(
            **common,
            api_key=key,
            base_url=cloud.base_url,
            max_tokens=min(most, TITLE_OUTPUT_TOKENS) if title else most,
            auto_output_budget=not title,
            output_cap=most,
            model_kwargs={"cache_control": {"type": "ephemeral"}},
            **extra,
        )

    import httpx

    return _openai_class()(
        **common,
        api_key=key,
        base_url=cloud.base_url,
        openai_proxy=None,
        http_async_client=async_client(httpx),
        # No figure: the provider's own maximum.
        max_tokens=TITLE_OUTPUT_TOKENS if title else None,
        auto_output_budget=False,
        reasoning_effort=effort,
        use_responses_api=False,
        output_version="v0",
        stream_chunk_timeout=None,
        **(sampling or {}),
    )


def _anthropic_effort(effort: Optional[str], levels: Optional[list]) -> Optional[str]:
    """``effort`` among the levels the model takes (None: not said, so asked
    for as it is); its recent models always reason, so ``none`` is their least."""
    if effort is None or levels == []:
        return None
    if effort == "none":
        return "low"
    return effort if levels is None or effort in levels else "high"
