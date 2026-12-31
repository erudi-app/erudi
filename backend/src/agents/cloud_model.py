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
* **what a model thought goes back to the provider that wrote it**, on the
  OpenAI side: ``reasoning_content``, which some (DeepSeek) refuse a
  conversation with tools without, and the encrypted reasoning of the
  Responses API, within the answer under way (``openai_responses``);
* **a value the provider refuses is given up**. The fields of ``_OPTIONAL``
  differ from one compatible service, or one model, to the next. A 400 that
  names one, before any text, sends the request again without it, and the
  choice holds for that value of that field on that model until the app quits:
  a model that refuses the effort ``none`` still gets ``high``. A title learns
  nothing, its request is unlike a conversation's;
* **an answer has an end**. A stream that stops without saying why was cut
  (``CUT``), and one that says nothing at all is not of this type of API
  (``WRONG_ADDRESS``);
* **every failure is a ``CloudCallException``**, raised ``from None``: the
  SDKs' own hold the request, and its headers the key.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Optional

from pydantic import SecretStr

from src.agents.chat_model import erudi_client
from src.agents.image_costs import ImagePricer
from src.agents.openai_responses import Events, frozen, give_items_back, items_to_give_back
from src.agents.reasoning_effort import EffortPlan
from src.agents.reasoning_stream import REASONING_KWARG, extract_reasoning_delta
from src.agents.token_accounting import messages_have_images
from src.cloud import reachability
from src.cloud.failures import CUT, UNREACHABLE, WRONG_ADDRESS, failure_of
from src.cloud.http import SILENCE_S, async_client
from src.cloud.model import CloudModel
from src.core.exceptions import CloudCallException
from src.core.logging import logger
from src.entities.Provider import PROTOCOL_ANTHROPIC, PROTOCOL_OPENAI

# The output of a model whose provider does not say how much it can write:
# Anthropic's API requires a figure.
DEFAULT_OUTPUT_TOKENS = 8192
# A title's. A model that reasons first would stop before its first word on the
# dozen tokens a local one gets with its reasoning off.
TITLE_OUTPUT_TOKENS = 2048

# What the SDKs are given for a key: they look for one in the user's environment
# without it. The real one is set on each request by ``src.cloud.http``.
_NO_KEY = "set-by-erudi"

# Retries of a request the provider did not start to answer (429, 5xx, a
# connection lost), with the delay it asks for: the SDKs' own.
MAX_RETRIES = 2

# The provider whose reasoning a message holds, beside the reasoning itself.
REASONING_FROM_KWARG = "reasoning_provider"

# The request fields the app can do without, by API; a dot goes inside one. The
# two that are of the messages, not of the request, are in ``_shape``.
_RESPONSES = "responses"
_ITEMS = "encrypted_content"
_OPTIONAL = {
    PROTOCOL_OPENAI: (
        "stream_options",
        "reasoning_effort",
        "temperature",
        "top_p",
        "max_tokens",
        REASONING_KWARG,
    ),
    _RESPONSES: (
        "reasoning.summary",
        "reasoning.effort",
        "reasoning",
        "include",
        "temperature",
        "top_p",
        "max_output_tokens",
        _ITEMS,
    ),
    PROTOCOL_ANTHROPIC: ("cache_control", "thinking", "output_config"),
}
_EFFORT_FIELDS = ("reasoning_effort", "reasoning.effort", "output_config")
# What each (address, model) refused so far, ``{(field, value)}``, until the app
# quits; the value ``_MISSING`` for a field it wants.
_refused: dict[tuple, set] = {}
_MISSING = "missing"


@dataclass
class _Attempt:
    """One request: the (field, value) pairs left out of it, those it carried,
    and whether it was written at all."""

    left_out: set
    carried: dict = field(default_factory=dict)
    written: bool = False


def _leave_out(payload: dict, name: str, attempt: _Attempt) -> bool:
    """Take ``name`` off when its value was refused; else note what it carries."""
    *outer, last = name.split(".")
    holder = payload.get(outer[0]) if outer else payload
    if not isinstance(holder, dict) or last not in holder:
        return False
    value = frozen(holder[last])
    if (name, value) not in attempt.left_out:
        attempt.carried[name] = value
        return False
    del holder[last]
    if outer and not holder:
        del payload[outer[0]]
    return True


_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}


# What the SDKs and LangChain raise on an answer that is not one: a login page,
# JSON where a stream should be, an event without its fields.
_UNREADABLE = (ValueError, KeyError, TypeError, AttributeError, IndexError)


def _finish_reason(chunk: Any) -> Optional[str]:
    return (chunk.generation_info or {}).get("finish_reason") or (
        chunk.message.response_metadata.get("finish_reason")
    )


def _images_after_results(messages: list) -> list:
    """Chat completions take no image in a tool's result: those of a step's
    results follow them, in a message of the user."""
    out: list = []
    waiting: list = []
    for message in [*messages, None]:
        of_a_tool = message is not None and message.get("role") == "tool"
        if waiting and not of_a_tool:
            note = {"type": "text", "text": "[The images of the tool results above.]"}
            out.append({"role": "user", "content": [note, *waiting]})
            waiting = []
        if of_a_tool and isinstance(message["content"], list):
            images = [part for part in message["content"] if part.get("type") == "image_url"]
            waiting += images
            texts = [part for part in message["content"] if part not in images]
            message = {**message, "content": texts}
        if message is not None:
            out.append(message)
    return out


def _cloud_wire(base):
    """``base`` with the request and the failures of a cloud provider."""

    class Cloud_Wire(base):
        cloud: Any = None
        cloud_key: Optional[SecretStr] = None
        learns: bool = True
        # The level the user chose is not the one the model was asked for.
        effort_changed: bool = False

        @property
        def _optional(self) -> tuple:
            return _OPTIONAL[_RESPONSES if self.cloud.speaks_responses else self.cloud.protocol]

        async def _astream(self, messages, *args, **kwargs):
            known = _refused.setdefault((self.cloud.base_url, self.cloud.model), set())
            left_out: set = set()
            while True:
                attempt = _Attempt(known | left_out)
                said, finished, tagged = False, False, False
                try:
                    async with contextlib.aclosing(
                        super()._astream(messages, *args, attempt=attempt, **kwargs)
                    ) as stream:
                        async for chunk in stream:
                            said = True
                            finished = finished or _finish_reason(chunk) is not None
                            extra = chunk.message.additional_kwargs
                            if extra.get(REASONING_KWARG) and not tagged:
                                # Once: merging the chunks joins their strings.
                                tagged = True
                                extra[REASONING_FROM_KWARG] = str(self.cloud.provider_id)
                            yield chunk
                    if finished:
                        reachability.note(self.cloud.provider_id, True)
                        return
                    failure = CloudCallException(CUT if said else WRONG_ADDRESS, "")
                except Exception as exc:
                    failure = self._failure_of(exc, messages, kwargs, attempt, said)
                    if failure is None:
                        raise
                reachability.note(self.cloud.provider_id, failure.kind != UNREACHABLE)
                name = failure.refused_field
                pair = (name, attempt.carried.get(name, _MISSING))
                if said or name is None or pair in attempt.left_out:
                    raise failure from None
                left_out.add(pair)
                if self.learns:
                    known.add(pair)
                logger.info(
                    f"Provider {self.cloud.provider_id} refused a value of the field {name}; "
                    f"asking again without it: model={self.cloud.model}"
                )

        def _failure_of(self, exc, messages, kwargs, attempt, said):
            failure = failure_of(
                exc,
                key=self.cloud_key.get_secret_value() if self.cloud_key else None,
                has_images=messages_have_images(messages),
                has_tools=bool(kwargs.get("tools")),
                optional_fields=self._optional,
            )
            if failure is None and attempt.written and isinstance(exc, _UNREADABLE):
                logger.warning(
                    f"Provider {self.cloud.provider_id} gave an answer that cannot be read: "
                    f"{type(exc).__name__}, model={self.cloud.model}"
                )
                failure = CloudCallException(WRONG_ADDRESS, "")
            if said and failure is not None and failure.kind in (UNREACHABLE, WRONG_ADDRESS):
                return CloudCallException(CUT, failure.message if failure.said else "")
            return failure

        def _get_request_payload(self, input_, *, stop=None, attempt=None, **kwargs):
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            attempt = attempt or _Attempt(set())
            self._shape(self._convert_input(input_).to_messages(), payload, attempt)
            for name in self._optional:
                if _leave_out(payload, name, attempt) and name in _EFFORT_FIELDS:
                    self.effort_changed = True
            attempt.written = True
            return payload

        def _shape(self, messages: list, payload: dict, attempt: _Attempt) -> None:
            """What the protocol adds to the request LangChain writes."""

    return Cloud_Wire


@lru_cache(maxsize=1)
def _openai_class():
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk
    from langchain_openai import ChatOpenAI

    class Openai_Events(ChatOpenAI):
        """``ChatOpenAI`` whose Responses answers are read by ``Events``."""

        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            if not self.use_responses_api:
                async with contextlib.aclosing(
                    super()._astream(messages, stop=stop, run_manager=run_manager, **kwargs)
                ) as chunks:
                    async for chunk in chunks:
                        yield chunk
                return
            payload = self._get_request_payload(messages, stop=stop, stream=True, **kwargs)
            events = Events(self._origin)
            async with await self.root_async_client.responses.create(**payload) as stream:
                async for event in stream:
                    fields = events.read(event)
                    if fields is not None:
                        yield ChatGenerationChunk(
                            message=AIMessageChunk(**{"content": "", **fields})
                        )

    class Erudi_Cloud_OpenAI(erudi_client(_cloud_wire(Openai_Events))):
        """The client of an OpenAI-compatible provider."""

        def _shape(self, messages: list, payload: dict, attempt: _Attempt) -> None:
            if self.cloud.speaks_responses:
                for tool in payload.get("tools") or []:
                    # Strict by default there, which makes every parameter required.
                    tool.setdefault("strict", False)
                items = items_to_give_back(messages, self._origin)
                if items and (_ITEMS, frozen(items)) not in attempt.left_out:
                    attempt.carried[_ITEMS] = frozen(items)
                    give_items_back(payload["input"], items)
                return
            if "max_completion_tokens" in payload:
                # The name every compatible service knows.
                payload["max_tokens"] = payload.pop("max_completion_tokens")
            self._pass_reasoning_back(messages, payload, attempt)
            payload["messages"] = _images_after_results(payload["messages"])

        @property
        def _origin(self) -> str:
            return f"{self.cloud.provider_id}:{self.cloud.model}"

        def _pass_reasoning_back(self, messages: list, payload: dict, attempt: _Attempt) -> None:
            """Its own reasoning to the provider that wrote some, on every
            answer of the conversation (empty where it wrote none), and to one
            that asked for the field when nothing says it wrote any (a
            conversation begun with another model)."""
            own = str(self.cloud.provider_id)
            written = [m.additional_kwargs.get(REASONING_FROM_KWARG) == own for m in messages]
            wanted = any(written) or (REASONING_KWARG, _MISSING) in attempt.left_out
            if not wanted or (REASONING_KWARG, "sent") in attempt.left_out:
                return
            attempt.carried[REASONING_KWARG] = "sent"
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
            return anthropic.AsyncAnthropic(
                api_key=_NO_KEY,
                base_url=self.anthropic_api_url,
                max_retries=self.max_retries,
                http_client=async_client(
                    httpx2,
                    self.cloud.base_url,
                    self.cloud.protocol,
                    self.cloud_key.get_secret_value() if self.cloud_key else None,
                ),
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
    secret = SecretStr(key) if key else None
    common = dict(
        cloud=cloud,
        cloud_key=secret,
        learns=not title,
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
            api_key=_NO_KEY,
            base_url=cloud.base_url,
            max_tokens=min(most, TITLE_OUTPUT_TOKENS) if title else most,
            auto_output_budget=not title,
            output_cap=most,
            model_kwargs={"cache_control": {"type": "ephemeral"}},
            effort_changed=not title and level != effort,
            **extra,
        )

    import httpx

    return _openai_class()(
        **common,
        api_key=_NO_KEY,
        base_url=cloud.base_url,
        openai_proxy=None,
        http_async_client=async_client(httpx, cloud.base_url, cloud.protocol, key),
        # No figure: the provider's own maximum.
        max_tokens=TITLE_OUTPUT_TOKENS if title else None,
        auto_output_budget=False,
        **_openai_reasoning(cloud, effort),
        output_version="v0",
        stream_chunk_timeout=None,
        **(sampling or {}),
    )


def _openai_reasoning(cloud: CloudModel, effort: Optional[str]) -> dict:
    if not cloud.speaks_responses:
        return {"reasoning_effort": effort, "use_responses_api": False}
    asked = {"effort": effort} if effort else {}
    return {
        "reasoning": {**asked, "summary": "auto"},
        "include": ["reasoning.encrypted_content"],
        "store": False,
        "use_responses_api": True,
    }


def _anthropic_effort(effort: Optional[str], levels: Optional[list]) -> Optional[str]:
    """``effort`` among the levels the model takes (None: not said, so asked
    for as it is); its recent models always reason, so ``none`` is their least."""
    if effort is None or levels == []:
        return None
    if effort == "none":
        return "low"
    return effort if levels is None or effort in levels else "high"
