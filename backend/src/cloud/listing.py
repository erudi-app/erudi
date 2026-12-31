"""The models a provider offers: ``GET /v1/models``, read page by page.

Both protocols name the endpoint the same way and page it the same way
(``has_more``, ``last_id``). What an entry says of its model varies: the id
always, a date often, the window, the images or the effort levels sometimes,
each under the names below. What is not said stays None.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from src.cloud import failures
from src.cloud.http import async_client
from src.core.exceptions import CloudCallException
from src.database.catalog_classify import is_nonchat_task
from src.entities.Provider import PROTOCOL_ANTHROPIC

# How long reading a whole list may take.
TIMEOUT_S = 20.0
MAX_BYTES = 8 * 1024 * 1024
MAX_PAGES = 20
MAX_ID_CHARS = 200
ANTHROPIC_VERSION = "2026-10-21"

# The models of a new provider that the picker shows before the user chooses.
STARTING_MODELS = 5

_WINDOW_NAMES = (
    "max_input_tokens",
    "context_length",
    "context_window",
    "max_context_length",
    "max_model_len",
)
_OUTPUT_NAMES = ("max_tokens", "max_completion_tokens")
_EFFORT_LEVELS = ("low", "medium", "high", "xhigh")
# Services that list everything they host under one endpoint: what is not a
# chat model, by the words of its id.
_NOT_CHAT = re.compile(
    r"(^|[-_/.:])(embed\w*|tts|whisper|dall|image|images|audio|realtime|moderation|transcribe"
    r"|sora|video|babbage|davinci|instruct-0914|rerank\w*|ocr|guard|search-api)([-_/.:]|$)",
    re.IGNORECASE,
)
_NOT_JSON = object()
_DATED = re.compile(r"[-@:]?(\d{4}-\d{2}-\d{2}|\d{8})$")


@dataclass(frozen=True)
class ListedModel:
    """One model of a provider's list."""

    id: str
    name: str
    chat: bool = True
    released_at: Optional[int] = None
    context_length: Optional[int] = None
    max_output_tokens: Optional[int] = None
    images: Optional[bool] = None
    tools: Optional[bool] = None
    effort_levels: Optional[list] = None
    adaptive_thinking: Optional[bool] = None

    def facts(self) -> dict:
        """What the model's row keeps (``Llm.generation_hints``)."""
        known = asdict(self)
        for column in ("id", "name", "chat"):
            del known[column]
        return {name: value for name, value in known.items() if value is not None}


def models_url(base_url: str, protocol: str) -> str:
    return f"{base_url}/v1/models" if protocol == PROTOCOL_ANTHROPIC else f"{base_url}/models"


async def list_models(
    base_url: str, protocol: str, key: Optional[str]
) -> Optional[list[ListedModel]]:
    """The provider's models, or None when it has no such list (404, 405, JSON
    that is not one). Anything else that goes wrong is a
    ``CloudCallException``; what is not even JSON (a login page) is not this
    type of API."""
    import httpx

    try:
        client = async_client(httpx, base_url, protocol, key, silence_s=TIMEOUT_S)
        async with asyncio.timeout(TIMEOUT_S), client:
            entries = await _entries(client, models_url(base_url, protocol), protocol, key)
    except (TimeoutError, httpx.HTTPError) as exc:
        raise failures.failure_of(exc, key=key) from None
    if entries is None:
        return None
    models = {}
    for entry in entries:
        model = _model_of(entry)
        if model is not None:
            models.setdefault(model.id, model)
    return list(models.values())


async def _entries(client: Any, url: str, protocol: str, key: Optional[str]) -> Optional[list]:
    headers = {}
    params = {}
    if protocol == PROTOCOL_ANTHROPIC:
        headers["anthropic-version"] = ANTHROPIC_VERSION
        params["limit"] = "1000"
    cursor = "after_id" if protocol == PROTOCOL_ANTHROPIC else "after"
    entries: list = []
    for _page in range(MAX_PAGES):
        body = await _page_of(client, url, params, headers, key)
        page = body.get("data") if isinstance(body, dict) else body
        if not isinstance(page, list):
            return None
        entries += page
        last = body.get("last_id") if isinstance(body, dict) else None
        if not (isinstance(body, dict) and body.get("has_more") is True and last) or not page:
            break
        if params.get(cursor) == last:
            break
        params[cursor] = str(last)
    return entries


async def _page_of(client: Any, url: str, params: dict, headers: dict, key: Optional[str]) -> Any:
    async with client.stream("GET", url, params=params, headers=headers) as response:
        text = bytearray()
        async for chunk in response.aiter_bytes():
            text += chunk
            if len(text) > MAX_BYTES:
                raise CloudCallException(failures.REFUSED, "The list of models is too long.")
    try:
        body = json.loads(bytes(text))
    except (ValueError, RecursionError):
        body = _NOT_JSON
    if response.status_code in (404, 405):
        return None
    if body is _NOT_JSON and response.status_code < 300:
        raise CloudCallException(failures.WRONG_ADDRESS, "")
    if response.status_code != 200:
        raise failures.failure_of(
            failures.Refusal_Answer(response.status_code, body), key=key
        ) or CloudCallException(failures.WRONG_ADDRESS, "")
    return body


def starting_models(models: Iterable[ListedModel]) -> list[str]:
    """The ids a new provider starts with in the picker: its newest chat
    models, in its own order when it dates none. A dated copy of a model that
    is listed without its date is left out."""
    models = list(models)
    ids = {model.id for model in models}
    chat = [m for m in models if m.chat and not _is_dated_copy(m.id, ids)]
    chat.sort(key=lambda m: m.released_at or 0, reverse=True)
    return [model.id for model in chat[:STARTING_MODELS]]


def _is_dated_copy(model_id: str, ids: set) -> bool:
    undated = _DATED.sub("", model_id)
    return undated != model_id and undated in ids


def _model_of(entry: Any) -> Optional[ListedModel]:
    if not isinstance(entry, dict):
        return None
    model_id = entry.get("id")
    if not isinstance(model_id, str) or not model_id.isprintable():
        return None
    model_id = model_id.strip()
    if not 0 < len(model_id) <= MAX_ID_CHARS:
        return None
    capabilities = _object(entry.get("capabilities"))
    architecture = _object(entry.get("architecture"))
    best = _object(entry.get("top_provider"))
    return ListedModel(
        id=model_id,
        name=_name_of(entry, model_id),
        chat=_is_chat(model_id, capabilities, architecture),
        released_at=_date_of(entry),
        context_length=_first_count(entry, _WINDOW_NAMES) or _first_count(best, _WINDOW_NAMES),
        max_output_tokens=_first_count(entry, _OUTPUT_NAMES) or _first_count(best, _OUTPUT_NAMES),
        images=_first_verdict(
            _supported(capabilities.get("image_input")),
            _verdict(capabilities.get("vision")),
            _in_list(architecture.get("input_modalities"), "image"),
        ),
        tools=_first_verdict(
            _verdict(capabilities.get("function_calling")),
            _in_list(entry.get("supported_parameters"), "tools"),
        ),
        effort_levels=_effort_levels(capabilities.get("effort")),
        adaptive_thinking=_supported(
            _object(_object(capabilities.get("thinking")).get("types")).get("adaptive")
        ),
    )


def _name_of(entry: dict, model_id: str) -> str:
    for field in ("display_name", "name"):
        name = entry.get(field)
        if isinstance(name, str) and name.strip() and name.isprintable():
            return name.strip()[:MAX_ID_CHARS]
    return model_id


def _is_chat(model_id: str, capabilities: dict, architecture: dict) -> bool:
    declared = _first_verdict(
        _verdict(capabilities.get("completion_chat")),
        _in_list(architecture.get("output_modalities"), "text"),
    )
    if declared is not None:
        return declared
    return not _NOT_CHAT.search(model_id) and not is_nonchat_task(model_id)


def _date_of(entry: dict) -> Optional[int]:
    """Seconds since 1970, from ``created`` or ``created_at``; None for an
    unknown date, which some services write as 0."""
    for field in ("created", "created_at"):
        value = entry.get(field)
        if isinstance(value, str):
            try:
                date = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                continue
            value = (date if date.tzinfo else date.replace(tzinfo=timezone.utc)).timestamp()
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            # Some write 0, and a number JSON reads as infinite is no date either.
            if 0 < value < 2**40:
                return int(value)
    return None


def _effort_levels(effort: Any) -> Optional[list]:
    effort = _object(effort)
    if _supported(effort) is None:
        return None
    return [level for level in _EFFORT_LEVELS if _supported(effort.get(level))]


def _object(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _verdict(value: Any) -> Optional[bool]:
    return value if isinstance(value, bool) else None


def _supported(value: Any) -> Optional[bool]:
    return _verdict(_object(value).get("supported"))


def _in_list(values: Any, wanted: str) -> Optional[bool]:
    return wanted in values if isinstance(values, list) else None


def _first_verdict(*verdicts: Optional[bool]) -> Optional[bool]:
    return next((verdict for verdict in verdicts if verdict is not None), None)


def _first_count(entry: dict, names: Iterable[str]) -> Optional[int]:
    for name in names:
        value = entry.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and 0 < value < 2**31:
            return value
    return None
