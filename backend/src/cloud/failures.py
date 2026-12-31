"""What went wrong with a provider, in the app's words.

``failure_of`` turns whatever a provider's client raised into a
``CloudCallException`` whose ``kind`` is one of the constants below. It reads
attributes only (``status_code``, ``body``), so it takes the errors of both
SDKs, of LangChain's wrappers, of the HTTP libraries, and those a stream
carries once it has started, which have a type or a code but no useful status.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from src.agents.overflow import CLOUD_CONTEXT_OVERFLOW, parse_context_overflow
from src.core.error_detail import clean_detail
from src.core.exceptions import CloudCallException

KEY_REFUSED = "cloud_key_refused"
KEY_UNAVAILABLE = "cloud_key_unavailable"
NOT_ALLOWED = "cloud_not_allowed"
NO_CREDIT = "cloud_no_credit"
RATE_LIMITED = "cloud_rate_limited"
OVERLOADED = "cloud_overloaded"
UNREACHABLE = "cloud_unreachable"
CUT = "cloud_cut"
WRONG_ADDRESS = "cloud_wrong_address"
MODEL_GONE = "cloud_model_gone"
IMAGES_REFUSED = "cloud_images_refused"
IMAGE_REJECTED = "cloud_image_rejected"
TOOLS_REFUSED = "cloud_tools_refused"
CONTEXT_OVERFLOW = CLOUD_CONTEXT_OVERFLOW
REFUSED = "cloud_request_refused"

# The failures the next message can expect not to meet again.
TRANSIENT = frozenset({RATE_LIMITED, OVERLOADED, UNREACHABLE, CUT})

# What an error type or code says when no status came with it.
_STATUS_OF_TYPE = {
    "authentication_error": 401,
    "invalid_api_key": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "rate_limit_exceeded": 429,
    "api_error": 500,
    "timeout_error": 504,
    "overloaded_error": 529,
}
# The other types and codes that speak of the request, not of the service:
# ``invalid_prompt``, ``image_too_large``, ``context_length_exceeded``...
_OF_THE_REQUEST = re.compile(r"^(invalid|unsupported)_|image|context_length")
# In the code or the type of an error, never in its sentence: OpenAI's
# ``credit_balance_exhausted``, ``insufficient_quota``, ``project_spend_limit_exceeded``...
_NO_CREDIT = re.compile(r"credit|balance|quota|billing|spend_limit|usage_limit", re.IGNORECASE)
_LOW_CREDIT_SENTENCE = "credit balance is too low"
# A model that takes no image, in the words of the services: "does not support
# image input", "No endpoints found that support image input", "is not a multimodal
# model", "image_url is only supported by certain models", "unknown variant
# `image_url`", and llama-server's "image input is not supported".
_NO_IMAGES = re.compile(
    r"(\bnot|n't|no endpoints found that) support\w*( \w+)? "
    r"(images?|image_url|vision|multimodal)\b"
    r"(?! (types?|format|size|dimension|media|mime|file|encod|urls?\b"
    r"|(larg|bigg|great|wid|high)er|over|above|exceed|of|with|more)\w*)"
    r"|\bimage(s|_url)?\W*( inputs?| content)? (is|are) not (supported|enabled|allowed)"
    r"|\bnot an? (multimodal|vision)\b"
    r"|image_url\W* is only supported by|unknown variant \W?image_url",
    re.IGNORECASE,
)
# One image it does not take, for its size or its format.
_BAD_IMAGE = re.compile(
    r"(?=.*\bimages?\b).*(exceed|too (large|big|many|small)|dimension|pixel|could not process"
    r"|(larg|bigg|great)er than|\bover \d|invalid|unsupported|format|mime|image types?"
    r"|media.type|decod|parse|empty)",
    re.IGNORECASE | re.DOTALL,
)
# A 404 about the model, not about the address or the API it is served by.
_MODEL_GONE = re.compile(r"\bmodels?\b(?!.*\b(only supported in|v1/\w+|endpoint)\b)", re.I | re.S)
# Ollama: "does not support tools"; OpenRouter: "No endpoints found that support
# tool use"; vLLM: '"auto" tool choice requires --enable-auto-tool-choice'.
_TOOLS = re.compile(
    r"support\w*\b.{0,20}\b(tools?|functions?)\b|tool choice requires", re.IGNORECASE
)
# What a sentence says right before the name of a field, if anything.
_FIELD_NEXT = (
    r"(?:^|\b(?:parameter|field|argument|name|body|support|accept|allow|unsupported)s?\b)\W*"
)
_OVERFLOW = re.compile(
    r"maximum context length|prompt is too long|context.{0,20}exceed|exceed.{0,20}context",
    re.IGNORECASE,
)
_LIMIT_FIGURES = (
    re.compile(r"maximum context length (?:is|of) (\d+)"),
    re.compile(r"tokens > (\d+) maximum"),
    re.compile(r"context limit:.*> (\d+)"),
)
_PROMPT_FIGURES = (
    re.compile(r"prompt is too long: (\d+) tokens"),
    re.compile(r"(?:resulted in|requested(?: about)?) (\d+)"),
)


class Refusal_Answer(Exception):
    """An answer that is an error, read without an SDK: ``failure_of`` reads it
    as one of theirs."""

    def __init__(self, status_code: Optional[int], body: Any):
        super().__init__()
        self.status_code = status_code
        self.body = body


def failure_of(
    exc: BaseException,
    *,
    key: Optional[str] = None,
    has_images: bool = False,
    has_tools: bool = False,
    optional_fields: Iterable[str] = (),
) -> Optional[CloudCallException]:
    """The failure ``exc`` stands for; None when it is not one of a provider or
    of the way to it (a bug of the app stays what it is).

    ``key`` is taken out of the provider's sentence (some quote it back),
    ``has_images`` and ``has_tools`` say the request carried some, and ``optional_fields`` are
    those of the request the app can do without."""
    if isinstance(exc, CloudCallException):
        return exc
    error = _error_body(exc)
    code, kind_name = str(error.get("code") or ""), str(error.get("type") or "")
    sentence = str(error.get("message") or error.get("detail") or getattr(exc, "message", "") or "")
    status = _status_of(exc, code, kind_name)
    message = _readable(sentence, key)
    if status is None:
        # No answer at all: the network, a timeout, a stream cut midway.
        return CloudCallException(UNREACHABLE, message) if _is_network(exc) else None

    overflow = parse_context_overflow(exc)
    if overflow is not None or _is_overflow(status, code, sentence):
        return CloudCallException(
            CONTEXT_OVERFLOW,
            message,
            http_status=status,
            prompt_tokens=getattr(overflow, "prompt_tokens", None)
            or _figure(_PROMPT_FIGURES, sentence),
            context_tokens=getattr(overflow, "context_tokens", None)
            or _figure(_LIMIT_FIGURES, sentence),
        )
    kind = _kind_of(status, code, kind_name, sentence, has_images, has_tools)
    refused = None
    if kind == REFUSED:
        refused = _refused_field(error.get("param"), code, sentence, optional_fields)
    return CloudCallException(kind, message, http_status=status, refused_field=refused)


def _is_network(exc: BaseException) -> bool:
    """An error of the HTTP libraries, or the SDKs' name for one."""
    if isinstance(exc, OSError):  # TimeoutError included
        return True
    return any(
        cls.__module__.split(".")[0] in ("httpx", "httpx2", "httpcore", "httpcore2")
        or cls.__name__ == "APIConnectionError"
        for cls in type(exc).__mro__
    )


def _kind_of(
    status: int, code: str, type_name: str, sentence: str, has_images: bool, has_tools: bool
) -> str:
    if status == 402 or _LOW_CREDIT_SENTENCE in sentence.lower():
        return NO_CREDIT
    if status == 429:
        spent = _NO_CREDIT.search(code) or _NO_CREDIT.search(type_name)
        return NO_CREDIT if spent else RATE_LIMITED
    if status == 401:
        return KEY_REFUSED
    if status == 403:
        return NOT_ALLOWED
    if has_tools and status in (400, 404, 422) and _TOOLS.search(sentence):
        return TOOLS_REFUSED
    if has_images and _NO_IMAGES.search(sentence):
        # Whatever the status: llama-server says it with a 500.
        return IMAGES_REFUSED
    if status == 404:
        known = code == "model_not_found" or _MODEL_GONE.search(sentence)
        return MODEL_GONE if known else WRONG_ADDRESS
    if status >= 500:
        return OVERLOADED
    if status == 408 or 300 <= status < 400:
        # A redirect is never followed: the key would go with it.
        return UNREACHABLE
    said = f"{sentence} {code.replace('_', ' ')}"
    if has_images and "tool_use" not in sentence and _BAD_IMAGE.search(said):
        return IMAGE_REJECTED
    return REFUSED


def _error_body(exc: BaseException) -> dict:
    """The provider's error object: ``{"error": {...}}``, or the object itself
    (the OpenAI client takes it out of its envelope), else empty."""
    body = getattr(exc, "body", None)
    if isinstance(body, list) and body:
        body = body[0]
    if not isinstance(body, dict):
        return {}
    inner = body.get("error")
    if isinstance(inner, str):
        return {"message": inner}
    return inner if isinstance(inner, dict) else body


def _status_of(exc: BaseException, code: str, type_name: str) -> Optional[int]:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status >= 300:
        return status
    # An error inside a stream that had started with a 200.
    if code.isdigit() and 400 <= int(code) < 600:
        return int(code)
    said = _STATUS_OF_TYPE.get(type_name) or _STATUS_OF_TYPE.get(code)
    if said:
        return said
    if _NO_CREDIT.search(code) or _NO_CREDIT.search(type_name):
        return 402
    if _OF_THE_REQUEST.search(type_name) or _OF_THE_REQUEST.search(code):
        return 400
    return 500 if type_name or code else None


def _is_overflow(status: int, code: str, sentence: str) -> bool:
    if code == "context_length_exceeded":
        return True
    return status in (400, 413, 422) and bool(_OVERFLOW.search(sentence))


def _figure(patterns: Iterable[re.Pattern], sentence: str) -> Optional[int]:
    for pattern in patterns:
        found = pattern.search(sentence)
        if found:
            return int(found.group(1))
    return None


def _refused_field(param: object, code: str, sentence: str, fields: Iterable[str]) -> Optional[str]:
    """The one of ``fields`` a refusal is about: by its code
    (``invalid_encrypted_content``), else by the field it points at, which may
    be another one, else by its sentence. There, a name that is a word too
    (``include``, ``reasoning``, ``temperature``) counts only where a field is
    named (``_FIELD_NEXT``)."""
    words = {name for name in fields if re.fullmatch(r"[a-z]+", name)}
    for name in fields:
        if name not in words and name in code:
            return name
    if isinstance(param, str) and param:
        for name in fields:
            inside = name not in words and param.endswith(f".{name}")
            if param == name or param.startswith((f"{name}.", f"{name}[")) or inside:
                return name
        return None
    for name in fields:
        before = _FIELD_NEXT if name in words else r"\b"
        if re.search(rf"{before}{re.escape(name)}\b", sentence):
            return name
    return None


def _readable(sentence: str, key: Optional[str]) -> str:
    return clean_detail(sentence.replace(key, "***") if key else sentence)
