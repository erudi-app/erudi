"""Context-overflow detection for the two local engines' wire errors (PR-G).

Both llama-server and mlx_vlm.server reject an over-budget prompt with an
HTTP 400 that reaches the LangChain client as an ``openai.BadRequestError``.
This module parses that specific failure out of the generic 400 space so the
runner can surface an honest, numbers-carrying turn instead of the catch-all
error sentinel -- never a silent truncation or shift of the conversation.

Two wire shapes (established evidence):

- llama-server: the error body is JSON,
  ``{"error": {"type": "exceed_context_size_error", "n_prompt_tokens": N,
  "n_ctx": W, ...}}``. Discriminate STRICTLY on ``type`` -- none of
  langchain's overflow-detection substrings match this message, and the
  message text itself is not a stable contract.
- mlx_vlm.server (spawned with the context-window chantier's
  ``--max-kv-size``): a detail string like ``"Request needs 5037 context
  tokens (5029 prompt + 8 max generation), but MAX_KV_SIZE is 4096."``,
  parsed defensively with regexes; an unparseable variant still counts as
  overflow when the ``MAX_KV_SIZE`` marker is present, since the marker is
  the stable part of the contract and the wording around it is not.

Two consumers, both reading the same parse:

- the runner, which turns an overflow into the curated, numbers-carrying turn,
  "this message alone" when the request would still not fit without its
  history (``alone_share``, which the chat client attaches to the error), or
  "the steps of this answer" when only the turn's tool rounds make it so
  (``message_share``);
- ``chat_model.preflight_retry_budget``, which reads the MLX shape's
  ``prompt_only_tokens`` to retry a call the engine rejected only because the
  output budget was sized from an estimate that under-counted the prompt.

Import-light and duck-typed on purpose: this module never imports ``openai``
or ``langchain`` -- it reads ``exc.body`` (when present) and falls back to
``str(exc)``, so it stays a plain, fast, unit-testable module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Optional

# The kind of a cloud provider's overflow (``src.cloud.failures``), which its
# client already parsed.
CLOUD_CONTEXT_OVERFLOW = "cloud_context_overflow"
_LLAMA_OVERFLOW_TYPE = "exceed_context_size_error"
_MLX_MARKER = "MAX_KV_SIZE"
# The attribute the chat client sets on an overflow error before it re-raises
# it: the share of the rejected request that is not its history
# (``token_accounting.alone_share``), read back into
# ``ContextOverflow.alone_share``.
ALONE_SHARE_ATTR = "erudi_alone_share"
# The same share without the current turn's tool rounds
# (``ContextOverflow.message_share``).
MESSAGE_SHARE_ATTR = "erudi_message_share"
_MLX_NEEDS_PATTERN = re.compile(r"Request needs (\d+) context tokens")
_MLX_LIMIT_PATTERN = re.compile(r"MAX_KV_SIZE is (\d+)")
_MLX_PROMPT_PATTERN = re.compile(r"\((\d+) prompt")


@dataclass(frozen=True)
class ContextOverflow:
    """A parsed context-overflow failure.

    Either field may be ``None`` when the wire error matched (the failure IS
    a context overflow) but its numbers didn't parse -- callers degrade to a
    numberless message rather than treat that as "not an overflow".
    """

    prompt_tokens: Optional[int]
    context_tokens: Optional[int]
    # The prompt ALONE, without the generation budget that was requested
    # alongside it -- mlx_vlm.server breaks the two out ("5037 context tokens
    # (5029 prompt + 8 max generation)") and only that engine rejects on this
    # axis. It is the one EXACT prompt count anything in the backend ever
    # sees, which is what lets the output budget retry a rejected call with a
    # figure instead of a guess (``chat_model.preflight_retry_budget``).
    # ``None`` for the llama shape and for an MLX variant without the
    # breakdown; the user-facing message uses ``prompt_tokens`` either way.
    prompt_only_tokens: Optional[int] = None
    # The share of the rejected request that is NOT its history -- the system
    # prompt, the tool schemas, the last user message and the current turn's
    # tool round after it, over the whole request, both weighed by one
    # estimator -- as the chat client estimated it at call time
    # (``token_accounting.alone_share``, ``ALONE_SHARE_ATTR`` on the error). ``None`` when the
    # error did not come through that client or the request had no user
    # message.
    alone_share: Optional[float] = None
    # The same share without that tool round: what the message itself takes
    # with the instructions. Equal to ``alone_share`` before any tool ran.
    message_share: Optional[float] = None


def parse_context_overflow(exc: object) -> Optional[ContextOverflow]:
    """``exc`` -> ``ContextOverflow`` iff it is one of the two known
    context-overflow wire shapes coming back from the local engines, or the
    overflow of a cloud provider, else ``None``.

    Defensive by construction: never raises on a malformed or unexpected
    exception shape (bad ``.body``, non-exception input), and never matches
    the llama shape on message text alone -- only the ``type`` field is a
    stable contract there.
    """
    overflow = None
    body = getattr(exc, "body", None)
    if getattr(exc, "kind", None) == CLOUD_CONTEXT_OVERFLOW:
        overflow = ContextOverflow(exc.prompt_tokens, exc.context_tokens)
    elif isinstance(body, dict):
        overflow = _parse_llama_body(body)
    if overflow is None:
        overflow = _parse_mlx_detail(str(exc))
    if overflow is None:
        return None
    return replace(
        overflow,
        alone_share=_share_on(exc, ALONE_SHARE_ATTR),
        message_share=_share_on(exc, MESSAGE_SHARE_ATTR),
    )


def _share_on(exc: object, attribute: str) -> Optional[float]:
    share = getattr(exc, attribute, None)
    return share if isinstance(share, float) and 0.0 < share <= 1.0 else None


def _parse_llama_body(body: dict) -> Optional[ContextOverflow]:
    # The openai SDK UNWRAPS the wire envelope before storing it: for a body
    # of ``{"error": {...}}`` it sets ``exc.body`` to the INNER error object
    # (openai/_client.py: ``data = body.get("error", body)``). So the common
    # shape here is the flat error dict; the enveloped form is kept as a
    # defensive fallback for any client path that skips the unwrap.
    error = body if body.get("type") == _LLAMA_OVERFLOW_TYPE else body.get("error")
    if not isinstance(error, dict):
        return None
    if error.get("type") != _LLAMA_OVERFLOW_TYPE:
        return None
    return ContextOverflow(
        prompt_tokens=_as_int(error.get("n_prompt_tokens")),
        context_tokens=_as_int(error.get("n_ctx")),
    )


def _parse_mlx_detail(text: str) -> Optional[ContextOverflow]:
    if _MLX_MARKER not in text:
        return None
    needs_match = _MLX_NEEDS_PATTERN.search(text)
    limit_match = _MLX_LIMIT_PATTERN.search(text)
    prompt_match = _MLX_PROMPT_PATTERN.search(text)
    return ContextOverflow(
        prompt_tokens=_as_int(needs_match.group(1)) if needs_match else None,
        context_tokens=_as_int(limit_match.group(1)) if limit_match else None,
        prompt_only_tokens=_as_int(prompt_match.group(1)) if prompt_match else None,
    )


def _as_int(value: object) -> Optional[int]:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
