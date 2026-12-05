"""Static strict-alternation detection via chat-template probing.

A conversation can hold several user messages in a row: the queued messages
the settle put back after a reload or a quit
(``src.domains.conversations.queue``), then the next question. Some chat
templates reject that outright: Gemma's and Mistral's raise ``Conversation
roles must alternate user/assistant/user/assistant/...``, which would fail the
next turn. This module detects it statically from the model's own chat template
(the exact template the local inference server renders), so the runner adds
``_AlternationSeparatorMiddleware`` -- an empty assistant message between two
user messages, in the request only -- for those models alone; every other model
receives its messages exactly as before.

Mirrors ``engines.system_role_capability``: the engine's
``_load_capability_tokenizer`` seam (local files only, never a download), any
object exposing ``apply_chat_template``, a verdict cached per (engine, path).
Differential by design: strict only when ``[user]`` renders, ``[user, user]``
raises, and ``[user, assistant "", user]`` renders -- the separator is what
fixes it. Any other outcome (a template that cannot render at all, one the
separator does not fix, no template) is "not strict": nothing is inserted.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Union

from src.core.logging import logger

_USER = [{"role": "user", "content": "hi"}]
_USER_USER = [
    {"role": "user", "content": "hi"},
    {"role": "user", "content": "there"},
]
_USER_SEPARATED = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": ""},
    {"role": "user", "content": "there"},
]


def _renders(tokenizer: Any, messages: list) -> bool:
    try:
        tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    except Exception:
        return False
    return True


def tokenizer_requires_alternation(tokenizer: Any) -> bool:
    """Return True iff ``tokenizer``'s chat template rejects two user
    messages in a row and accepts them with an empty assistant message
    between them.

    Graceful by design: False (insert nothing, the request unchanged) unless
    two consecutive user messages *specifically* break an otherwise
    renderable template that the separator repairs.
    """
    if not _renders(tokenizer, _USER):
        # Cannot render even the trivial case: not an alternation signal.
        return False
    if _renders(tokenizer, _USER_USER):
        return False
    return _renders(tokenizer, _USER_SEPARATED)


@lru_cache(maxsize=64)
def _cached(engine_name: str, local_path: str) -> bool:
    from src.core import config

    engine = config.LLM_Engine
    try:
        tokenizer = engine._load_capability_tokenizer(local_path)
    except Exception:
        logger.warning(
            f"[{engine_name}] alternation detection: could not load a tokenizer "
            f"for {local_path}; assuming the model accepts consecutive user messages",
            exc_info=True,
        )
        return False
    if tokenizer is None:
        return False
    strict = tokenizer_requires_alternation(tokenizer)
    if strict:
        logger.info(
            f"[{engine_name}] {local_path} requires strict user/assistant alternation: "
            f"consecutive user messages are separated by an empty answer in its requests"
        )
    return strict


def reset_alternation_cache() -> None:
    """Drop the memoized verdicts (tests; a swapped artifact keeps its path)."""
    _cached.cache_clear()


def model_requires_alternation(local_path: Union[str, Path, None]) -> bool:
    """Whether the model at ``local_path`` requires strict user/assistant
    alternation.

    Cached per (engine, path): the probe loads only the tokenizer/template
    files (never the weights, never from the network), and the result is
    stable for a given artifact, so a chat turn pays it at most once per
    model. False when the model cannot be probed: only a positively detected
    strict template makes the runner separate consecutive user messages.
    """
    from src.core import config

    if not local_path:
        return False
    engine = getattr(config, "LLM_Engine", None)
    engine_name = getattr(engine, "__name__", "engine") if engine else "engine"
    return _cached(engine_name, str(local_path))
