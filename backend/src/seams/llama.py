"""The llama-server seams: the chat child and the embedding child (Windows/Linux).

Both replace ``[llama-server]`` with a JSON array of strings, the command of a
test double (``python mock_server.py ...``), and keep every flag the real spawn
passes after it: the double sees the argv the binary would, security flags
included. Neither looks the binary up, so a smoke artifact without one still
spawns.

* ``ERUDI_MOCK_INFERENCE_ARGV``: the chat child (``BaseLlamaCppEngine``);
* ``ERUDI_MOCK_EMBEDDER_ARGV``: the KB embedding child (``llama_embedder``).

A value that is not a non-empty JSON array of non-empty strings fails the
spawn with an ``EngineException`` naming the variable: a misconfigured smoke
run must say so, never fall back to a binary the artifact may not carry.
"""

from __future__ import annotations

import json
from typing import List, Optional

from src.core.build_flags import MOCK_EMBEDDER_ARGV, MOCK_INFERENCE_ARGV
from src.core.exceptions import EngineException
from src.core.logging import logger
from src.seams import read_seam


def _argv_prefix(name: str) -> Optional[List[str]]:
    raw = read_seam(name, warn=logger.warning)
    if raw is None:
        return None
    try:
        prefix = json.loads(raw)
    except ValueError as exc:
        raise EngineException(
            message=f"{name} is not valid JSON: it must be a JSON array of strings",
            trace=f"{type(exc).__name__}: {exc}",
        ) from exc
    if (
        not isinstance(prefix, list)
        or not prefix
        or not all(isinstance(item, str) and item for item in prefix)
    ):
        raise EngineException(message=f"{name} must be a non-empty JSON array of non-empty strings")
    # The variable's name only: its value (a path) never reaches the log.
    logger.info(f"Inference mock seam {name}: spawning its command in place of llama-server")
    return prefix


def mock_inference_prefix() -> Optional[List[str]]:
    """The chat child's command prefix under the seam, or ``None`` (real binary)."""
    return _argv_prefix(MOCK_INFERENCE_ARGV)


def mock_embedder_command() -> Optional[List[str]]:
    """The embedding child's command under the seam, or ``None`` (real binary)."""
    return _argv_prefix(MOCK_EMBEDDER_ARGV)
