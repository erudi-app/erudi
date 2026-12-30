r"""Tool-call JSON whose only fault is a backslash JSON does not know.

A shell command is full of backslashes (``find . \( -name x \)``, ``\$``,
``{} \;``), and a small model copies them into its call as they are, where
JSON wants them doubled. The whole call is then invalid JSON and is lost,
though nothing in it is ambiguous: such a backslash can only be itself.

``loads_with_shell_escapes`` reads JSON strictly first, so valid JSON is never
touched. Only when that fails, the backslashes that open no JSON escape are
doubled and the text is read strictly once more: any other fault still
raises. The escapes JSON knows (``\" \\ \/ \b \f \n \r \t \uXXXX``) keep their
meaning, and a ``\u`` without its four digits is a cut code point, refused.

Imported by the MLX child too (``src.engines._mlx_vlm_server_runner``): it
must import nothing of ``src``.
"""

from __future__ import annotations

import json
import re
from typing import Any

# One escape at a time, so the second backslash of ``\\(`` opens none.
_ESCAPE = re.compile(r"\\(u[0-9a-fA-F]{4}|.)", re.DOTALL)
_KNOWN = frozenset('"\\/bfnrtu')


def double_unknown_escapes(text: str) -> str:
    """``text`` with each backslash that opens no JSON escape doubled."""
    return _ESCAPE.sub(lambda m: m[0] if m[1][0] in _KNOWN else "\\" + m[0], text)


def loads_with_shell_escapes(text: str) -> Any:
    """``json.loads``, forgiving that one fault (``ValueError`` otherwise)."""
    try:
        return json.loads(text)
    except ValueError:
        doubled = double_unknown_escapes(text)
        if doubled == text:
            raise
        return json.loads(doubled)
