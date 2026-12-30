r"""Tool-call JSON whose only fault is a backslash JSON does not know.

A shell command is full of backslashes (``find . \( -name x \)``, ``\$``,
``{} \;``), and a small model copies them into its call as they are, where
JSON wants them doubled. The whole call is then invalid JSON and is lost.

``loads_with_shell_escapes`` reads JSON strictly first, so valid JSON is never
touched. Only when that fails, the text is known to hold raw shell, and is
read strictly once more with its backslashes taken as a shell's: any other
fault still raises. In that second reading:

* a backslash JSON does not know is itself, and so is the one of ``\b``,
  ``\f`` and ``\/``: a command holds a word boundary or sed's escaped slash,
  never a backspace, a form feed or a slash escaped for JSON;
* ``\\``, ``\"``, ``\n``, ``\r``, ``\t`` and ``\uXXXX`` keep JSON's meaning. A
  ``\u`` without its four digits is a cut code point, refused;
* ``\'`` is what bash would need for the model's meaning (``_bash_quotes``).

Imported by the MLX child too (``src.engines._mlx_vlm_server_runner``): it
must import nothing of ``src``.
"""

from __future__ import annotations

import json
import re
from typing import Any

# One escape at a time, so the second backslash of ``\\(`` opens none.
_ESCAPE = re.compile(r"\\(u[0-9a-fA-F]{4}|.)", re.DOTALL)
_KEPT = frozenset('"\\nrtu')
# Stands for ``\'`` between the two halves of a repair (a private code point:
# no character of any language).
_QUOTE = "\ue000"
_BEFORE_A_WORD = frozenset(" \t\n=(;|&`")


def with_shell_escapes(text: str) -> str:
    """JSON ``text`` with its backslashes taken as a shell's. What is parsed
    from it goes through ``shell_quotes_read``. ``text`` itself when nothing
    in it is to be repaired."""
    if _QUOTE in text:
        return text

    def read(match: re.Match) -> str:
        if match[1] == "'":
            return _QUOTE
        return match[0] if match[1][0] in _KEPT else "\\" + match[0]

    return _ESCAPE.sub(read, text)


def _bash_quotes(command: str) -> str:
    r"""``command`` with each ``\'`` the model wrote read in its place:

    * inside double quotes, where bash would print the backslash: a quote;
    * a pair that opens at the start of a word (``rm \'my file\'``, escaped as
      in a Python string): the quotes the model means, since bash would read
      two names there;
    * anywhere else (``'it'\''s'``, ``it\'s``, ``$'it\'s'``): bash's own ``\'``.
    """
    out: list = []
    quoted = ""  # the quote the scan stands in: ' " $' or _QUOTE
    at = 0
    while at < len(command):
        c = command[at]
        if c == _QUOTE:
            opens = at == 0 or command[at - 1] in _BEFORE_A_WORD
            if quoted == '"':
                out.append("'")
            elif quoted == _QUOTE:
                out.append("'")
                quoted = ""
            elif not quoted and opens and _QUOTE in command[at + 1 :]:
                out.append("'")
                quoted = _QUOTE
            else:
                out.append("\\'")
                quoted = "" if quoted == "'" else quoted
        elif c == "\\" and quoted in ("", '"', "$'") and command[at + 1 : at + 2] != _QUOTE:
            out.append(command[at : at + 2])
            at += 1
        else:
            if quoted:
                quoted = "" if c == quoted[-1] else quoted
            elif c == '"':
                quoted = c
            elif c == "'":
                quoted = "$'" if command[at - 1 : at] == "$" else c
            out.append(c)
        at += 1
    return "".join(out)


def shell_quotes_read(value: Any) -> Any:
    """``value``, parsed from ``with_shell_escapes``'s text, whole."""
    if isinstance(value, str):
        return _bash_quotes(value) if _QUOTE in value else value
    if isinstance(value, dict):
        return {k: shell_quotes_read(v) for k, v in value.items()}
    if isinstance(value, list):
        return [shell_quotes_read(v) for v in value]
    return value


def loads_with_shell_escapes(text: str) -> Any:
    """``json.loads``, forgiving that one fault (``ValueError`` otherwise)."""
    try:
        return json.loads(text)
    except ValueError:
        repaired = with_shell_escapes(text)
        if repaired == text:
            raise
        return shell_quotes_read(json.loads(repaired))
