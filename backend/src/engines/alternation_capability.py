"""Static strict-alternation detection via chat-template probing, rule by rule.

A conversation can hold several user messages in a row -- the queued messages
the settle put back after a reload or a quit
(``src.domains.conversations.queue``), then the next question; a message
slipped into an answer at a tool boundary, then a second one -- and a user
message right after a tool result (the slipped message, #798, or a new turn
after a take-back left the thread on a tool result). Some chat templates
reject that outright: Gemma's and Mistral's raise ``Conversation roles must
alternate user/assistant/user/assistant/...``, which would fail the next model
call. This module detects it statically from the model's own chat template
(the exact template the local inference server renders), so the runner adds
``_AlternationSeparatorMiddleware`` -- an empty assistant message where a rule
needs one, in the request only -- for those models alone; every other model
receives its messages exactly as before.

Mirrors ``engines.system_role_capability``: the engine's
``_load_capability_tokenizer`` seam (local files only, never a download), any
object exposing ``apply_chat_template``, a verdict cached per (engine, path).
Differential by design, each rule on its own:

* ``user_user`` (an empty answer between two user messages in a row):
  ``[user]`` renders, ``[user, user]`` raises, ``[user, assistant "", user]``
  renders;
* ``tool_user`` (an empty answer between a tool result and the user message
  after it): ``[user, call, tool]`` renders, ``[user, call, tool, user]``
  raises, ``[user, call, tool, assistant "", user]`` renders. The tool call's
  id has nine alphanumeric characters, the strictest rule seen (Mistral v0.3
  raises on any other length).

Any other outcome (a template that cannot render the rule's base at all, one
the separator does not fix, no template) leaves the rule out: nothing is
inserted for it.
"""

from __future__ import annotations


from pathlib import Path
from typing import Any, Dict, Tuple, Union

from src.core.logging import logger

# The rules, as ``_AlternationSeparatorMiddleware`` applies them.
USER_USER = "user_user"
TOOL_USER = "tool_user"

_CALL_ID = "abcdefghi"
_CALL = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "id": _CALL_ID,
            "type": "function",
            "function": {"name": "calculator", "arguments": {"expression": "6*7"}},
        }
    ],
}
_RESULT = {"role": "tool", "tool_call_id": _CALL_ID, "name": "calculator", "content": "42"}
_SEPARATOR = {"role": "assistant", "content": ""}
_FIRST = {"role": "user", "content": "hi"}
_NEXT = {"role": "user", "content": "there"}

# Per rule: (the base that must render, the same plus the next user message,
# which must raise, the same with the separator before it, which must render).
_PROBES = {
    USER_USER: ([_FIRST], [_FIRST, _NEXT], [_FIRST, _SEPARATOR, _NEXT]),
    TOOL_USER: (
        [_FIRST, _CALL, _RESULT],
        [_FIRST, _CALL, _RESULT, _NEXT],
        [_FIRST, _CALL, _RESULT, _SEPARATOR, _NEXT],
    ),
}


def _renders(tokenizer: Any, messages: list) -> bool:
    try:
        tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    except Exception:
        return False
    return True


def tokenizer_alternation_rules(tokenizer: Any) -> frozenset:
    """The separator rules ``tokenizer``'s chat template needs: each rule
    whose junction specifically breaks an otherwise renderable request, and
    which the separator repairs. Graceful by design: a rule is left out
    (nothing inserted for it) on any other outcome."""
    rules = set()
    for rule, (base, joined, separated) in _PROBES.items():
        if (
            _renders(tokenizer, base)
            and not _renders(tokenizer, joined)
            and _renders(tokenizer, separated)
        ):
            rules.add(rule)
    return frozenset(rules)


# The verdicts of the templates that could be read, per (engine, path). A
# load that failed, or that found no template, is not kept: it may be
# transient (an artifact being written, a GGUF header read that failed, which
# ``load_gguf_chat_template`` reports as no template), and the next turn
# probes again.
#
# The template is loaded here on its own, not shared with the system-role
# probe (``engines.system_role_capability``): each probe keeps its boolean
# only, and sharing the load would mean keeping the loaded tokenizer (an HF
# tokenizer of several MB on MLX) in memory for every model. The cost is one
# more template load per model and process -- a GGUF header read, or a
# tokenizer read from the local MLX folder -- on its first turn only.
_verdicts: Dict[Tuple[str, str], frozenset] = {}


def _verdict(engine_name: str, local_path: str) -> frozenset:
    key = (engine_name, local_path)
    if key in _verdicts:
        return _verdicts[key]
    from src.core import config

    engine = config.LLM_Engine
    try:
        tokenizer = engine._load_capability_tokenizer(local_path)
    except Exception:
        logger.warning(
            f"[{engine_name}] alternation detection: could not load a tokenizer "
            f"for {local_path}; assuming the model accepts consecutive user messages "
            f"for this turn",
            exc_info=True,
        )
        return frozenset()
    if tokenizer is None:
        return frozenset()
    rules = tokenizer_alternation_rules(tokenizer)
    if rules:
        logger.info(
            f"[{engine_name}] {local_path} requires strict user/assistant alternation: "
            f"an empty answer is put in its requests for {', '.join(sorted(rules))}"
        )
    _verdicts[key] = rules
    return rules


def reset_alternation_cache() -> None:
    """Drop the memoized verdicts (tests; a swapped artifact keeps its path)."""
    _verdicts.clear()


def model_alternation_rules(local_path: Union[str, Path, None]) -> frozenset:
    """The separator rules the model at ``local_path`` needs
    (``USER_USER``, ``TOOL_USER``), empty when its template takes any order.

    Cached per (engine, path): the probe loads only the tokenizer/template
    files (never the weights, never from the network), and the result is
    stable for a given artifact, so a chat turn pays it at most once per
    model. Empty when the model cannot be probed, and then not cached (the
    next turn probes again): only a positively detected rule makes the
    runner separate anything.
    """
    from src.core import config

    if not local_path:
        return frozenset()
    engine = getattr(config, "LLM_Engine", None)
    engine_name = getattr(engine, "__name__", "engine") if engine else "engine"
    return _verdict(engine_name, str(local_path))
