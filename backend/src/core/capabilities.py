"""The app's capabilities and the capability of each event type it emits.

An internal registry: no module of the app imports it, so no route serves it
and Diagnostics does not show it. The test suite reads it, against
``backend/tests/quality/coverage.json``, the one machine source of the
capability plan (each capability, its release, its state, the pull request
that activates it and the end-to-end scenarios that prove it):

- ``APP_CAPABILITIES`` names the capabilities this code has: exactly the
  ``active`` entries of ``coverage.json`` (``tests/test_capabilities_coverage.py``
  holds the two together, both ways). A ``planned`` capability is not here.
- ``EVENT_CAPABILITIES`` maps every event type (the ``"t"`` of an event of the
  conversation NDJSON stream, or of an answer's stored trace) to
  ``BASE`` or to the capability it belongs to.
  ``tests/test_event_registry.py`` reads ``src`` and fails on an event type
  emitted but missing here, or listed here but emitted nowhere.

How to add a capability, an event type or a route: ``docs/dev/contracts.md``.
"""

# What belongs to no tracked capability: the app as it stood before the
# capability plan, and whatever later change is not part of one.
BASE = "base"

APP_CAPABILITIES: frozenset[str] = frozenset(
    {
        "agent_memory",
        "cloud_models",
        "agent_skills",
        "edit_message",
        "image_memory",
        "mcp",
        "mid_turn_insert",
        "model_recommendations",
        "model_update",
        "regenerate_any_answer",
        "shell",
        "take_back_last",
        "tool_permissions",
        "tool_result_memory",
    }
)

EVENT_CAPABILITIES: dict[str, str] = {
    # The streams (and, for most, the stored trace).
    "answer": BASE,
    # Pre-tool narration leaving the answer for the reasoning (#297): the
    # streams only, stored as a ``thinking`` event.
    "answer_retracted": BASE,
    "compaction": BASE,
    "done": BASE,
    "error": BASE,
    "memory_reload": BASE,
    "memory_warning": BASE,
    "thinking": BASE,
    "tool_call": BASE,
    "tool_result": BASE,
    "turn": BASE,
    # The messages that slipped into the answer at a tool boundary (#798).
    "user_injected": "mid_turn_insert",
    # An approval card (stream and trace) and its decision (#902).
    "approval_request": "tool_permissions",
    "approval_decision": "tool_permissions",
    # The MCP servers a turn went without (#543).
    "mcp_unavailable": "mcp",
    # The stored trace only.
    "curated_error": BASE,
    "error_detail": BASE,
    "notice": BASE,
    "truncated": BASE,
}
