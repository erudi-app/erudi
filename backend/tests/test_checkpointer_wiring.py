"""P3 — checkpointer wiring: LangGraph's strict msgpack deserialization is the
default.

``open_checkpointer`` serves every test of ``test_checkpoint_history.py``
and ``test_checkpoint_prune.py`` (whose
``test_the_conversation_reloads_intact_and_goes_on_after_the_prune`` reopens
the saver as after a restart); where its tables land is held by
``test_db_schema_snapshot.py``; ``get_checkpointer``, the dependency that
hands ``app.state.checkpointer`` to the conversation endpoints, is what the
endpoint tests of ``test_compact_endpoint.py`` read the thread through.
"""

import os

import pytest

pytestmark = pytest.mark.unit


def test_strict_msgpack_env_default_is_set():
    from src.core import config  # noqa: F401  (import sets the env default)

    assert os.environ.get("LANGGRAPH_STRICT_MSGPACK") == "true"
