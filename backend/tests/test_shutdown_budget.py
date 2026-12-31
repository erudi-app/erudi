"""The shutdown budget shared with Electron (#817).

Electron asks the backend to stop (stdin closed, or SIGTERM), waits, and kills
the process tree when the wait runs out. When that wait was shorter than the
backend's own drain, a long answer was still streaming when Windows'
``taskkill /F /T`` fell: no answer saved, no clean database stop, a crash
recovery at the next start. The numbers on both sides are pinned in one
table, ``fixtures/shutdown_budget.json``, which the Electron side is checked
against too (``frontend/src/utils/backendShutdown.test.js``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import run
from src.agents.runner import INTERRUPTED_WRITE_TIMEOUT_S
from src.core import api
from src.database.catalog_refresh import CATALOG_REFRESH_STOP_SECONDS
from src.core.child_stop import CHILD_KILL_TIMEOUT_S, CHILD_STOP_TIMEOUT_S
from src.domains.conversations.checkpoint_prunes import CHECKPOINT_PRUNE_CANCEL_SECONDS
from src.domains.conversations.ephemeral import SHUTDOWN_PURGE_SECONDS
from src.engines.mlx_child_log import DISCARD_RETRY_S
from src.mcp_client import hub, stdio
from src.shell.mirrors import SHELL_MIRROR_DRAIN_SECONDS
from src.ingestion.chunking import REAPER_JOIN_TIMEOUT_S

pytestmark = pytest.mark.unit

_BUDGET = json.loads(
    (Path(__file__).parent / "fixtures" / "shutdown_budget.json").read_text(encoding="utf-8")
)
_BACKEND = _BUDGET["backend"]
_ELECTRON_GRACE_S = _BUDGET["electron"]["backend_shutdown_grace_ms"] / 1000

# The joins of the lifespan's child stops: the inference child and the
# Knowledge Base embedding child (each: the stop signal, then the kill, then
# the deletion of its log files, retried while Windows still holds one), and
# the e5 tokenizer's reaper.
_CHILD_JOINS_S = (
    2 * (CHILD_STOP_TIMEOUT_S + CHILD_KILL_TIMEOUT_S + DISCARD_RETRY_S) + REAPER_JOIN_TIMEOUT_S
)


def test_the_backend_values_are_the_table_s():
    assert run._STDIN_POLL_SECONDS == _BACKEND["stdin_poll_seconds"]
    assert run.GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS == _BACKEND["graceful_shutdown_timeout_seconds"]
    assert api.CONVERSATION_WORK_STOP_SECONDS == _BACKEND["conversation_work_stop_seconds"]
    assert api.LOAD_STOP_TIMEOUT_SECONDS == _BACKEND["load_stop_seconds"]
    assert CHECKPOINT_PRUNE_CANCEL_SECONDS == _BACKEND["checkpoint_prune_cancel_seconds"]
    assert SHELL_MIRROR_DRAIN_SECONDS == _BACKEND["shell_mirror_drain_seconds"]
    assert CATALOG_REFRESH_STOP_SECONDS == _BACKEND["catalog_refresh_stop_seconds"]
    assert hub.MCP_STOP_SECONDS == _BACKEND["mcp_stop_seconds"]
    assert run.LIFESPAN_START_MARGIN_SECONDS == _BACKEND["lifespan_start_margin_seconds"]
    assert run.SHUTDOWN_HARD_LIMIT_SECONDS == _BACKEND["shutdown_hard_limit_seconds"]
    assert run.EXIT_GRACE_SECONDS == _BACKEND["exit_grace_seconds"]
    assert DISCARD_RETRY_S == _BACKEND["child_log_discard_seconds"]


def test_a_clean_shutdown_fits_inside_the_backend_s_own_hard_limit():
    """Every bounded wait of a shutdown, end to end, ends before the launcher
    gives up on its own (which may cost a crash recovery)."""
    clean = (
        run._STDIN_POLL_SECONDS
        # A model load in progress is told to stop with the request
        # (``run.request_shutdown``), and the lifespan waits for it at most
        # ``LOAD_STOP_TIMEOUT_SECONDS`` from that moment (#818): it runs
        # beside uvicorn's wait, the conversation drain and the downloads.
        # The checkpoint prune is cancelled as the lifespan shutdown begins,
        # after uvicorn's wait, and waited for at most
        # ``CHECKPOINT_PRUNE_CANCEL_SECONDS`` from then (#815): beside the
        # conversation drain and the downloads.
        + max(
            run.GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS
            + api.CONVERSATION_WORK_STOP_SECONDS
            + api.DOWNLOAD_STOP_TIMEOUT_SECONDS,
            api.LOAD_STOP_TIMEOUT_SECONDS,
            run.GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS + CHECKPOINT_PRUNE_CANCEL_SECONDS,
        )
        + SHUTDOWN_PURGE_SECONDS
        + _CHILD_JOINS_S
        + _BACKEND["postgres_stop_seconds"]
    )
    assert clean < run.SHUTDOWN_HARD_LIMIT_SECONDS


def test_a_local_mcp_server_is_gone_within_the_bound_of_them_all():
    """They stop side by side, each through its three waits."""
    one = stdio.LEAVE_TIMEOUT_S + stdio.TERM_TIMEOUT_S + stdio.KILL_TIMEOUT_S
    assert one < hub.MCP_STOP_SECONDS


def test_the_mcp_servers_never_lengthen_a_clean_shutdown():
    """They stop beside the conversation drain (#543), whose bound is longer."""
    assert hub.MCP_STOP_SECONDS <= api.CONVERSATION_WORK_STOP_SECONDS


def test_the_shell_mirror_drain_never_lengthens_a_clean_shutdown():
    """It is waited for beside the KB embedder's stop, whose bound (the stop
    signal, the kill, the log deletion) is longer: it adds nothing."""
    assert SHELL_MIRROR_DRAIN_SECONDS <= (
        CHILD_STOP_TIMEOUT_S + CHILD_KILL_TIMEOUT_S + DISCARD_RETRY_S
    )


def test_the_load_stop_never_lengthens_a_clean_shutdown():
    """Its bound runs from the stop request, which comes before uvicorn's
    wait and the conversation drain: shorter than those, it adds nothing."""
    assert api.LOAD_STOP_TIMEOUT_SECONDS <= (
        run.GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS + api.CONVERSATION_WORK_STOP_SECONDS
    )


def test_the_prune_cancel_never_lengthens_a_clean_shutdown():
    """Its bound runs from the cancel request, the start of the lifespan
    shutdown, which the conversation drain follows: shorter than the drain,
    it adds nothing."""
    assert CHECKPOINT_PRUNE_CANCEL_SECONDS <= api.CONVERSATION_WORK_STOP_SECONDS


def test_the_catalog_refresh_stop_never_lengthens_a_clean_shutdown():
    """Its bound runs from the start of the lifespan shutdown too, beside the
    conversation drain (#403)."""
    assert CATALOG_REFRESH_STOP_SECONDS <= api.CONVERSATION_WORK_STOP_SECONDS


def test_a_loop_that_never_starts_its_shutdown_is_given_up_well_before_the_hard_limit():
    """uvicorn starts the lifespan shutdown at most its graceful timeout after
    the request; past it and the margin, the loop is stuck and the launcher
    leaves (``run.wait_for_server``) instead of waiting for the hard limit."""
    assert run.LIFESPAN_START_LIMIT_SECONDS == (
        run.GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS + run.LIFESPAN_START_MARGIN_SECONDS
    )
    assert (
        run._STDIN_POLL_SECONDS + run.LIFESPAN_START_LIMIT_SECONDS + run.EXIT_GRACE_SECONDS
        < run.SHUTDOWN_HARD_LIMIT_SECONDS / 4
    )


def test_an_interrupted_turn_closes_its_thread_inside_the_conversation_work_wait():
    assert INTERRUPTED_WRITE_TIMEOUT_S < api.CONVERSATION_WORK_STOP_SECONDS


def test_electron_waits_longer_than_the_backend_can_take_to_exit():
    """The backend's outer bound: the stdin poll that sees the request, the
    hard limit, then the exit deadline armed after it. Electron's wait is
    longer, with a margin for process scheduling."""
    backend_outer_bound = (
        _BACKEND["stdin_poll_seconds"]
        + _BACKEND["shutdown_hard_limit_seconds"]
        + _BACKEND["exit_grace_seconds"]
    )
    assert _ELECTRON_GRACE_S >= backend_outer_bound + 2


async def test_the_shutdown_waits_for_the_mirror_drain_beside_the_embedder(monkeypatch):
    """S1 (round 2): the drain runs beside the KB embedder's stop and is
    awaited to its end, even when the embedder stops at once."""
    import asyncio

    drained = []

    async def slow_drain():
        await asyncio.sleep(0.2)
        drained.append(True)

    monkeypatch.setattr(api, "drain_shell_mirrors", slow_drain)
    monkeypatch.setattr(api, "shutdown_embedder", lambda: None)

    await api._stop_kb_embedder_and_drain_mirrors()

    assert drained == [True]
