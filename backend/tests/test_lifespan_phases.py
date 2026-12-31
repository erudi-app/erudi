"""The FastAPI lifespan's failure paths and its ephemeral sweeps.

Fully mocked: every heavy startup dependency is stubbed, so this never touches
a real Postgres cluster. It verifies that a failed startup is logged with its
traceback, that a background task's death is logged and its cancellation is
not, and that the ephemeral sweeps run while the checkpointer is open. The
order of the startup phases is held by ``test_engine_preference.py``. The
stubs here are shared with ``test_conversation_queue.py``.
"""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI

from src.core import api
from src.core import config


async def _no_sweep(_checkpointer):
    return None


class _FakeEngine:
    def start_cleanup_task(self):
        pass

    def stop_cleanup_task(self):
        pass

    def start_pressure_task(self):
        pass

    async def stop_pressure_task(self):
        pass

    def set_idle_unload_minutes(self, minutes):
        pass

    def cleanup(self):
        pass


class _FakeCheckpointerCM:
    async def __aenter__(self):
        return object()

    async def __aexit__(self, *exc):
        return False


@pytest.mark.unit
async def test_lifespan_logs_a_startup_failure_with_its_traceback(monkeypatch, caplog):
    """uvicorn reports a failed lifespan on stderr only; backend.log must carry
    the failure itself, at ERROR, with the traceback, before it propagates."""
    import logging

    handle = SimpleNamespace(
        sqlalchemy_url="postgresql+psycopg://x/erudi",
        psycopg_url="postgresql://x/erudi",
    )
    monkeypatch.setattr(api, "start_postgres", lambda *_: handle)
    monkeypatch.setattr(api, "stop_postgres", lambda *_: None)
    monkeypatch.setattr(api, "init_database", lambda *_: None)
    monkeypatch.setattr(api, "BaseEngine", SimpleNamespace(get_engine=lambda: _FakeEngine()))
    monkeypatch.setattr(config, "LLM_Engine", None, raising=False)

    def _broken_migrations(*_):
        raise RuntimeError("alembic exploded")

    monkeypatch.setattr(api, "run_migrations", _broken_migrations)

    app = FastAPI()
    with caplog.at_level(logging.INFO, logger="erudi"):
        with pytest.raises(RuntimeError, match="alembic exploded"):
            async with api.lifespan(app):
                pass  # never reached

    errors = [rec for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert "Startup failed: alembic exploded" in errors[0].getMessage()
    assert errors[0].exc_info and errors[0].exc_info[1] is not None


@pytest.mark.unit
async def test_background_task_death_is_logged_at_error():
    """The done callback attached to fire-and-forget tasks logs their death."""
    import asyncio
    import logging

    async def _dies():
        raise ValueError("backfill blew up")

    task = asyncio.create_task(_dies(), name="wire-backfill")
    with pytest.raises(ValueError):
        await task

    with _capture(logging.ERROR) as records:
        api._log_background_task_failure(task)

    assert len(records) == 1
    assert "wire-backfill" in records[0].getMessage()
    assert "backfill blew up" in records[0].getMessage()
    assert records[0].exc_info


@pytest.mark.unit
async def test_background_task_cancellation_is_not_logged():
    import asyncio
    import logging

    async def _forever():
        await asyncio.sleep(3600)

    task = asyncio.create_task(_forever())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    with _capture(logging.ERROR) as records:
        api._log_background_task_failure(task)
    assert records == []


class _capture:
    """Collect the ``erudi`` records at or above ``level`` (caplog is a
    function-scoped fixture; these helpers keep the two tests above compact)."""

    def __init__(self, level):
        import logging

        self.level = level
        self.records = []
        self.handler = logging.Handler(level)
        self.handler.emit = self.records.append

    def __enter__(self):
        import logging

        logging.getLogger("erudi").addHandler(self.handler)
        return self.records

    def __exit__(self, *exc):
        import logging

        logging.getLogger("erudi").removeHandler(self.handler)
        return False


@pytest.mark.unit
async def test_ephemeral_sweeps_run_while_the_checkpointer_is_open(monkeypatch):
    """#428: the startup sweep runs once the checkpointer is open, the
    shutdown purge before it closes; a failed startup sweep is one ERROR and
    the start goes on."""
    import logging

    handle = SimpleNamespace(
        sqlalchemy_url="postgresql+psycopg://x/erudi",
        psycopg_url="postgresql://x/erudi",
    )
    calls: list[str] = []
    saver = object()

    class _RecordingCM:
        async def __aenter__(self):
            calls.append("open_checkpointer")
            return saver

        async def __aexit__(self, *exc):
            calls.append("close_checkpointer")
            return False

    async def _sweep(checkpointer):
        assert checkpointer is saver
        calls.append("sweep_at_start")
        raise RuntimeError("sweep exploded")

    async def _purge(checkpointer):
        assert checkpointer is saver
        calls.append("purge_at_shutdown")

    async def _fake_populate():
        return {}

    monkeypatch.setattr(api, "start_postgres", lambda *_: handle)
    monkeypatch.setattr(api, "stop_postgres", lambda *_: None)
    monkeypatch.setattr(api, "init_database", lambda *_: None)
    monkeypatch.setattr(api, "run_migrations", lambda *_: None)
    monkeypatch.setattr(api, "init_kb_store", lambda *_: None)
    monkeypatch.setattr(api, "close_kb_store", lambda *_a, **_k: None)
    monkeypatch.setattr(api, "open_checkpointer", lambda *_: _RecordingCM())
    monkeypatch.setattr(api, "sweep_at_start", _sweep)
    monkeypatch.setattr(api, "purge_at_shutdown", _purge)

    # The MCP servers (#543) are read from the database too, in the background.
    async def _no_servers():
        return None

    monkeypatch.setattr(api.mcp_hub, "start", _no_servers)
    # The approval cards left waiting (#902) are closed from the database;
    # not under test here.
    monkeypatch.setattr(api, "close_interrupted_at_start", _no_sweep)
    monkeypatch.setattr(api, "startup_populate_database", _fake_populate)
    monkeypatch.setattr(api, "BaseEngine", SimpleNamespace(get_engine=lambda: _FakeEngine()))
    monkeypatch.setattr(config, "LLM_Engine", None, raising=False)

    app = FastAPI()
    with _capture(logging.ERROR) as errors:
        async with api.lifespan(app):
            calls.append("serving")

    assert calls == [
        "open_checkpointer",
        "sweep_at_start",
        "serving",
        "purge_at_shutdown",
        "close_checkpointer",
    ]
    assert [r.getMessage() for r in errors] == [
        "Startup sweep of ephemeral conversations failed: sweep exploded"
    ]


@pytest.mark.unit
async def test_the_catalog_refresh_starts_after_the_boot_and_ends_before_the_database(monkeypatch):
    """#403: the seam is armed before the first catalog is read, the refresh
    starts once the boot has written its own, and its stop, asked for as the
    shutdown begins, is waited for before PostgreSQL stops."""
    calls: list[str] = []
    handle = SimpleNamespace(sqlalchemy_url="postgresql+psycopg://x/e", psycopg_url="x")

    def record(name, result=None):
        def _call(*_a, **_k):
            calls.append(name)
            return result

        return _call

    async def _populate():
        calls.append("catalog written")

    async def _stopped():
        calls.append("refresh stopped")

    async def _work_stopped(_seconds):
        calls.append("conversations stopped")

    monkeypatch.setattr(api, "start_postgres", lambda *_: handle)
    monkeypatch.setattr(api, "stop_postgres", record("database stopped"))
    for name in ("init_database", "run_migrations", "init_kb_store", "close_kb_store"):
        monkeypatch.setattr(api, name, lambda *_a, **_k: None)
    monkeypatch.setattr(api, "open_checkpointer", lambda *_: _FakeCheckpointerCM())
    for name in ("sweep_at_start", "purge_at_shutdown", "close_interrupted_at_start"):
        monkeypatch.setattr(api, name, _no_sweep)
    monkeypatch.setattr(api, "BaseEngine", SimpleNamespace(get_engine=lambda: _FakeEngine()))
    monkeypatch.setattr(config, "LLM_Engine", None, raising=False)
    monkeypatch.setattr(api, "startup_populate_database", _populate)
    monkeypatch.setattr(api, "stop_conversation_work", _work_stopped)
    monkeypatch.setattr(api, "arm_catalog_seam", record("seam"))
    monkeypatch.setattr(api, "start_catalog_refresh", record("refresh started"))
    monkeypatch.setattr(api, "request_catalog_refresh_stop", record("refresh told to stop"))
    monkeypatch.setattr(api, "stop_catalog_refresh", _stopped)

    async with api.lifespan(FastAPI()):
        calls.append("serving")

    assert calls == [
        "seam",
        "catalog written",
        "refresh started",
        "serving",
        "refresh told to stop",
        "conversations stopped",
        "refresh stopped",
        "database stopped",
    ]
