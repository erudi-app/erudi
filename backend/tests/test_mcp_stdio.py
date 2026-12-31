"""``src/mcp_client/stdio.py``: real processes (the MCP double), never a real server."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from types import SimpleNamespace

import psutil
import pytest
from mcp import ClientSession

from src.mcp_client import stdio
from tests._mcp_double import alive, journal, local_argv

pytestmark = pytest.mark.integration
posix = pytest.mark.skipif(sys.platform == "win32", reason="process groups")

_BOUND_S = stdio.LEAVE_TIMEOUT_S + stdio.TERM_TIMEOUT_S + stdio.KILL_TIMEOUT_S


@pytest.fixture(autouse=True)
def data_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(stdio, "get_runtime_paths", lambda: SimpleNamespace(data_dir=tmp_path))
    return tmp_path


def _server(*options: str) -> stdio.LocalServer:
    return stdio.LocalServer(local_argv(*options), dict(os.environ))


async def _until(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.02)


async def test_a_session_over_it(tmp_path):
    server = _server("--banner")
    async with stdio.messages_of(server) as (read, write, ended):
        async with ClientSession(read, write) as session:
            hello = await session.initialize()
            assert hello.instructions.startswith("Items")
            assert "get_item" in [t.name for t in (await session.list_tools()).tools]
            answers = await asyncio.gather(
                session.call_tool("get_item", {"id": "é1"}),
                session.call_tool("long", {"n": 300_000}),
            )
            assert answers[0].content[0].text == "item é1"
            assert len(answers[1].content[0].text) == 300_000
            assert not ended.is_set()
            pid = server._proc.pid
            assert alive(pid)
    assert not alive(pid)
    assert server.exit_code() == 0


async def test_a_server_that_dies_ends_the_session(tmp_path):
    server = _server()
    async with stdio.messages_of(server) as (read, write, ended):
        async with ClientSession(read, write) as session:
            await session.initialize()
            with pytest.raises(Exception):
                await asyncio.wait_for(session.call_tool("crash", {}), 10)
            await asyncio.wait_for(ended.wait(), 5)
    assert server.exit_code() == 3


async def test_what_it_says_before_it_leaves_is_kept():
    server = _server("--refuse", "no database at ~/x")
    async with stdio.messages_of(server) as (_read, _write, ended):
        await asyncio.wait_for(ended.wait(), 10)
        await _until(lambda: server.error_tail())
        assert server.error_tail() == "no database at ~/x"


async def test_a_program_that_cannot_start_raises():
    with pytest.raises(OSError):
        async with stdio.messages_of(stdio.LocalServer(["/no/such/program"], {})):
            pass


@pytest.mark.parametrize("options", [[], ["--detach"]])
async def test_the_stop_takes_what_the_server_started(tmp_path, options):
    calls = tmp_path / "calls"
    server = _server("--child", *options, "--calls", str(calls))
    async with stdio.messages_of(server):
        await _until(lambda: journal(calls))
        (child,) = [entry["child"] for entry in journal(calls)]
        assert alive(child)
    await _until(lambda: not alive(child))


@posix
async def test_a_server_that_will_not_leave_is_killed_within_the_bound(tmp_path):
    calls = tmp_path / "calls"
    server = _server("--ignore-eof", "--child", "--calls", str(calls))
    async with stdio.messages_of(server):
        await _until(lambda: journal(calls))
        pid, child = server._proc.pid, journal(calls)[0]["child"]
        started = time.monotonic()
    assert time.monotonic() - started < _BOUND_S + 0.5
    await _until(lambda: not alive(pid) and not alive(child))


@pytest.mark.parametrize("delay", [0, 0.05, 0.3])
async def test_a_cancelled_connection_leaves_no_process(delay, data_dir):
    server = _server("--ignore-eof")

    async def connect():
        async with stdio.messages_of(server):
            await asyncio.sleep(60)

    task = asyncio.create_task(connect())
    await asyncio.sleep(delay)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    if server._proc is not None:
        await _until(lambda: not alive(server._proc.pid))
    assert not (data_dir / "mcp_children.json").exists()


@posix
def test_a_group_that_refuses_the_signal_does_not_save_the_server(monkeypatch):
    # What macOS answers while the process is being replaced by another.
    server = _server("--ignore-eof")
    server.start(lambda _line: None, lambda: None)

    def refused(_group, _number):
        raise PermissionError()

    monkeypatch.setattr(os, "killpg", refused)
    server.stop()
    assert server._proc.wait(5) < 0


@posix
class TestOrphans:
    async def test_the_next_start_ends_what_a_killed_backend_left(self, data_dir):
        server = _server("--ignore-eof")
        await asyncio.to_thread(server.start, lambda _line: None, lambda: None)
        pid = server._proc.pid
        assert list(json.loads((data_dir / "mcp_children.json").read_text())) == [str(pid)]
        stdio.end_orphans()
        await _until(lambda: server.exit_code() is not None)
        assert not alive(pid)
        assert not (data_dir / "mcp_children.json").exists()

    def test_a_process_that_took_the_pid_is_left_alone(self, data_dir):
        mine = psutil.Process()
        recorded = {str(mine.pid): mine.create_time() - 100, "999999": 1.0}
        (data_dir / "mcp_children.json").write_text(json.dumps(recorded))
        stdio.end_orphans()  # This test is still running.
        assert not (data_dir / "mcp_children.json").exists()
