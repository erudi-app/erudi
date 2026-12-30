"""The real launcher, stopped the way Electron stops it, during an answer (#817).

``run.py`` boots in a child process exactly as the app runs it -- its own
embedded PostgreSQL in a throwaway instance folder, ``ERUDI_WATCH_STDIN=1`` --
with two things replaced before ``main()``: the engine (a bare ``BaseEngine``,
no inference child) and the chat model (a fake that streams a few words, then
hangs). A turn is started over HTTP; once its first words arrive, the test
closes the child's stdin, which is how Electron asks for a restart, Clear All
Data or a quit. The answer must be saved before the database stops, the stream
must end on ``done``, and the process must exit on its own, cleanly.
"""

from __future__ import annotations

import json
import os
import queue
import socket
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]

LAUNCHER_SOURCE = textwrap.dedent(
    """
    import asyncio
    import sys

    sys.argv = ["run.py", "--port", sys.argv[1]]

    import run
    import src.agents.runner as runner
    import src.core.api as api
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk
    from src.engines.base_engine import BaseEngine
    from tests._helpers import ToolableFakeChatModel


    class StopTestEngine(BaseEngine):
        FORMAT_TAG = "gguf"


    BaseEngine.get_engine = classmethod(lambda cls: StopTestEngine)


    class HangingModel(ToolableFakeChatModel):
        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            yield ChatGenerationChunk(message=AIMessageChunk(content="The partial answer "))
            await asyncio.sleep(120)
            yield ChatGenerationChunk(message=AIMessageChunk(content="never"))


    runner.build_chat_model = lambda llm, **kwargs: HangingModel(messages=iter([]))
    seed = api.startup_populate_database


    async def populate():
        result = await seed()
        from src.database import core
        from src.entities.Llm import Llm

        db = core.SessionLocal()
        try:
            db.add(
                Llm(
                    name="Stop test model",
                    description="",
                    local=1,
                    link="test/model/path",
                    type="test",
                    is_attached_to_kb=False,
                )
            )
            db.commit()
        finally:
            db.close()
        return result


    api.startup_populate_database = populate
    run.main()
    """
)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _events(stdout, sink: queue.Queue) -> None:
    for line in stdout:
        line = line.strip()
        if not line:
            continue
        try:
            sink.put(json.loads(line))
        except json.JSONDecodeError:
            pass  # a library's stray stdout line: not a lifecycle event
    sink.put(None)


def _wait_for(events: queue.Queue, name: str, timeout: float, seen: list) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            event = events.get(timeout=max(0.1, deadline - time.monotonic()))
        except queue.Empty:
            break
        if event is None:
            break
        seen.append(event)
        if event.get("event") == name:
            return event
        if event.get("event") == "startup_error":
            raise AssertionError(f"the backend did not start: {event}")
    raise AssertionError(f"no {name!r} event (seen: {seen})")


@pytest.mark.integration
def test_closing_stdin_mid_answer_saves_it_and_stops_the_database(tmp_path):
    import httpx

    import secrets

    port = _free_port()
    token = secrets.token_urlsafe(32)
    instance = tmp_path / "instance"
    stderr_path = tmp_path / "stderr.txt"
    seen: list = []
    with open(stderr_path, "w") as stderr:
        proc = subprocess.Popen(
            [sys.executable, "-c", LAUNCHER_SOURCE, str(port)],
            cwd=BACKEND_DIR,
            env={
                **os.environ,
                "PYTHONPATH": str(BACKEND_DIR),
                "ERUDI_DATA_ROOT": str(instance),
                # A closed port: the catalog refresh never asks GitHub from a test.
                "ERUDI_MOCK_CATALOG_URL": "http://127.0.0.1:9",
                "ERUDI_WATCH_STDIN": "1",
                "ERUDI_SESSION_TOKEN": token,
            },
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
        )
        events: queue.Queue = queue.Queue()
        threading.Thread(target=_events, args=(proc.stdout, events), daemon=True).start()
        try:
            try:
                _wait_for(events, "ready", 240, seen)
            except AssertionError as exc:
                # The boot's own account (an initdb that ran out of SysV
                # shared memory on a busy machine, a migration...).
                stderr.flush()
                tail = stderr_path.read_text(errors="replace")[-3000:]
                raise AssertionError(f"{exc}\n--- backend stderr ---\n{tail}") from None
            base = f"http://127.0.0.1:{port}/erudi"
            with httpx.Client(timeout=60, headers={"X-Erudi-Session": token}) as client:
                llm = next(
                    m
                    for m in client.get(f"{base}/llms/local").json()
                    if m["name"] == "Stop test model"
                )
                conversation = client.post(
                    f"{base}/conversations/", json={"llm_id": llm["id"]}
                ).json()
                lines: list = []
                closed_at = None
                with client.stream(
                    "POST",
                    f"{base}/conversations/{conversation['id']}/query",
                    json={"question": "A long one"},
                ) as response:
                    for line in response.iter_lines():
                        if not line.strip():
                            continue
                        lines.append(json.loads(line))
                        if lines[-1]["t"] == "answer" and closed_at is None:
                            # Electron's stop: its end of our stdin closes.
                            closed_at = time.monotonic()
                            proc.stdin.close()
            _wait_for(events, "shutdown", 60, seen)
            exit_code = proc.wait(30)
            stopped_after = time.monotonic() - closed_at
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(10)

    assert exit_code == 0
    # The stream ended as a finished turn, its answer row named.
    assert lines[-1]["t"] == "done"
    assert lines[-1]["user_message_id"] is not None
    assert lines[-1]["assistant_message_id"] is not None
    assert not [line for line in lines if line["t"] == "error"]
    # Far inside Electron's wait: the backend stopped on its own.
    assert stopped_after < 30

    log = "".join(path.read_text(errors="replace") for path in instance.rglob("backend.log"))
    assert "Turn of conversation" in log and "interrupted: the backend is stopping" in log
    # The answer was written before the lifespan began stopping anything...
    assert log.index("interrupted: the backend is stopping") < log.index(
        "==== Shutting down... ===="
    )
    # ...and the database was stopped cleanly, last.
    assert "Embedded PostgreSQL stopped" in log
    assert "Shutdown not finished" not in log
    assert "did not start its shutdown" not in log
