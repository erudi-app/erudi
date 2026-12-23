"""Shared helpers for the test suite.

Currently exposes platform detection helpers used by both `conftest.py`
fixtures and per-file `pytest.mark.skipif` guards. Mirrors the dispatch
logic of `src.engines.base_engine.BaseEngine.get_engine()` without
re-evaluating it on every call site. Also runs code in a fresh interpreter
without ``transformers`` (``run_without_transformers``), and keeps an
in-process MLX runner call from leaking into pytest (``isolate_mlx_runner``).

Imported explicitly by test files (not auto-discovered by pytest).
"""

from __future__ import annotations

import http.server
import socketserver


def is_mlx_platform() -> bool:
    """Return True iff `BaseEngine.get_engine()` resolves to `MLX_Engine`."""
    try:
        from src.engines.base_engine import BaseEngine

        return BaseEngine.get_engine().__name__ == "MLX_Engine"
    except Exception:
        return False


def is_cuda_platform() -> bool:
    """Return True iff `BaseEngine.get_engine()` resolves to `CUDA_Engine`."""
    try:
        from src.engines.base_engine import BaseEngine

        return BaseEngine.get_engine().__name__ == "CUDA_Engine"
    except Exception:
        return False


def is_cpu_platform() -> bool:
    """Return True iff `BaseEngine.get_engine()` resolves to `CPU_Engine`."""
    try:
        from src.engines.base_engine import BaseEngine

        return BaseEngine.get_engine().__name__ == "CPU_Engine"
    except Exception:
        return False


import json
import re

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk


class ToolableFakeChatModel(GenericFakeChatModel):
    """GenericFakeChatModel usable under ``create_agent(tools=[...])``.

    Two gaps in the stock fake are filled:
    - ``bind_tools`` raises NotImplementedError → no-op here (the scripted
      messages already decide whether a tool gets called);
    - ``_stream`` only splits ``content`` and ignores modern ``tool_calls``
      (a tool-call-only message yields zero chunks → "No generations found
      in stream") → emitted as a single chunk with ``tool_call_chunks``.

    A message carrying BOTH content and ``tool_calls`` streams its content
    tokens first, THEN the ``tool_call_chunks`` chunk — mirroring the real
    pre-tool narration order observed on local models (#297).
    """

    def bind_tools(self, tools, **kwargs):
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        result = self._generate(messages, stop=stop, run_manager=None, **kwargs)
        message = result.generations[0].message
        tool_calls = getattr(message, "tool_calls", None) or []
        if message.content or not tool_calls:
            tokens = re.split(r"(\s)", message.content)
            for index, token in enumerate(tokens):
                is_last = index == len(tokens) - 1 and not tool_calls
                chunk = ChatGenerationChunk(
                    message=AIMessageChunk(
                        content=token, chunk_position="last" if is_last else None
                    )
                )
                if run_manager:
                    run_manager.on_llm_new_token(token, chunk=chunk)
                yield chunk
        if tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    chunk_position="last",
                    tool_call_chunks=[
                        {
                            "name": call["name"],
                            "args": json.dumps(call["args"]),
                            "id": call["id"],
                            "index": index,
                            "type": "tool_call_chunk",
                        }
                        for index, call in enumerate(message.tool_calls)
                    ],
                )
            )


class FakeDownloadQuery:
    """In-memory stand-in for the queries the download task runs
    (``_run_download_task``) over one job row and one model row: ``get``
    returns the row, and the job's conditional UPDATE (``filter`` on
    ``status``, then ``update``) and its column read (``one_or_none``) apply
    to the job row the way Postgres would."""

    def __init__(self, model, job, llm):
        from src.entities.DownloadJob import DownloadJobModel

        self._job, self._llm = job, llm
        self._is_job = model is DownloadJobModel or (
            getattr(model, "class_", None) is DownloadJobModel
        )
        self._criteria = []

    def get(self, _id):
        return self._job if self._is_job else self._llm

    def filter(self, *criteria):
        self._criteria.extend(criteria)
        return self

    def update(self, values, **_):
        for criterion in self._criteria:
            key = criterion.left.key
            if key != "id" and not criterion.operator(
                getattr(self._job, key), criterion.right.value
            ):
                return 0
        for key, value in values.items():
            setattr(self._job, key, value)
        return 1

    def one_or_none(self):
        return self._job


# ── transformers absent, as on the Windows and Linux builds (#820) ────────────
# A fresh interpreter whose import system refuses ``transformers`` the way an
# environment without it does (ModuleNotFoundError), and counts the refusals:
# the dev venvs carry transformers (meta/dev.txt), the Windows and Linux apps
# do not.
TRANSFORMERS_BLOCKER = """
import importlib.abc, sys

class _TransformersNotInstalled(importlib.abc.MetaPathFinder):
    refused = 0

    def find_spec(self, name, path=None, target=None):
        if name == "transformers" or name.startswith("transformers."):
            type(self).refused += 1
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None

sys.meta_path.insert(0, _TransformersNotInstalled())
"""


def run_without_transformers(body: str, stdin: str = "") -> dict:
    """Run ``body`` in a fresh interpreter (cwd ``backend/``) where
    ``transformers`` cannot be imported, and return the JSON object its last
    stdout line holds. ``_TransformersNotInstalled.refused`` counts the
    imports it refused."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    proc = subprocess.run(
        [sys.executable, "-c", TRANSFORMERS_BLOCKER + body],
        input=stdin,
        capture_output=True,
        encoding="utf-8",
        # The child's stdin and stdout follow the locale otherwise (cp1252 on Windows).
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        cwd=Path(__file__).resolve().parents[1],
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def isolate_mlx_runner(monkeypatch, *, real_buffer_cache: bool = False) -> None:
    """Keep an in-process ``run_mlx_vlm_server`` call inside its test.

    The runner is a child-process entry: it sets ``sys.argv``, writes the APC
    and ``MLX_VLM_*`` knobs into ``os.environ``, installs a logging record
    factory, applies the in-child mlx-vlm patches and bounds MLX's buffer
    cache. Run in the pytest process, each of those would outlive the test
    (on a Mac the patches and the cache limit act on the real mlx-vlm), so
    each is stubbed or restored here through ``monkeypatch``. A test that
    checks one of them stubs it again after this call; ``real_buffer_cache``
    keeps the real ``_bound_buffer_cache`` for the tests that fake
    ``mlx.core`` themselves."""
    import os
    import sys

    from src.engines import _mlx_vlm_server_runner as runner

    monkeypatch.setattr(runner.os, "environ", dict(os.environ))
    monkeypatch.setattr(runner, "install_data_url_record_factory", lambda: None)
    if not real_buffer_cache:
        monkeypatch.setattr(runner, "_bound_buffer_cache", lambda: None)
    for name in runner._IN_CHILD_PATCHES:
        monkeypatch.setattr(runner, name, lambda: True)
    monkeypatch.setattr(sys, "argv", list(sys.argv))


class _NoReverseLookup:
    """``http.server.HTTPServer.server_bind`` without its reverse DNS lookup.

    The stock ``server_bind`` names the server with ``socket.getfqdn(host)``, a
    PTR query that takes about 30 s on GitHub's hosted macOS runners
    (actions/runner-images#8649) and that no test reads. Every HTTP server
    the tests, the fixtures, the mocks and the tools start skips it;
    ``tests/test_loopback_http_servers.py`` holds every one of them to it.
    """

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class LoopbackHTTPServer(_NoReverseLookup, http.server.HTTPServer):
    pass


class LoopbackThreadingHTTPServer(_NoReverseLookup, http.server.ThreadingHTTPServer):
    pass
