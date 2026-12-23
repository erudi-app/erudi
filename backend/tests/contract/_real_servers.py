"""The inputs and the servers of the full real-server contract suites.

``test_real_llama_server_contract.py`` and ``test_real_mlx_server_contract.py``
hold the real servers, on small trained models, to the assertions the mock
suite holds the mock to (``test_mock_contract.py``), under the same test ids
(``SHARED_IDS``), and add what only a trained model can show: a reasoning
stream and a tool call. They run where a workflow provides the server and the
models (a pull request on the engine surface, the tag, a dispatch), never in
backend-ci: unset, a suite is skipped; set, every input it names is required,
and a missing one fails by name.

    llama-server  ERUDI_REAL_LLAMA_SERVER           the llama-server binary
                  ERUDI_REAL_LLAMA_MODEL            the chat GGUF (qwen3-0.6b, pinned)
                  ERUDI_REAL_LLAMA_EMBEDDING_MODEL  the e5 Q8_0 GGUF the installers ship
    mlx_vlm       ERUDI_REAL_MLX_MODEL              the chat snapshot (qwen3-0.6b-mlx, pinned)
                  ERUDI_REAL_MLX_EMBEDDING_MODEL    the e5 snapshot (multilingual-e5-small)

``python -m tests.contract.real_servers fetch --server <llama|mlx> --dir <d>``
fetches the pinned models and prints the variables (``real_servers.py``).
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import os
import subprocess
import time
from dataclasses import dataclass
from types import SimpleNamespace
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional

import requests

from tests._inference_mock import KEY, free_port
from tests.contract._assertions import events

LLAMA_ENV = {
    "server": "ERUDI_REAL_LLAMA_SERVER",
    "model": "ERUDI_REAL_LLAMA_MODEL",
    "embedding": "ERUDI_REAL_LLAMA_EMBEDDING_MODEL",
    "vision_model": "ERUDI_REAL_LLAMA_VISION_MODEL",
    "mmproj": "ERUDI_REAL_LLAMA_MMPROJ",
}
#: Set to 1 by a workflow that means to run the suites: no variable is then a
#: failure, never a skip.
REQUIRED_ENV = "ERUDI_REAL_SUITES_REQUIRED"
MLX_ENV = {
    "model": "ERUDI_REAL_MLX_MODEL",
    "embedding": "ERUDI_REAL_MLX_EMBEDDING_MODEL",
}
#: The pinned chat models of the suites, by key of ``tests/quality/models.json``:
#: small, and reasoning, so the stream shows the reasoning field.
CHAT_MODELS = {"llama": "qwen3-0.6b", "mlx": "qwen3-0.6b-mlx"}
#: The vision GGUF and its projector the llama suite starts the `cpu-vision`
#: argv with (`--mmproj`), by key of the matrix.
VISION_MODEL = "qwen3.5-0.8b"
#: The window the real chat servers run with: small, so an over-window prompt
#: is cheap to send.
REAL_CTX = 2048
READY_TIMEOUT_S = 180

#: The mock suite's test ids each real suite carries too: the same assertion,
#: on the real server. ``test_real_server_suites.py`` holds both lists to the
#: test functions and their parameters.
SHARED_IDS = {
    "llama": [
        "test_every_route_the_backend_calls_answers[llama-chat]",
        "test_every_body_the_backend_sends_is_answered[llama-chat]",
        "test_props_carries_every_field_the_backend_reads",
        "test_a_stream_carries_every_field_the_backend_reads[llama-chat]",
        "test_the_overflow_error_carries_every_field_the_backend_reads",
    ],
    "mlx": [
        "test_every_route_the_backend_calls_answers[mlx-chat]",
        "test_every_route_the_backend_calls_answers[mlx-embedding]",
        "test_every_body_the_backend_sends_is_answered[mlx-chat]",
        "test_every_body_the_backend_sends_is_answered[mlx-embedding]",
        "test_settings_carry_every_field_the_backend_reads",
        "test_embeddings_carry_every_field_the_backend_reads",
        "test_a_stream_carries_every_field_the_backend_reads[mlx-chat]",
    ],
}

#: A tool call is a capacity of the model, N1's to judge (Κ): the suites ask
#: three times and report how many calls the server parsed, never failing.
TOOL_ATTEMPTS = 3


class RealServerSetupError(Exception):
    """The run asked for a real server and does not provide all it needs."""


@dataclass(frozen=True)
class Inputs:
    paths: Dict[str, Path]


def inputs(environ: Mapping[str, str], names: Mapping[str, str]) -> Optional[Inputs]:
    """The suite's inputs, ``None`` when none is set (the suite is skipped),
    ``RealServerSetupError`` when some are set and one is missing or absent."""
    given = {role: environ.get(var, "") for role, var in names.items()}
    if not any(given.values()):
        if environ.get(REQUIRED_ENV) == "1":
            raise RealServerSetupError(
                f"{REQUIRED_ENV}=1 and none of {', '.join(names.values())} is set"
            )
        return None
    missing = [names[role] for role, value in given.items() if not value]
    if missing:
        raise RealServerSetupError(f"set {', '.join(missing)} as well (or none of them)")
    paths = {role: Path(value) for role, value in given.items()}
    absent = [f"{names[role]}={path}" for role, path in paths.items() if not path.exists()]
    if absent:
        raise RealServerSetupError(f"nothing there: {', '.join(absent)}")
    return Inputs(paths)


def skip_reason(names: Mapping[str, str]) -> str:
    return (
        f"{', '.join(names.values())} not set: the real-server suite runs where a "
        f"workflow provides the server and the models (docs/dev/contracts.md)"
    )


def filled(argv: List[str], values: Mapping[str, str]) -> List[str]:
    """A contract argv with its placeholders given this run's values."""
    return [values.get(item, item) for item in argv]


def wait_ready(base: str, alive: Callable[[], bool], why: Callable[[], str]) -> None:
    """Until ``/health`` answers 200 with the key; the server's own words on failure."""
    deadline = time.monotonic() + READY_TIMEOUT_S
    while True:
        if not alive():
            raise RealServerSetupError(f"the server exited before it was ready:\n{why()}")
        try:
            answer = requests.get(
                f"{base}/health", headers={"Authorization": f"Bearer {KEY}"}, timeout=2
            )
            if answer.status_code == 200:
                return
        except requests.RequestException:
            pass  # Not listening yet.
        if time.monotonic() > deadline:
            raise RealServerSetupError(f"not ready after {READY_TIMEOUT_S} s:\n{why()}")
        time.sleep(0.25)


def tail(log: Path, lines: int = 40) -> str:
    try:
        return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError as exc:
        return f"(no log: {exc})"


@contextlib.contextmanager
def llama_server(argv: List[str], env: Dict[str, str], log: Path, port: int) -> Iterator[str]:
    """``llama-server`` on ``argv``, its output in ``log``, once ``/health`` answers."""
    with open(log, "wb") as sink:
        proc = subprocess.Popen(argv, env=env, stdout=sink, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        wait_ready(base, lambda: proc.poll() is None, lambda: tail(log))
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)


@contextlib.contextmanager
def mlx_server(argv: List[str], log: Path, port: int) -> Iterator[str]:
    """``mlx_vlm.server`` the way the engine starts it: a spawned process
    running ``run_mlx_vlm_server`` on the contract's argv, its output in ``log``."""
    from src.engines._mlx_vlm_server_runner import run_mlx_vlm_server

    context = multiprocessing.get_context("spawn")
    proc = context.Process(
        target=run_mlx_vlm_server,
        args=(argv,),
        kwargs={"log_path": str(log), "watch_parent": True, "parent_pid": os.getpid()},
        daemon=False,
    )
    proc.start()
    base = f"http://127.0.0.1:{port}"
    try:
        wait_ready(base, proc.is_alive, lambda: tail(log))
        yield base
    finally:
        proc.terminate()
        proc.join(timeout=30)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=30)


def port() -> int:
    return free_port()


TOOL = {
    "type": "function",
    "function": {
        "name": "search_knowledge_base",
        "description": "Search the user's documents.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look for."}},
            "required": ["query"],
        },
    },
}
TOOL_QUESTION = "Search my documents for the notice period of the Nimbus contract."


def tool_call(base: str, model_value: str, extra: Dict[str, Any]) -> SimpleNamespace:
    """One tool turn: the parsed call's name and arguments, or why there is none."""
    request = {
        "model": model_value,
        "messages": [{"role": "user", "content": TOOL_QUESTION}],
        "tools": [TOOL],
        "max_tokens": 256,
        "temperature": 0.7,
        "stream": True,
        **extra,
    }
    answer = requests.post(
        f"{base}/v1/chat/completions",
        json=request,
        headers={"Authorization": f"Bearer {KEY}"},
        stream=True,
        timeout=180,
    )
    names: List[str] = []
    arguments = ""
    for chunk in events(answer):
        for choice in chunk.get("choices") or []:
            for call in (choice.get("delta") or {}).get("tool_calls") or []:
                function = call.get("function") or {}
                if function.get("name"):
                    names.append(function["name"])
                arguments += function.get("arguments") or ""
    try:
        parsed = json.loads(arguments) if arguments else None
    except ValueError:
        parsed = None
    ok = names[:1] == ["search_knowledge_base"] and isinstance(parsed, dict)
    ok = ok and isinstance(parsed.get("query"), str) and bool(parsed["query"].strip())
    return SimpleNamespace(ok=ok, detail=f"names={names} arguments={arguments[:120]!r}")
