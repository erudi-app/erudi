"""The engine wire contract: what the backend sends to its inference children
and what it reads back, generated from the backend's own code.

``backend/tests/fixtures/wire_contract.json`` is written by
``python scripts/dev/contract_snapshots.py wire-contract`` and compared with a
fresh generation by ``backend/tests/contract/test_wire_contract.py``. It holds:

- ``spawn``: the argv and the environment of every child the backend starts,
  built by the backend's own spawn code with its process start replaced by a
  recorder (``_full_spawn_argv`` for the chat ``llama-server``, the
  ``mp.Process`` args of the MLX children, the ``Popen`` of the embedding
  ``llama-server``, the ``--list-devices`` run of the CUDA engine). Machine
  values are written as placeholders (``<model>``, ``<port>``, ...), so the
  file is the same on every OS;
- ``endpoints``: each route the backend calls on each server, read from the
  ``requests`` calls of the modules that talk to it;
- ``kwargs``: the engine-agnostic sampling names each engine renames or adds
  (``_translate_payload_kwargs``);
- ``requests``: the fields of the chat-completions bodies
  ``Erudi_Chat_OpenAI`` sends, captured on a local socket from the real
  client built by ``build_chat_model``;
- ``reads``: the fields the backend reads in what the servers answer (the
  stream chunks, ``/props``, ``/v1/settings``, ``/v1/embeddings``, the
  context-overflow error), found by an AST walk of the designated parsing
  functions (``FIELD_READERS``). A function that decodes a child's JSON
  answer and is not designated fails the guard.

What the AST walk cannot see: the fields ``langchain_openai`` reads itself
(``content``, ``tool_calls``, ``finish_reason``, ``usage``). The real-server
suites cover them (``docs/dev/contracts.md``).

The mock (``tools/inference-mock``) declares the contract it implements in
``tools/inference-mock/CONTRACT``: the sha256 of the contract's canonical
form (``contract_hash``).
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

WIRE_CONTRACT_FILE = BACKEND_DIR / "tests" / "fixtures" / "wire_contract.json"
MOCK_CONTRACT_FILE = REPO_ROOT / "tools" / "inference-mock" / "CONTRACT"

CONTRACT_VERSION = 1

# The spawn inputs. Distinctive values, mapped back to placeholders in the
# argv and the environment the backend builds from them.
PORT = 43117
API_KEY = "c0" * 32
ALIAS = "erudi-contract"
CTX = 3072
GPU_UUID = "GPU-00000000-contract"
INHERITED_PATH = "<inherited-path>"
#: Environment variables removed while the spawns are built, so the
#: developer's own settings (a pinned GPU, an armed seam) never reach the file.
_ENV_CLEARED = (
    "CUDA_VISIBLE_DEVICES",
    "LLAMA_API_KEY",
    "ERUDI_MOCK_INFERENCE_ARGV",
    "ERUDI_MOCK_MLX_SERVER",
    "ERUDI_MOCK_MLX_EMBEDDER",
    "ERUDI_MOCK_EMBEDDER_ARGV",
    "ERUDI_CTX",
)


def _rel(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT).as_posix()


# ----------------------------------------------------------------- spawn


class _Normalizer:
    """Machine values -> placeholders, token by token (exact matches)."""

    def __init__(self) -> None:
        self.values: Dict[str, str] = {
            str(PORT): "<port>",
            API_KEY: "<api-key>",
            ALIAS: "<alias>",
            str(CTX): "<ctx>",
            GPU_UUID: "<gpu-uuid>",
        }

    def add(self, value: Any, placeholder: str) -> None:
        self.values[str(value)] = placeholder

    def argv(self, argv: List[Any]) -> List[str]:
        out = [self.values.get(str(item), str(item)) for item in argv]
        # The MLX runner's parameters are sized from the model (the prefix
        # cache, the token wait): their names are the contract, not their values.
        for index, item in enumerate(out[:-1]):
            if item.startswith("--erudi-"):
                out[index + 1] = "<value>"
        return out

    def env(self, env: Dict[str, str], parent: Dict[str, str]) -> Dict[str, str]:
        """What the spawn sets or changes in the child's environment."""
        changed: Dict[str, str] = {}
        for key in sorted(set(env) | set(parent)):
            if env.get(key) == parent.get(key):
                continue
            value = env.get(key, "<removed>")
            for raw, placeholder in self.values.items():
                value = value.replace(raw, placeholder)
            changed[key] = value.replace(os.pathsep, "<pathsep>")
        return changed


@contextlib.contextmanager
def _spawn_environment() -> Iterator[Dict[str, str]]:
    with mock.patch.dict(os.environ):
        for key in _ENV_CLEARED:
            os.environ.pop(key, None)
        os.environ["PATH"] = INHERITED_PATH
        yield dict(os.environ)


class _Recorder:
    """Stands in for ``mp.Process`` and ``subprocess.Popen``: records the call."""

    pid = 4242
    stdout = None

    def __init__(self, calls: List[Dict[str, Any]], *args: Any, **kwargs: Any) -> None:
        calls.append({"args": args, "kwargs": kwargs})

    def start(self) -> None:
        pass

    def poll(self) -> None:
        return None


def _recorder_factory(calls: List[Dict[str, Any]]):
    def factory(*args: Any, **kwargs: Any) -> _Recorder:
        return _Recorder(calls, *args, **kwargs)

    return factory


def _llama_chat_spawns(work: Path, norm: _Normalizer) -> Dict[str, Any]:
    from src.engines import cuda_memory
    from src.engines.cpu_engine import CPU_Engine
    from src.engines.cuda_engine import CUDA_Engine

    program = work / "llama-server"
    norm.add(program, "<llama-server>")
    text_dir = work / "text"
    vision_dir = work / "vision"
    for folder in (text_dir, vision_dir):
        folder.mkdir()
        (folder / "model-Q4_K_M.gguf").write_bytes(b"GGUF")
        norm.add(folder / "model-Q4_K_M.gguf", "<model>")
    (vision_dir / "mmproj-model-f16.gguf").write_bytes(b"GGUF")
    norm.add(vision_dir / "mmproj-model-f16.gguf", "<mmproj>")

    def argv(engine, model_dir: Path, **ctx: Any) -> List[str]:
        return norm.argv(
            engine._full_spawn_argv(
                program=[str(program)],
                model_path=model_dir / "model-Q4_K_M.gguf",
                alias=ALIAS,
                port=PORT,
                api_key=API_KEY,
                **ctx,
            )
        )

    with _spawn_environment() as parent:
        cuda_bin = work / "cuda-bin"
        norm.add(cuda_bin, "<cuda-bin>")
        with mock.patch.object(CUDA_Engine, "_resolve_cuda_bin_dir", return_value=cuda_bin):
            env = {
                "cpu": norm.env(CPU_Engine._build_spawn_env(ctx_size=CTX), parent),
                "cuda": norm.env(
                    CUDA_Engine._build_spawn_env(ctx_size=CTX, gpu_uuid=GPU_UUID), parent
                ),
            }
        variants = {
            # The window the spawn context sized (`ctx_size`), the window
            # left to llama-server's fit (no `ctx_size`), a model beside a
            # vision projector.
            "cpu": argv(CPU_Engine, text_dir, ctx_size=CTX),
            "cpu-unsized": argv(CPU_Engine, text_dir),
            "cpu-vision": argv(CPU_Engine, vision_dir, ctx_size=CTX),
            "cuda": argv(CUDA_Engine, text_dir, ctx_size=CTX),
            "cuda-unsized": argv(CUDA_Engine, text_dir),
        }
        listed: List[List[str]] = []
        device = cuda_memory.DeviceMemory(
            index=0, total_bytes=8 << 30, free_bytes=8 << 30, uuid=GPU_UUID
        )
        with (
            mock.patch.object(CUDA_Engine, "_host_is_windows", return_value=True),
            mock.patch.object(CUDA_Engine, "_spawn_program", return_value=[str(program)]),
            mock.patch.object(
                CUDA_Engine,
                "_run_list_devices",
                side_effect=lambda argv, env: listed.append(list(argv)) or "",
            ),
            mock.patch.object(CUDA_Engine, "_resolve_cuda_bin_dir", return_value=cuda_bin),
        ):
            CUDA_Engine._correct_fit_margin({"gpu_uuid": GPU_UUID}, device)
    return {
        "llama-chat": {
            "source": [
                "backend/src/engines/base_llama_cpp_engine.py::BaseLlamaCppEngine._full_spawn_argv",
                "backend/src/engines/cpu_engine.py::CPU_Engine._build_spawn_argv",
                "backend/src/engines/cuda_engine.py::CUDA_Engine._build_spawn_argv",
            ],
            "argv": variants,
            "env": env,
        },
        "llama-list-devices": {
            "source": ["backend/src/engines/cuda_engine.py::CUDA_Engine._correct_fit_margin"],
            "argv": {"cuda": norm.argv(listed[0])},
        },
    }


def _llama_embedding_spawn(work: Path, norm: _Normalizer) -> Dict[str, Any]:
    from src.ingestion import llama_embedder

    program = work / "llama-server-embedding"
    model = work / "e5.gguf"
    norm.add(program, "<llama-server>")
    norm.add(model, "<model>")
    calls: List[Dict[str, Any]] = []
    with (
        _spawn_environment() as parent,
        mock.patch.object(llama_embedder, "_find_llama_server", return_value=program),
        mock.patch.object(llama_embedder.subprocess, "Popen", _recorder_factory(calls)),
    ):
        llama_embedder.spawn(port=PORT, api_key=API_KEY, model_path=model, log_path=None)
    call = calls[0]
    argv = call["args"][0] if call["args"] else call["kwargs"]["args"]
    return {
        "llama-embedding": {
            "source": ["backend/src/ingestion/llama_embedder.py::spawn"],
            "argv": {"cpu": norm.argv(argv)},
            "env": {"cpu": norm.env(call["kwargs"]["env"], parent)},
        }
    }


def runner_parameter_names() -> List[str]:
    """The parameters ``run_mlx_vlm_server`` records for the seam
    (``_RUNNER_PARAMS.update(...)``), read from its source."""
    from src.engines import _mlx_vlm_server_runner as runner

    tree = ast.parse(Path(runner.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "update"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "_RUNNER_PARAMS"
        ):
            return [keyword.arg for keyword in node.keywords]
    raise LookupError("_RUNNER_PARAMS.update(...) not found in _mlx_vlm_server_runner.py")


def _mlx_runner_flags(process_args: Tuple[Any, ...]) -> List[str]:
    """The ``--erudi-*`` flags the seam appends for the args of ``mp.Process``."""
    import inspect

    from src.engines._mlx_vlm_server_runner import run_mlx_vlm_server
    from src.seams.mlx import erudi_flags

    bound = inspect.signature(run_mlx_vlm_server).bind(*process_args)
    return erudi_flags({name: bound.arguments.get(name) for name in runner_parameter_names()})


def _mlx_spawns(work: Path, norm: _Normalizer) -> Dict[str, Any]:
    from src.engines import mlx_engine
    from src.ingestion import mlx_embedder

    chat_model = work / "mlx-model"
    chat_model.mkdir()
    (chat_model / "config.json").write_text(
        json.dumps({"model_type": "qwen2", "max_position_embeddings": CTX}), encoding="utf-8"
    )
    embedding_model = work / "mlx-e5"
    norm.add(chat_model, "<model>")
    norm.add(embedding_model, "<model>")
    # Both modules may share one ``multiprocessing`` object: one recorder,
    # the calls in order.
    calls: List[Dict[str, Any]] = []
    with (
        _spawn_environment(),
        mock.patch.object(mlx_engine.mp, "Process", _recorder_factory(calls)),
        mock.patch.object(mlx_engine.child_log, "prepare_child_log", return_value=work / "log"),
        mock.patch.object(mlx_embedder.mp, "Process", _recorder_factory(calls)),
    ):
        mlx_engine.MLX_Engine._spawn_child(model_path=chat_model, alias=ALIAS, port=PORT)
        mlx_embedder.spawn(port=PORT, api_key=API_KEY, model_path=embedding_model, log_path=None)
    chat_call, embedding_call = calls
    chat_args = chat_call["kwargs"]["args"]
    # The chat spawn mints its own key; the recorded argv carries it.
    norm.add(chat_args[0][chat_args[0].index("--api-key") + 1], "<api-key>")
    embedding_args = embedding_call["kwargs"]["args"]
    return {
        "mlx-chat": {
            "source": [
                "backend/src/engines/mlx_engine.py::MLX_Engine._spawn_child",
                "backend/src/seams/mlx.py::erudi_flags",
            ],
            "argv": {"mlx": norm.argv(chat_args[0])},
            "runner_flags": {"mlx": norm.argv(_mlx_runner_flags(chat_args))},
        },
        "mlx-embedding": {
            "source": [
                "backend/src/ingestion/mlx_embedder.py::spawn",
                "backend/src/seams/mlx.py::erudi_flags",
            ],
            "argv": {"mlx": norm.argv(embedding_args[0])},
            "runner_flags": {"mlx": norm.argv(_mlx_runner_flags(embedding_args))},
        },
    }


def spawn_section() -> Dict[str, Any]:
    norm = _Normalizer()
    with tempfile.TemporaryDirectory(prefix="erudi-wire-") as tmp:
        work = Path(tmp).resolve()
        spawns: Dict[str, Any] = {}
        spawns.update(_llama_chat_spawns(work, norm))
        spawns.update(_llama_embedding_spawn(work, norm))
        spawns.update(_mlx_spawns(work, norm))
    return dict(sorted(spawns.items()))


# ------------------------------------------------------------- endpoints

#: Which servers each module talks to: every ``requests`` call of the module
#: counts for each of them.
ENDPOINT_MODULES: Dict[str, Tuple[str, ...]] = {
    "backend/src/engines/base_chat_server_engine.py": ("llama-chat", "mlx-chat"),
    "backend/src/engines/base_llama_cpp_engine.py": ("llama-chat",),
    "backend/src/engines/mlx_engine.py": ("mlx-chat",),
    "backend/src/ingestion/embedder_child.py": ("llama-embedding", "mlx-embedding"),
}
#: The chat turns go through ``langchain_openai`` (``model_factory`` points it
#: at ``<base_url>/v1``), whose route the AST walk cannot see.
CHAT_CLIENT_ENDPOINT = ("POST", "/v1/chat/completions")
_HTTP_VERBS = {"get": "GET", "post": "POST", "patch": "PATCH", "put": "PUT", "delete": "DELETE"}


def _url_path(
    node: ast.AST, assigned: Dict[str, ast.AST], module: Dict[str, Set[str]]
) -> Optional[str]:
    """The literal route an URL expression ends with (``f"{base}/v1/x"``). A
    name is looked up in the function, then (a parameter the caller built)
    in the module's assignments of that name, when they agree on one route."""
    if isinstance(node, ast.Name):
        if node.id in assigned:
            node = assigned[node.id]
        elif len(module.get(node.id, set())) == 1:
            return next(iter(module[node.id]))
    return _literal_route(node)


def _literal_route(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.JoinedStr) and node.values:
        last = node.values[-1]
        if isinstance(last, ast.Constant) and isinstance(last.value, str):
            if last.value.startswith("/"):
                return last.value
    return None


def module_endpoints(path: Path) -> Set[Tuple[str, str]]:
    """``(METHOD, route)`` of every ``requests.<verb>(url, ...)`` in ``path``;
    a call whose route is not literal raises."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    module: Dict[str, Set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            route = _literal_route(node.value)
            for target in node.targets:
                if isinstance(target, ast.Name) and route is not None:
                    module.setdefault(target.id, set()).add(route)
    found: Set[Tuple[str, str]] = set()
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        assigned = {
            target.id: node.value
            for node in ast.walk(function)
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        for node in ast.walk(function):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in _HTTP_VERBS
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "requests"
            ):
                continue
            url = node.args[0] if node.args else None
            route = _url_path(url, assigned, module) if url is not None else None
            if route is None:
                raise ValueError(
                    f"{_rel(path)}:{node.lineno}: requests.{node.func.attr} with no literal route"
                )
            found.add((_HTTP_VERBS[node.func.attr], route))
    return found


def endpoints_section() -> Dict[str, List[str]]:
    servers: Dict[str, Set[Tuple[str, str]]] = {}
    for relative, names in ENDPOINT_MODULES.items():
        calls = module_endpoints(REPO_ROOT / relative)
        for name in names:
            servers.setdefault(name, set()).update(calls)
    for name in ("llama-chat", "mlx-chat"):
        servers[name].add(CHAT_CLIENT_ENDPOINT)
    return {
        name: [f"{method} {route}" for method, route in sorted(calls, key=lambda c: (c[1], c[0]))]
        for name, calls in sorted(servers.items())
    }


# ---------------------------------------------------------------- kwargs


#: Every name the sampling profile can put on the wire
#: (``SamplingDefaults.wire_kwargs``) and the title's thinking switch.
def _probe_kwargs() -> Dict[str, Any]:
    from src.database.generation_hints import SamplingDefaults

    profile = SamplingDefaults(
        temperature=0.7,
        top_p=0.9,
        max_tokens=512,
        repetition_penalty=1.1,
        repetition_context_size=64,
        max_tokens_cap=4096,
        source="contract",
        top_k=40,
        min_p=0.05,
        presence_penalty=0.5,
    )
    return {**profile.wire_kwargs(), "enable_thinking": False}


def kwargs_section() -> Dict[str, Dict[str, str]]:
    """Per engine family: each input name -> the wire name it becomes
    (``a.b`` for a nested field, ``<dropped>``), and the names it adds."""
    from src.engines.cpu_engine import CPU_Engine
    from src.engines.mlx_engine import MLX_Engine

    probe = _probe_kwargs()
    out: Dict[str, Dict[str, str]] = {}
    for family, engine in (("llama", CPU_Engine), ("mlx", MLX_Engine)):
        sent = engine._translate_payload_kwargs(dict(probe))
        flat = _flatten(sent)
        mapping: Dict[str, str] = {}
        for name, value in probe.items():
            matches = sorted(path for path, sent_value in flat.items() if sent_value == value)
            # A value shared by two names is resolved by name first.
            if name in matches:
                mapping[name] = name
            elif len(matches) == 1:
                mapping[name] = matches[0]
            else:
                mapping[name] = "<dropped>" if not matches else "|".join(matches)
        for path in sorted(set(flat) - set(mapping.values())):
            mapping[f"+{path}"] = "<added>"
        out[family] = dict(sorted(mapping.items()))
    return out


def _flatten(value: Any, prefix: str = "") -> Dict[str, Any]:
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


# -------------------------------------------------------------- requests


class _CaptureHandler(BaseHTTPRequestHandler):
    """Records each request body; answers a minimal stream (one role delta,
    the finish, the usage chunk, ``[DONE]``)."""

    protocol_version = "HTTP/1.1"
    bodies: List[Dict[str, Any]] = []

    def log_message(self, fmt, *args):  # noqa: D401 - http.server contract
        pass  # The capture is silent: the generator prints its own summary.

    def do_POST(self):  # noqa: N802 - http.server contract
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        type(self).bodies.append({"path": self.path, "body": body})
        chunk = {
            "id": "c",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}}],
        }
        finish = dict(chunk, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])
        usage = dict(
            chunk,
            choices=[],
            usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )
        events = [chunk, finish, usage]
        data = b"".join(f"data: {json.dumps(e)}\n\n".encode() for e in events)
        data += b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _shape(value: Any, prefix: str, out: Dict[str, str]) -> None:
    """``path -> JSON type`` for every field of ``value``; lists merge their items."""
    if isinstance(value, dict):
        if prefix:
            out[prefix] = "object"
        for key, item in value.items():
            _shape(item, f"{prefix}.{key}" if prefix else key, out)
    elif isinstance(value, list):
        out[prefix] = "array"
        for item in value:
            _shape(item, f"{prefix}[]", out)
    elif isinstance(value, bool):
        out[prefix] = f"bool:{str(value).lower()}"
    elif isinstance(value, (int, float)):
        out[prefix] = "number"
    elif value is None:
        out[prefix] = "null"
    else:
        out[prefix] = "string"


CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
}


def chat_client(engine_cls, handle: Dict[str, Any], *, title: bool):
    """The client ``build_chat_model`` builds for ``handle`` through
    ``engine_cls``'s translation, ready to stream: a chat turn (a sampling
    profile with every optional key, a reasoning effort, the calculator
    tool) or a title (``disable_thinking``, no tool)."""
    from src.agents import model_factory
    from src.database.generation_hints import SamplingDefaults

    class _Engine:
        _translate_payload_kwargs = engine_cls._translate_payload_kwargs
        _payload_model_value = staticmethod(engine_cls._payload_model_value)

        @staticmethod
        def get_model_and_tokenizer(_llm_id, _link):
            return handle, None

    sampling = SamplingDefaults(
        temperature=0.7,
        top_p=0.9,
        max_tokens=512,
        repetition_penalty=1.1,
        repetition_context_size=64,
        max_tokens_cap=4096,
        source="contract",
        top_k=40,
        min_p=0.05,
        presence_penalty=0.5,
    )
    with (
        mock.patch.object(model_factory.config, "LLM_Engine", _Engine),
        mock.patch.object(model_factory, "working_context_tokens", return_value=None),
        mock.patch.object(model_factory, "budget_digit_tokens", return_value=1.0),
    ):
        client = model_factory.build_chat_model(
            SimpleNamespace(id=1, link="<link>"),
            temperature=0.7,
            top_p=0.9,
            max_tokens=12 if title else 16,
            disable_thinking=title,
            auto_output_budget=False,
            sampling=None if title else sampling,
            effort_plan=None if title else SimpleNamespace(wire_effort="low"),
        )
    return client if title else client.bind_tools([CALCULATOR_TOOL])


def _capture(engine_cls, *, title: bool) -> Dict[str, str]:
    """The fields of the body ``chat_client`` sends, captured on a socket."""
    _CaptureHandler.bodies = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CaptureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        handle = {
            "base_url": f"http://127.0.0.1:{server.server_address[1]}",
            "alias": ALIAS,
            "model_path": "<model>",
            "api_key": API_KEY,
        }
        runnable = chat_client(engine_cls, handle, title=title)
        messages = [("system", "be brief"), ("user", "what is 6*7?")]

        async def _run() -> None:
            async for _chunk in runnable.astream(messages):
                pass

        asyncio.run(_run())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
    (request,) = _CaptureHandler.bodies
    shape: Dict[str, str] = {"<path>": request["path"]}
    _shape(request["body"], "", shape)
    # The tool's own JSON schema is this generator's input, not the client's.
    schema = "tools[].function.parameters."
    return dict(sorted((k, v) for k, v in shape.items() if not k.startswith(schema)))


def requests_section() -> Dict[str, Dict[str, str]]:
    from src.engines.cpu_engine import CPU_Engine
    from src.engines.mlx_engine import MLX_Engine

    return {
        "llama-chat-turn": _capture(CPU_Engine, title=False),
        "llama-title": _capture(CPU_Engine, title=True),
        "mlx-chat-turn": _capture(MLX_Engine, title=False),
        "mlx-title": _capture(MLX_Engine, title=True),
    }


# ----------------------------------------------------------------- reads

#: The functions that parse what a child answers. ``root``: the parameter
#: holding the decoded JSON, or ``None`` when the function decodes it itself
#: (a variable assigned from ``<response>.json()``).
FIELD_READERS: Tuple[Dict[str, Any], ...] = (
    {
        "what": "chat-stream-chunk",
        "file": "backend/src/agents/reasoning_stream.py",
        "function": "extract_reasoning_delta",
        "root": "raw_chunk",
    },
    {
        "what": "llama-props",
        "file": "backend/src/engines/base_llama_cpp_engine.py",
        "function": "BaseLlamaCppEngine._read_props",
        "root": None,
    },
    {
        "what": "mlx-settings",
        "file": "backend/src/engines/mlx_engine.py",
        "function": "MLX_Engine._unconfirmed",
        "root": None,
    },
    {
        "what": "mlx-settings",
        "file": "backend/src/engines/mlx_engine.py",
        "function": "MLX_Engine._live_max_kv_size",
        "root": None,
    },
    {
        "what": "embeddings",
        "file": "backend/src/ingestion/embedder_child.py",
        "function": "embed_texts",
        "root": None,
    },
    {
        "what": "chat-error-body",
        "file": "backend/src/agents/overflow.py",
        "function": "_parse_llama_body",
        "root": "body",
    },
)
#: Where a function that decodes a child's JSON answer must be designated.
FIELD_READER_SCOPE = ("backend/src/engines", "backend/src/ingestion", "backend/src/agents")
#: Calls that hand their first argument through unchanged.
_PASS_THROUGH = {"sorted", "list", "tuple", "reversed"}


class UnresolvedRead(Exception):
    """A field read whose key is not a literal the walk can resolve."""


def _module_strings(tree: ast.Module) -> Dict[str, Tuple[str, ...]]:
    """Module-level names bound to a string or a tuple/list of strings."""
    out: Dict[str, Tuple[str, ...]] = {}
    for node in tree.body:
        targets: List[ast.AST] = []
        value: Optional[ast.AST] = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                out[target.id] = (value.value,)
            elif isinstance(value, (ast.Tuple, ast.List)) and all(
                isinstance(e, ast.Constant) and isinstance(e.value, str) for e in value.elts
            ):
                out[target.id] = tuple(e.value for e in value.elts)
    return out


def find_function(tree: ast.Module, qualname: str) -> ast.AST:
    node: ast.AST = tree
    for part in qualname.split("."):
        node = next(
            child
            for child in ast.iter_child_nodes(node)
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and child.name == part
        )
    return node


class _FieldWalk:
    """Follows the decoded JSON through one function and records every field
    read on it: ``x.get("k")`` and ``x["k"]``, as dotted paths from the root
    (``choices[].delta.reasoning``)."""

    def __init__(self, function: ast.AST, root: Optional[str], strings) -> None:
        self.function = function
        self.strings = strings
        self.env: Dict[str, Set[str]] = {}
        self.loop_keys: Dict[str, Tuple[str, ...]] = {}
        self.reads: Set[str] = set()
        if root is not None:
            self.env[root] = {""}

    # -- expressions ---------------------------------------------------

    def paths(self, node: ast.AST) -> Set[str]:
        """The paths ``node`` evaluates to (empty: not the decoded JSON)."""
        if isinstance(node, ast.Name):
            return set(self.env.get(node.id, set()))
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "json" and not node.args:
                return {""}
            if isinstance(func, ast.Attribute) and func.attr == "get":
                base = self.paths(func.value)
                if base and node.args:
                    return {_join(p, k) for p in base for k in self.keys(node.args[0])}
                return set()
            if isinstance(func, ast.Name) and func.id in _PASS_THROUGH and node.args:
                return self.paths(node.args[0])
            return set()
        if isinstance(node, ast.Subscript):
            base = self.paths(node.value)
            if not base:
                return set()
            index = node.slice
            if isinstance(index, ast.Constant) and isinstance(index.value, int):
                return {f"{p}[]" for p in base}
            if isinstance(index, ast.Slice):
                return base
            return {_join(p, k) for p in base for k in self.keys(index)}
        if isinstance(node, ast.IfExp):
            return self.paths(node.body) | self.paths(node.orelse)
        if isinstance(node, ast.BoolOp):
            return set().union(*(self.paths(v) for v in node.values))
        return set()

    def keys(self, node: ast.AST) -> Tuple[str, ...]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return (node.value,)
        if isinstance(node, ast.Name):
            if node.id in self.loop_keys:
                return self.loop_keys[node.id]
            if node.id in self.strings and node.id not in self.env:
                return self.strings[node.id]
        line = getattr(node, "lineno", "?")
        raise UnresolvedRead(f"line {line}: a field read whose key is {ast.unparse(node)!r}")

    # -- statements ----------------------------------------------------

    def bind(self, target: ast.AST, paths: Set[str]) -> None:
        if isinstance(target, ast.Name):
            if paths:
                self.env[target.id] = set(paths)
            else:
                self.env.pop(target.id, None)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self.bind(element, {f"{p}[]" for p in paths})

    def scopes(self, node: ast.AST) -> None:
        """Comprehension and lambda variables bound to the decoded JSON."""
        for child in ast.walk(node):
            if isinstance(child, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                for generator in child.generators:
                    self.bind(generator.target, {f"{p}[]" for p in self.paths(generator.iter)})
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "sorted"
                and child.args
            ):
                items = {f"{p}[]" for p in self.paths(child.args[0])}
                for keyword in child.keywords:
                    if keyword.arg == "key" and isinstance(keyword.value, ast.Lambda):
                        for arg in keyword.value.args.args:
                            self.bind(ast.Name(id=arg.arg), items)

    def record(self, node: ast.AST) -> None:
        for child in ast.walk(node):
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                if child.func.attr == "get" and self.paths(child.func.value) and child.args:
                    self.reads |= self.paths(child)
            elif isinstance(child, ast.Subscript) and self.paths(child.value):
                if not (
                    isinstance(child.slice, ast.Constant) and isinstance(child.slice.value, int)
                ) and not isinstance(child.slice, ast.Slice):
                    self.reads |= self.paths(child)

    def statements(self, body: List[ast.stmt]) -> None:
        for statement in body:
            self.scopes(statement)
            if isinstance(statement, ast.Assign):
                self.record(statement.value)
                for target in statement.targets:
                    self.bind(target, self.paths(statement.value))
            elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
                self.record(statement.value)
                self.bind(statement.target, self.paths(statement.value))
            elif isinstance(statement, (ast.For, ast.AsyncFor)):
                self.record(statement.iter)
                iterated = self.paths(statement.iter)
                if iterated:
                    self.bind(statement.target, {f"{p}[]" for p in iterated})
                elif isinstance(statement.target, ast.Name) and isinstance(
                    statement.iter, ast.Name
                ):
                    if statement.iter.id in self.strings:
                        self.loop_keys[statement.target.id] = self.strings[statement.iter.id]
                self.statements(statement.body)
                self.statements(statement.orelse)
            elif isinstance(statement, (ast.If, ast.While)):
                self.record(statement.test)
                self.statements(statement.body)
                self.statements(statement.orelse)
            elif isinstance(statement, (ast.With, ast.AsyncWith)):
                for item in statement.items:
                    self.record(item.context_expr)
                self.statements(statement.body)
            elif isinstance(statement, ast.Try):
                self.statements(statement.body)
                for handler in statement.handlers:
                    self.statements(handler.body)
                self.statements(statement.orelse)
                self.statements(statement.finalbody)
            elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            else:
                self.record(statement)

    def run(self) -> Set[str]:
        # Twice: a name bound late in a loop body reaches the reads before it.
        self.statements(self.function.body)
        self.statements(self.function.body)
        return self.reads


def _join(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


def field_reads(source: str, qualname: str, root: Optional[str]) -> Set[str]:
    """The fields ``qualname`` in ``source`` reads on its decoded JSON."""
    tree = ast.parse(source)
    return _FieldWalk(find_function(tree, qualname), root, _module_strings(tree)).run()


def reads_section() -> Dict[str, List[str]]:
    out: Dict[str, Set[str]] = {}
    for reader in FIELD_READERS:
        source = (REPO_ROOT / reader["file"]).read_text(encoding="utf-8")
        found = field_reads(source, reader["function"], reader["root"])
        if not found:
            raise ValueError(f"{reader['file']}::{reader['function']} reads no field")
        out.setdefault(reader["what"], set()).update(found)
    return {what: sorted(paths) for what, paths in sorted(out.items())}


def undesignated_json_decoders() -> List[str]:
    """``file::function`` of each function in ``FIELD_READER_SCOPE`` that
    calls ``<x>.json()`` and is not in ``FIELD_READERS``."""
    designated = {(r["file"], r["function"]) for r in FIELD_READERS}
    found: List[str] = []
    for scope in FIELD_READER_SCOPE:
        for path in sorted((REPO_ROOT / scope).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for qualname, function in _functions(tree):
                if (
                    any(
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "json"
                        and not node.args
                        for node in ast.walk(function)
                    )
                    and (_rel(path), qualname) not in designated
                ):
                    found.append(f"{_rel(path)}::{qualname}")
    return found


def _functions(tree: ast.AST, prefix: str = "") -> Iterator[Tuple[str, ast.AST]]:
    for child in ast.iter_child_nodes(tree):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield f"{prefix}{child.name}", child
        elif isinstance(child, ast.ClassDef):
            yield from _functions(child, f"{prefix}{child.name}.")


# --------------------------------------------------------------- the file


def generate() -> Dict[str, Any]:
    """The contract, as the backend's code builds it now."""
    return {
        "version": CONTRACT_VERSION,
        "spawn": spawn_section(),
        "endpoints": endpoints_section(),
        "kwargs": kwargs_section(),
        "requests": requests_section(),
        "reads": reads_section(),
    }


def canonical(contract: Dict[str, Any]) -> bytes:
    """The form the hash is taken on: independent of indentation and line
    endings (a checkout may turn ``\\n`` into ``\\r\\n``)."""
    return json.dumps(contract, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "ascii"
    )


def contract_hash(contract: Dict[str, Any]) -> str:
    return hashlib.sha256(canonical(contract)).hexdigest()


def differences(stored: Any, live: Any, path: str = "") -> List[str]:
    """Each difference between the stored contract and a fresh generation."""
    where = path or "contract"
    if isinstance(stored, dict) and isinstance(live, dict):
        out: List[str] = []
        for key in sorted(set(stored) | set(live)):
            here = f"{path}.{key}" if path else key
            if key not in live:
                out.append(f"{here}: in the contract, no longer built by the backend")
            elif key not in stored:
                out.append(f"{here}: built by the backend, not in the contract")
            else:
                out.extend(differences(stored[key], live[key], here))
        return out
    if stored != live:
        return [f"{where}: contract {stored!r}, backend {live!r}"]
    return []
