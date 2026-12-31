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
- ``endpoints``: each route the backend calls on each server, read from
  every HTTP call of ``backend/src/engines``, ``ingestion`` and ``agents``
  (a call whose route cannot be resolved, or a module that maps to no
  server, fails);
- ``kwargs``: the engine-agnostic sampling names each engine renames or adds
  (``_translate_payload_kwargs``);
- ``requests``: every body the backend sends a child, as it sends it, by
  server: the real code (the chat client ``build_chat_model`` builds, the
  readiness ping, the MLX barrier, prefix-cache reset and settings PATCH, the
  embedding probe and batch) run against a local socket that records it;
- ``reads``: the fields the backend reads in what the servers answer (the
  stream chunks, ``/props``, ``/v1/settings``, ``/v1/embeddings``, the
  context-overflow error), found by an AST walk of the designated functions
  (``FIELD_READERS``) that fails closed on any use it cannot resolve. A
  function that decodes JSON or receives raw chunks and is neither designated
  nor listed in ``NOT_WIRE_DECODERS`` fails the guard.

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
import socketserver
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple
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


class _Server(ThreadingHTTPServer):
    def server_bind(self):
        # No reverse DNS lookup (HTTPServer names itself with socket.getfqdn,
        # about 30 s on GitHub's hosted macOS runners): the name is unused.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


#: The llama.cpp chat spawns the contract records: engine, model folder
#: (``vision``: a model beside a projector) and spawn context. Each name the
#: spawn argv branches on is taken both ways by an engine's variants
#: (``uncovered_spawn_branches``): the window the spawn context sized
#: (``ctx_size``) or left to llama-server's fit, a projector or none.
SPAWN_VARIANTS: Dict[str, Tuple[str, str, Dict[str, Any]]] = {
    "cpu": ("CPU_Engine", "text", {"ctx_size": CTX}),
    "cpu-unsized": ("CPU_Engine", "text", {}),
    "cpu-vision": ("CPU_Engine", "vision", {"ctx_size": CTX}),
    "cuda": ("CUDA_Engine", "text", {"ctx_size": CTX}),
    "cuda-unsized": ("CUDA_Engine", "text", {}),
    "cuda-vision": ("CUDA_Engine", "vision", {"ctx_size": CTX}),
}


def _rel(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT).as_posix()


# ----------------------------------------------------------------- spawn


#: How the request capture builds the machine paths it hands the backend
#: (the MLX embedder's model folder). ``Path`` on every OS; the tests swap in
#: ``PureWindowsPath`` and ``PurePosixPath`` to prove the contract is the same
#: whatever the separator.
PATH_FACTORY: Callable[..., PurePath] = Path


def path_forms(value: Any) -> Set[str]:
    """Every spelling of a machine path the backend may write: ``str`` (the
    OS's separator), ``as_posix``, both without the drive, and the JSON
    escape of the backslashed one. A value that is not a path is itself."""
    if not isinstance(value, PurePath):
        return {str(value)}
    forms: Set[str] = set()
    for flavour in (PureWindowsPath, PurePosixPath):
        spelled = flavour(value)
        for text in (str(spelled), spelled.as_posix()):
            forms.add(text)
            if spelled.drive and text.startswith(spelled.drive):
                forms.add(text[len(spelled.drive) :])
    forms |= {json.dumps(form)[1:-1] for form in list(forms)}
    return {form for form in forms if form not in ("", ".", "/", "\\")}


class _Normalizer:
    """Machine values -> placeholders, token by token (exact matches); a
    path is matched in every form it can be written in (``path_forms``)."""

    def __init__(self) -> None:
        self.values: Dict[str, str] = {
            str(PORT): "<port>",
            API_KEY: "<api-key>",
            ALIAS: "<alias>",
            str(CTX): "<ctx>",
            GPU_UUID: "<gpu-uuid>",
        }

    def add(self, value: Any, placeholder: str) -> None:
        for form in path_forms(value):
            self.values[form] = placeholder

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
            if value in self.values:
                changed[key] = self.values[value]
                continue
            # Longest first: a path that holds a number is replaced whole
            # before the number could be.
            for raw in sorted(self.values, key=len, reverse=True):
                value = value.replace(raw, self.values[raw])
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
        engines = {"CPU_Engine": CPU_Engine, "CUDA_Engine": CUDA_Engine}
        folders = {"text": text_dir, "vision": vision_dir}
        variants = {
            name: argv(engines[engine], folders[model], **ctx)
            for name, (engine, model, ctx) in SPAWN_VARIANTS.items()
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
    from src.launcher import windows_job

    program = work / "llama-server-embedding"
    model = work / "e5.gguf"
    norm.add(program, "<llama-server>")
    norm.add(model, "<model>")
    calls: List[Dict[str, Any]] = []
    with (
        _spawn_environment() as parent,
        mock.patch.object(llama_embedder, "_find_llama_server", return_value=program),
        mock.patch.object(llama_embedder.subprocess, "Popen", _recorder_factory(calls)),
        # The recorder starts no process: on Windows its pid goes in no job.
        mock.patch.object(windows_job, "contain_suspended_child", return_value=None),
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


# ------------------------------------------------------- spawn variants


def spawn_branches(source: str, qualname: str) -> Set[str]:
    """The names the tests of ``qualname``'s ``if``s and conditional
    expressions read: what its argv branches on."""
    function = find_function(ast.parse(source), qualname)
    names: Set[str] = set()
    for node in ast.walk(function):
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            names |= {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
    return names - {"None", "True", "False", "isinstance"}


#: The functions whose branches shape a llama.cpp chat argv, per engine.
_SPAWN_FUNCTIONS = {
    "CPU_Engine": (
        ("backend/src/engines/base_llama_cpp_engine.py", "BaseLlamaCppEngine._full_spawn_argv"),
        ("backend/src/engines/cpu_engine.py", "CPU_Engine._build_spawn_argv"),
    ),
    "CUDA_Engine": (
        ("backend/src/engines/base_llama_cpp_engine.py", "BaseLlamaCppEngine._full_spawn_argv"),
        ("backend/src/engines/cuda_engine.py", "CUDA_Engine._build_spawn_argv"),
    ),
}


def uncovered_spawn_branches() -> List[str]:
    """``<engine>: <name>`` for each name a spawn branches on that no
    variant of ``SPAWN_VARIANTS`` takes both ways (given and not given)."""
    out: List[str] = []
    for engine, functions in _SPAWN_FUNCTIONS.items():
        names: Set[str] = set()
        for relative, qualname in functions:
            names |= spawn_branches((REPO_ROOT / relative).read_text(encoding="utf-8"), qualname)
        covers = [
            set(ctx) | ({"mmproj"} if model == "vision" else set())
            for name, (variant_engine, model, ctx) in SPAWN_VARIANTS.items()
            if variant_engine == engine
        ]
        for name in sorted(names):
            taken = sum(name in cover for cover in covers)
            if not 0 < taken < len(covers):
                out.append(f"{engine}: {name}")
    return out


# ------------------------------------------------------------- endpoints

#: Which servers each module talks to: every HTTP call of the module counts
#: for each of them. A module of ``HTTP_SCOPE`` that makes an HTTP call and
#: is not here fails the guard.
ENDPOINT_MODULES: Dict[str, Tuple[str, ...]] = {
    "backend/src/engines/base_chat_server_engine.py": ("llama-chat", "mlx-chat"),
    "backend/src/engines/base_llama_cpp_engine.py": ("llama-chat",),
    "backend/src/engines/mlx_engine.py": ("mlx-chat",),
    "backend/src/ingestion/embedder_child.py": ("llama-embedding", "mlx-embedding"),
}
HTTP_SCOPE = ("backend/src/engines", "backend/src/ingestion", "backend/src/agents")
#: The chat turns go through ``langchain_openai`` (``model_factory`` points it
#: at ``<base_url>/v1``), whose route the AST walk cannot see.
CHAT_CLIENT_ENDPOINT = ("POST", "/v1/chat/completions")
_HTTP_VERBS = {"get": "GET", "post": "POST", "patch": "PATCH", "put": "PUT", "delete": "DELETE"}
_HTTP_MODULES = ("requests", "httpx")
_HTTP_CLIENTS = {"Session", "Client", "AsyncClient"}


def _literal_route(node: Optional[ast.AST]) -> Optional[str]:
    if isinstance(node, ast.JoinedStr) and node.values:
        last = node.values[-1]
        if isinstance(last, ast.Constant) and isinstance(last.value, str):
            if last.value.startswith("/"):
                return last.value
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and "/" in node.value:
        route = "/" + node.value.split("/", 3)[-1] if "://" in node.value else node.value
        return route if route.startswith("/") else None
    return None


def _is_client_factory(node: ast.AST) -> bool:
    """``requests.Session()``, ``httpx.Client()``, ``httpx.AsyncClient()``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in _HTTP_CLIENTS
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in _HTTP_MODULES
    )


def http_calls(source: str, where: str) -> Set[Tuple[str, str]]:
    """``(METHOD, route)`` of every HTTP call in ``source``:
    ``requests``/``httpx`` verbs and ``.request(method, url)``, and the same on
    a session or client they built. A call whose route is not literal (an
    f-string ending in ``/route``, or a name the module assigns one route to)
    raises."""
    tree = ast.parse(source)
    module_routes: Dict[str, Set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            route = _literal_route(node.value)
            for target in node.targets:
                if isinstance(target, ast.Name) and route is not None:
                    module_routes.setdefault(target.id, set()).add(route)
    found: Set[Tuple[str, str]] = set()
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        assigned: Dict[str, ast.AST] = {}
        clients: Set[str] = set()
        for node in ast.walk(function):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assigned[target.id] = node.value
                        if _is_client_factory(node.value):
                            clients.add(target.id)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if _is_client_factory(item.context_expr) and isinstance(
                        item.optional_vars, ast.Name
                    ):
                        clients.add(item.optional_vars.id)
        for node in ast.walk(function):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            owner = node.func.value
            if not (
                isinstance(owner, ast.Name) and (owner.id in _HTTP_MODULES or owner.id in clients)
            ):
                continue
            verb = node.func.attr
            if verb == "request":
                method_node = node.args[0] if node.args else None
                url = node.args[1] if len(node.args) > 1 else None
                method = (
                    method_node.value.upper()
                    if isinstance(method_node, ast.Constant) and isinstance(method_node.value, str)
                    else None
                )
            elif verb in _HTTP_VERBS:
                method = _HTTP_VERBS[verb]
                url = node.args[0] if node.args else None
            else:
                continue
            for keyword in node.keywords:
                if keyword.arg == "url":
                    url = keyword.value
            if isinstance(url, ast.Name):
                if url.id in assigned:
                    route = _literal_route(assigned[url.id])
                elif len(module_routes.get(url.id, set())) == 1:
                    route = next(iter(module_routes[url.id]))
                else:
                    route = None
            else:
                route = _literal_route(url)
            if route is None or method is None:
                raise ValueError(
                    f"{where}:{node.lineno}: {ast.unparse(node.func)} with no literal route "
                    f"or method"
                )
            found.add((method, route))
    return found


def _scope_files(scope: Tuple[str, ...]) -> Iterator[Path]:
    for directory in scope:
        yield from sorted((REPO_ROOT / directory).rglob("*.py"))


def unmapped_http_modules() -> List[str]:
    """Modules of ``HTTP_SCOPE`` that make an HTTP call and map to no server."""
    out: List[str] = []
    for path in _scope_files(HTTP_SCOPE):
        relative = _rel(path)
        if relative not in ENDPOINT_MODULES and http_calls(
            path.read_text(encoding="utf-8"), relative
        ):
            out.append(relative)
    return out


def endpoints_section() -> Dict[str, List[str]]:
    unmapped = unmapped_http_modules()
    if unmapped:
        raise ValueError(f"HTTP calls in modules mapped to no server: {unmapped}")
    servers: Dict[str, Set[Tuple[str, str]]] = {}
    for relative, names in ENDPOINT_MODULES.items():
        calls = http_calls((REPO_ROOT / relative).read_text(encoding="utf-8"), relative)
        for name in names:
            servers.setdefault(name, set()).update(calls)
    for name in ("llama-chat", "mlx-chat"):
        servers[name].add(CHAT_CLIENT_ENDPOINT)
    return {
        name: [f"{method} {route}" for method, route in sorted(calls, key=lambda c: (c[1], c[0]))]
        for name, calls in sorted(servers.items())
    }


# ---------------------------------------------------------------- kwargs


def _sampling():
    """A sampling profile with every optional key set."""
    from src.database.generation_hints import SamplingDefaults

    return SamplingDefaults(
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


def _probe_kwargs() -> Dict[str, Any]:
    """Every name the sampling profile can put on the wire
    (``SamplingDefaults.wire_kwargs``) and the title's thinking switch."""
    return {**_sampling().wire_kwargs(), "enable_thinking": False}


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
    """Records each request (method, route, body) and answers it the way the
    calling code needs to go on: ``/health`` 200, a stream or a completion,
    the settings it was sent, one vector per input."""

    protocol_version = "HTTP/1.1"
    recorded: List[Dict[str, Any]] = []

    def log_message(self, fmt, *args):  # noqa: D401 - http.server contract
        pass  # The capture is silent: the generator prints its own summary.

    def _answer(self, payload: Any, content_type: str = "application/json") -> None:
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _handle(self, method: str) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        body = json.loads(raw) if raw else None
        if self.path != "/health":
            type(self).recorded.append({"route": f"{method} {self.path}", "body": body})
        if self.path == "/v1/embeddings":
            inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
            self._answer({"data": [{"index": i, "embedding": [0.0]} for i in range(len(inputs))]})
        elif self.path == "/v1/settings":
            bound = (body or {}).get("max_kv_size")
            self._answer({"applied": {"max_kv_size": bound}, "current": {"max_kv_size": bound}})
        elif self.path == "/v1/chat/completions" and body.get("stream"):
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
            data = b"".join(f"data: {json.dumps(e)}\n\n".encode() for e in (chunk, finish, usage))
            self._answer(data + b"data: [DONE]\n\n", "text/event-stream")
        elif self.path == "/v1/chat/completions":
            message = {"role": "assistant", "content": "ok"}
            self._answer({"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})
        else:
            self._answer({"status": "ok"})

    def do_GET(self):  # noqa: N802 - http.server contract
        self._handle("GET")

    def do_POST(self):  # noqa: N802 - http.server contract
        self._handle("POST")

    def do_PATCH(self):  # noqa: N802 - http.server contract
        self._handle("PATCH")


@contextlib.contextmanager
def _capture_server() -> Iterator[str]:
    _CaptureHandler.recorded = []
    server = _Server(("127.0.0.1", 0), _CaptureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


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
#: The model field of the MLX requests (the child's model path).
MODEL_PATH = "<model>"


def chat_client(engine_cls, handle: Dict[str, Any], *, title: bool):
    """The client ``build_chat_model`` builds for ``handle`` through
    ``engine_cls``'s translation, ready to stream: a chat turn (a sampling
    profile with every optional key, a reasoning effort, the calculator
    tool) or a title (``disable_thinking``, no tool)."""
    from src.agents import model_factory
    from src.engines.base_engine import ModelRef

    class _Engine:
        _translate_payload_kwargs = engine_cls._translate_payload_kwargs
        _payload_model_value = staticmethod(engine_cls._payload_model_value)

        @staticmethod
        def get_model_and_tokenizer(_llm_id, _link):
            return handle, None

    with (
        mock.patch.object(model_factory.config, "LLM_Engine", _Engine),
        mock.patch.object(model_factory, "working_context_tokens", return_value=None),
        mock.patch.object(model_factory, "budget_digit_tokens", return_value=1.0),
    ):
        client = model_factory.build_chat_model(
            ModelRef(1, "<link>"),
            temperature=0.7,
            top_p=0.9,
            max_tokens=12 if title else 16,
            disable_thinking=title,
            auto_output_budget=False,
            sampling=None if title else _sampling(),
            effort_plan=None if title else SimpleNamespace(wire_effort="low"),
        )
    return client if title else client.bind_tools([CALCULATOR_TOOL])


def summary_client(engine_cls, handle: Dict[str, Any]):
    """The client a compaction's summary is written with
    (``AgentRunner._compaction_setup``): the conversation's sampling profile
    (the chat turn's), no reasoning, a bounded answer, no automatic output
    budget and no preflight retry."""
    from src.agents import model_factory
    from src.agents.reasoning_effort import NO_REASONING_PLAN
    from src.engines.base_engine import ModelRef

    class _Engine:
        _translate_payload_kwargs = engine_cls._translate_payload_kwargs
        _payload_model_value = staticmethod(engine_cls._payload_model_value)

        @staticmethod
        def get_model_and_tokenizer(_llm_id, _link):
            return handle, None

    with (
        mock.patch.object(model_factory.config, "LLM_Engine", _Engine),
        mock.patch.object(model_factory, "working_context_tokens", return_value=None),
        mock.patch.object(model_factory, "budget_digit_tokens", return_value=1.0),
    ):
        return model_factory.build_chat_model(
            ModelRef(1, "<link>"),
            temperature=0.7,
            top_p=0.9,
            max_tokens=16,
            sampling=_sampling(),
            effort_plan=NO_REASONING_PLAN,
            auto_output_budget=False,
            preflight_retry=False,
        )


#: The image of the summary request that carries one: a 1 x 1 PNG.
SUMMARY_IMAGE_URL = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4"
    "//8/AAX+Av4N70a4AAAAAElFTkSuQmCC"
)


def summary_pool(images: bool) -> List[Any]:
    """The part of a conversation a compaction summarizes: a question and
    its answer, the question carrying an image when ``images``."""
    from langchain_core.messages import AIMessage, HumanMessage

    question: Any = "my name is Ada, what is 6*7?"
    if images:
        question = [
            {"type": "text", "text": "my name is Ada, what is in this picture?"},
            {"type": "image_url", "image_url": {"url": SUMMARY_IMAGE_URL}},
        ]
    return [HumanMessage(question, id="h1"), AIMessage("42, Ada.", id="a1")]


def shown_image_messages() -> List[Any]:
    """A step that showed an image (``look``), as the next request of its turn
    carries it: the tool's result without it, then a user message that holds
    it (``middleware.show_images``)."""
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from src.agents.middleware import show_images

    name = CALCULATOR_TOOL["function"]["name"]
    call = {"name": name, "args": {"expression": "6*7"}, "id": "call00001"}
    result = [
        {"type": "text", "text": "photo.png: shown to you after this result"},
        {"type": "image_url", "image_url": {"url": SUMMARY_IMAGE_URL}},
    ]
    return show_images(
        [
            HumanMessage("what colour is it?"),
            AIMessage("", tool_calls=[call]),
            ToolMessage(result, tool_call_id=call["id"], name=name),
        ]
    )


def _normalized_body(value: Any, norm: "_Normalizer", key: str = "") -> Any:
    """A recorded body with its machine and random values as placeholders:
    a string that is a known machine value, in any of its forms, and the
    random ``seed``."""
    if isinstance(value, dict):
        return {k: _normalized_body(v, norm, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalized_body(v, norm, key) for v in value]
    if key == "seed":
        return "<seed>"
    if isinstance(value, str) and value in norm.values:
        return norm.values[value]
    return value


def _captured(action, norm: "_Normalizer") -> List[Dict[str, Any]]:
    """Run ``action(base_url)`` against the capture server; the requests it
    sent (``/health`` aside), normalized, in order."""
    with _capture_server() as base:
        action(base)
    return [
        {"route": r["route"], "body": _normalized_body(r["body"], norm)}
        for r in _CaptureHandler.recorded
    ]


def _one(action, norm: Optional["_Normalizer"] = None) -> Dict[str, Any]:
    (request,) = _captured(action, norm or _Normalizer())
    return request


def _chat_requests(engine_cls, model_field: str) -> Dict[str, Dict[str, Any]]:
    def turn(title: bool, messages: Optional[List[Any]] = None):
        def action(base: str) -> None:
            handle = {
                "base_url": base,
                "alias": ALIAS,
                "model_path": MODEL_PATH,
                "api_key": API_KEY,
            }
            runnable = chat_client(engine_cls, handle, title=title)

            async def _run() -> None:
                async for _chunk in runnable.astream(
                    messages or [("system", "be brief"), ("user", "what is 6*7?")]
                ):
                    pass

            asyncio.run(_run())

        return action

    def summary(images: bool):
        def action(base: str) -> None:
            from src.agents.runner import summary_request

            handle = {
                "base_url": base,
                "alias": ALIAS,
                "model_path": MODEL_PATH,
                "api_key": API_KEY,
            }
            client = summary_client(engine_cls, handle)
            asyncio.run(client.ainvoke(summary_request(summary_pool(images))))

        return action

    def ping(base: str) -> None:
        engine_cls._probe_ready(base, model_field=model_field, api_key=API_KEY, probe_timeout_s=10)

    return {
        "chat-turn": _one(turn(False)),
        "shown-image": _one(turn(False, shown_image_messages())),
        "title": _one(turn(True)),
        "summary": _one(summary(False)),
        "summary-images": _one(summary(True)),
        "ping": _one(ping),
    }


def _mlx_control_requests() -> Dict[str, Dict[str, Any]]:
    from src.engines.mlx_engine import MLX_Engine

    def handle(base: str) -> Dict[str, Any]:
        return {"base_url": base, "model_path": MODEL_PATH, "api_key": API_KEY}

    def barrier(base: str) -> None:
        headers = {"Authorization": f"Bearer {API_KEY}"}
        MLX_Engine._send_barrier(handle(base), headers, reason="contract", timeout_s=10)

    def reset(base: str) -> None:
        MLX_Engine._reset_prefix_cache(handle(base), reason="contract")

    def settings(base: str) -> None:
        MLX_Engine._apply_max_kv_size(handle(base), CTX)

    out = {"barrier": _one(barrier), "cache-reset": _one(reset), "settings": _one(settings)}
    out["settings"]["body"] = {"max_kv_size": "<ctx>"}
    return out


def _embedding_requests(adapter_module, model_path: PurePath) -> Dict[str, Dict[str, Any]]:
    from src.ingestion import embedder_child

    model_value = adapter_module.model_value(model_path)
    norm = _Normalizer()
    norm.add(model_path, MODEL_PATH)

    def handle(base: str) -> Dict[str, Any]:
        return {
            "base_url": base,
            "api_key": API_KEY,
            "model_value": model_value,
            "port": PORT,
            "proc": None,
        }

    adapter = SimpleNamespace(is_alive=lambda _proc: True, server_name="embedding child")

    def probe(base: str) -> None:
        embedder_child._probe_ready(adapter, handle(base))

    def batch(base: str) -> None:
        with (
            mock.patch.object(embedder_child, "_require_adapter", return_value=adapter),
            mock.patch.object(embedder_child, "ensure_embedder_running", return_value=handle(base)),
            mock.patch.object(embedder_child, "_touch"),
        ):
            embedder_child.embed_texts(["passage: one", "passage: two"])

    return {"probe": _one(probe, norm), "batch": _one(batch, norm)}


def requests_section() -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Each body the backend sends a child, as it sends it, by server."""
    from src.engines.cpu_engine import CPU_Engine
    from src.engines.mlx_engine import MLX_Engine
    from src.ingestion import llama_embedder, mlx_embedder

    return {
        "llama-chat": _chat_requests(CPU_Engine, ALIAS),
        "llama-embedding": _embedding_requests(llama_embedder, PATH_FACTORY("/models/e5-f16.gguf")),
        "mlx-chat": {**_chat_requests(MLX_Engine, MODEL_PATH), **_mlx_control_requests()},
        "mlx-embedding": _embedding_requests(mlx_embedder, PATH_FACTORY("/models/e5")),
    }


# ----------------------------------------------------------------- reads

#: The functions that parse what a child answers, or receive it. ``roots``:
#: the names bound to the decoded JSON and their path (``""``: the whole
#: answer); ``decodes``: the function decodes it itself (``.json()``,
#: ``json.loads``); ``escapes``: where a value read from it may leave the
#: function, each with where it goes (``leaf``: a scalar the caller uses as
#: is; a ``file::function``: a designated reader that reads on). A
#: function without roots is only followed, from a designated caller.
FIELD_READERS: Tuple[Dict[str, Any], ...] = (
    {
        "what": "chat-stream-chunk",
        "file": "backend/src/agents/reasoning_stream.py",
        "function": "extract_reasoning_delta",
        "roots": {"raw_chunk": ""},
        "escapes": {"return": "leaf: the reasoning text"},
    },
    {
        "what": "chat-stream-chunk",
        "file": "backend/src/agents/chat_model.py",
        "function": "erudi_chat_openai_class.Erudi_Chat_OpenAI._convert_chunk_to_generation_chunk",
        "roots": {"chunk": ""},
        "escapes": {
            "super()._convert_chunk_to_generation_chunk(...)": (
                "langchain_openai, outside backend/src: the real-server suites"
            ),
        },
    },
    {
        "what": "llama-props",
        "file": "backend/src/engines/base_llama_cpp_engine.py",
        "function": "BaseLlamaCppEngine._read_props",
        "decodes": True,
        "escapes": {
            "handle['context_tokens'] =": "leaf: the allocated window",
            "handle['chat_template'] =": "leaf: the template text",
            "handle['chat_template_caps'] =": (
                "backend/src/engines/reasoning_lever.py::model_reasoning_lever "
                "(through BaseEngine.chat_template_caps)"
            ),
        },
    },
    {
        "what": "llama-props",
        "file": "backend/src/engines/reasoning_lever.py",
        "function": "model_reasoning_lever",
        "roots": {"caps": "chat_template_caps"},
    },
    {
        "what": "mlx-settings",
        "file": "backend/src/engines/mlx_engine.py",
        "function": "MLX_Engine._unconfirmed",
        "decodes": True,
    },
    {
        "what": "mlx-settings",
        "file": "backend/src/engines/mlx_engine.py",
        "function": "MLX_Engine._live_max_kv_size",
        "decodes": True,
        "escapes": {"return": "leaf: the live max_kv_size"},
    },
    {
        "what": "embeddings",
        "file": "backend/src/ingestion/embedder_child.py",
        "function": "embed_texts",
        "decodes": True,
        "escapes": {"vectors.extend(...)": "leaf: the vectors, returned to the KB"},
    },
    {
        "what": "chat-error-body",
        "file": "backend/src/agents/overflow.py",
        "function": "_parse_llama_body",
        "roots": {"body": ""},
    },
    {
        "what": "chat-error-body",
        "file": "backend/src/agents/overflow.py",
        "function": "_as_int",
    },
)
#: Functions of ``FIELD_READER_SCOPE`` that decode JSON which is not a
#: child's answer, each with what it decodes.
NOT_WIRE_DECODERS: Dict[str, str] = {
    "backend/src/agents/cloud_model.py::_openai_class.Erudi_Cloud_OpenAI"
    "._convert_chunk_to_generation_chunk": (
        "a cloud provider's stream, not a local server's: tests/test_cloud_model.py"
    ),
    "backend/src/agents/runner.py::_parse_tool_args": (
        "the arguments the model wrote for a tool call, not a server field"
    ),
    "backend/src/agents/tool_call_bound.py::_json_object": (
        "a tool call the model wrote, not a server field"
    ),
    "backend/src/agents/tool_call_bound.py::_repaired_object": (
        "a tool call the model wrote, not a server field"
    ),
    "backend/src/engines/image_tokens.py::_read_json": "a config file of the model on disk",
    "backend/src/engines/integrity.py::check_every_shard": "the index of the model's weights on disk",
    "backend/src/engines/mlx_engine.py::MLX_Engine.assert_complete_artifact": "the model's config.json on disk",
    "backend/src/engines/memory_budget.py::_static_facts": "the model's config.json on disk",
    "backend/src/engines/memory_budget.py::_digit_tokens_at": (
        "the model's tokenizer.json on disk"
    ),
    "backend/src/engines/memory_observations.py::_read": "Erudi's own observations file",
    "backend/src/engines/mlx_engine.py::MLX_Engine.model_supports_vision": (
        "the model's config.json on disk"
    ),
    "backend/src/engines/mlx_engine.py::_read_snapshot_config": ("the model's config.json on disk"),
    "backend/src/engines/mlx_engine.py::MLX_Engine._detect_apple_silicon_chip": (
        "system_profiler's output"
    ),
}
#: Where a function that decodes JSON or receives raw chunks must be
#: designated (or listed in ``NOT_WIRE_DECODERS``).
FIELD_READER_SCOPE = ("backend/src/engines", "backend/src/ingestion", "backend/src/agents")
#: Methods that receive langchain_openai's raw stream chunks.
RAW_CHUNK_METHODS = ("_convert_chunk_to_generation_chunk",)
#: Builtins that read no field of their argument.
_PURE_BUILTINS = {"isinstance", "int", "float", "str", "bool", "len", "repr", "type"}


class UnresolvedRead(Exception):
    """A use of the decoded JSON the walk cannot resolve (fails closed)."""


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


def find_function(tree: ast.AST, qualname: str) -> ast.AST:
    """The function at ``qualname`` (classes and enclosing functions dotted)."""
    node: ast.AST = tree
    for part in qualname.split("."):
        found = None
        for child in ast.walk(node):
            if (
                isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and child.name == part
                and child is not node
            ):
                found = child
                break
        if found is None:
            raise LookupError(f"{qualname}: no {part}")
        node = found
    return node


def _join(prefix: str, key: str) -> str:
    return f"{prefix}.{key}" if prefix else key


class _FieldWalk:
    """Follows the decoded JSON through one function, statement by
    statement, and records every field read on it as a dotted path
    (``choices[].delta.reasoning``). Every use it does not resolve raises
    ``UnresolvedRead`` naming the form; a value leaving the function must
    match a declared escape."""

    def __init__(
        self,
        function: ast.AST,
        roots: Dict[str, str],
        strings: Dict[str, Tuple[str, ...]],
        *,
        decodes: bool,
        escapes: Dict[str, str],
        helpers: Dict[str, Dict[str, Any]],
        tree: ast.AST,
        reads: Set[str],
        depth: int = 0,
    ) -> None:
        self.function = function
        self.roots = dict(roots)
        self.strings = strings
        self.decodes = decodes
        self.escapes = escapes
        self.helpers = helpers
        self.tree = tree
        self.reads = reads
        self.depth = depth
        self.env: Dict[str, Set[str]] = {name: {path} for name, path in roots.items()}
        self.loop_keys: Dict[str, Tuple[str, ...]] = {}
        self.used_escapes: Set[str] = set()

    # -- errors --------------------------------------------------------

    def _refuse(self, node: ast.AST, form: str) -> None:
        line = getattr(node, "lineno", "?")
        raise UnresolvedRead(f"line {line}: the decoded JSON is used in a {form}")

    def _escape(self, node: ast.AST, form: str) -> None:
        if form in self.escapes:
            self.used_escapes.add(form)
            return
        line = getattr(node, "lineno", "?")
        raise UnresolvedRead(
            f"line {line}: a value of the decoded JSON leaves the function ({form}) with no "
            f"declared escape"
        )

    # -- expressions ---------------------------------------------------

    def tracked(self, node: ast.AST) -> bool:
        return any(isinstance(n, ast.Name) and n.id in self.env for n in ast.walk(node))

    def keys(self, node: ast.AST) -> Tuple[str, ...]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return (node.value,)
        if isinstance(node, ast.Name):
            if node.id in self.loop_keys:
                return self.loop_keys[node.id]
            if node.id in self.strings and node.id not in self.env:
                return self.strings[node.id]
        self._refuse(node, f"dynamic key {ast.unparse(node)!r}")
        return ()

    def ev(self, node: Optional[ast.AST]) -> Set[str]:
        """The paths ``node`` evaluates to (empty: not the decoded JSON),
        recording the reads on the way and refusing what it cannot resolve."""
        if node is None:
            return set()
        if isinstance(node, ast.Name):
            return set(self.env.get(node.id, set()))
        if isinstance(node, ast.Constant):
            return set()
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.Subscript):
            base = self.ev(node.value)
            index = node.slice
            if not base:
                self.ev(index)
                return set()
            if isinstance(index, ast.Constant) and isinstance(index.value, int):
                return {f"{p}[]" for p in base}
            if isinstance(index, ast.Slice):
                return base
            paths = {_join(p, k) for p in base for k in self.keys(index)}
            self.reads |= paths
            return paths
        if isinstance(node, ast.Attribute):
            if self.ev(node.value):
                self._refuse(node, f"attribute access .{node.attr}")
            return set()
        if isinstance(node, ast.IfExp):
            self.ev(node.test)
            return self.ev(node.body) | self.ev(node.orelse)
        if isinstance(node, ast.BoolOp):
            return set().union(*(self.ev(v) for v in node.values))
        if isinstance(node, ast.Compare):
            for op, right in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)) and self.ev(right):
                    self._refuse(node, "'in' test")
            self.ev(node.left)
            for right in node.comparators:
                self.ev(right)
            return set()
        if isinstance(node, (ast.UnaryOp,)):
            self.ev(node.operand)
            return set()
        if isinstance(node, ast.BinOp):
            self.ev(node.left)
            self.ev(node.right)
            return set()
        if isinstance(node, ast.JoinedStr):
            for value in node.values:
                if isinstance(value, ast.FormattedValue):
                    self.ev(value.value)
            return set()
        if isinstance(node, ast.FormattedValue):
            self.ev(node.value)
            return set()
        if isinstance(node, ast.NamedExpr):
            if self.ev(node.value):
                self._refuse(node, "walrus")
            return set()
        if isinstance(node, ast.Lambda):
            if self.tracked(node):
                self._refuse(node, "lambda")
            return set()
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            for generator in node.generators:
                iterated = self.ev(generator.iter)
                if iterated:
                    if not isinstance(generator.target, ast.Name):
                        self._refuse(generator, "tuple unpacking")
                    self.env[generator.target.id] = {f"{p}[]" for p in iterated}
                for test in generator.ifs:
                    self.ev(test)
            return self.ev(node.elt)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            return set().union(*(self.ev(e) for e in node.elts)) if node.elts else set()
        if isinstance(node, ast.Dict):
            out: Set[str] = set()
            for key, value in zip(node.keys, node.values):
                if key is None and self.ev(value):
                    self._refuse(node, "dict unpacking")
                self.ev(key)
                out |= self.ev(value)
            return out
        if isinstance(node, ast.Await):
            return self.ev(node.value)
        if self.tracked(node):
            self._refuse(node, f"{type(node).__name__} expression")
        return set()

    def call(self, node: ast.Call) -> Set[str]:
        func = node.func
        if isinstance(func, ast.Attribute):
            base = self.ev(func.value)
            if base:
                if func.attr == "get" and node.args:
                    paths = {_join(p, k) for p in base for k in self.keys(node.args[0])}
                    for extra in node.args[1:]:
                        self.ev(extra)
                    self.reads |= paths
                    return paths
                self._refuse(node, f".{func.attr}() call")
            if func.attr == "json" and not node.args and self.decodes:
                return {""}
            if (
                func.attr in ("loads", "load")
                and isinstance(func.value, ast.Name)
                and func.value.id == "json"
                and self.decodes
            ):
                for arg in node.args:
                    self.ev(arg)
                return {""}
        if isinstance(func, ast.Name):
            if func.id in _PURE_BUILTINS:
                for arg in [*node.args, *(k.value for k in node.keywords)]:
                    self.ev(arg)
                return set()
            if func.id == "sorted" and node.args and self.ev(node.args[0]):
                items = {f"{p}[]" for p in self.ev(node.args[0])}
                for keyword in node.keywords:
                    if keyword.arg == "key" and isinstance(keyword.value, ast.Lambda):
                        params = [a.arg for a in keyword.value.args.args]
                        saved = {p: self.env.get(p) for p in params}
                        for param in params:
                            self.env[param] = items
                        self.ev(keyword.value.body)
                        for param, value in saved.items():
                            if value is None:
                                self.env.pop(param, None)
                            else:
                                self.env[param] = value
                    else:
                        self.ev(keyword.value)
                return self.ev(node.args[0])
            if func.id in self.helpers:
                arguments = [self.ev(arg) for arg in node.args]
                if any(arguments):
                    self.follow(func.id, arguments)
                return set()
        arguments = [*node.args, *(k.value for k in node.keywords)]
        passed = [self.ev(arg) for arg in arguments]
        if any(passed):
            self._escape(node, f"{ast.unparse(func)}(...)")
        return set()

    def follow(self, name: str, arguments: List[Set[str]]) -> None:
        """Walk a designated helper with its parameters bound to the paths
        its arguments carry."""
        if self.depth > 5:
            raise UnresolvedRead(f"{name}: helpers nested too deep")
        spec = self.helpers[name]
        function = find_function(self.tree, name)
        params = [a.arg for a in function.args.args]
        walk = _FieldWalk(
            function,
            {},
            self.strings,
            decodes=False,
            escapes=spec.get("escapes", {}),
            helpers=self.helpers,
            tree=self.tree,
            reads=self.reads,
            depth=self.depth + 1,
        )
        for param, paths in zip(params, arguments):
            if paths:
                walk.env[param] = set(paths)
        walk.run(check_escapes=False)

    # -- statements ----------------------------------------------------

    def bind(self, target: ast.AST, paths: Set[str], node: ast.AST) -> None:
        if isinstance(target, ast.Name):
            if target.id in self.roots:
                self.env[target.id] = {self.roots[target.id]}
            elif paths:
                self.env[target.id] = set(paths)
            else:
                self.env.pop(target.id, None)
        elif isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
            if paths:
                self._refuse(node, "tuple unpacking")
            for element in getattr(target, "elts", [getattr(target, "value", None)]):
                if element is not None:
                    self.bind(element, set(), node)
        elif isinstance(target, (ast.Subscript, ast.Attribute)):
            self.ev(target.value)
            if isinstance(target, ast.Subscript):
                self.ev(target.slice)
            if paths:
                self._escape(node, f"{ast.unparse(target)} =")

    def statements(self, body: List[ast.stmt]) -> None:
        for statement in body:
            self.statement(statement)

    def statement(self, statement: ast.stmt) -> None:
        if isinstance(statement, ast.Assign):
            paths = self.ev(statement.value)
            for target in statement.targets:
                self.bind(target, paths, statement)
        elif isinstance(statement, ast.AnnAssign):
            paths = self.ev(statement.value) if statement.value is not None else set()
            self.bind(statement.target, paths, statement)
        elif isinstance(statement, ast.AugAssign):
            if self.ev(statement.value):
                self._escape(statement, f"{ast.unparse(statement.target)} +=")
        elif isinstance(statement, ast.Return):
            if self.ev(statement.value):
                self._escape(statement, "return")
        elif isinstance(statement, (ast.For, ast.AsyncFor)):
            iterated = self.ev(statement.iter)
            if iterated:
                if not isinstance(statement.target, ast.Name):
                    self._refuse(statement, "tuple unpacking")
                self.env[statement.target.id] = {f"{p}[]" for p in iterated}
            elif (
                isinstance(statement.target, ast.Name)
                and isinstance(statement.iter, ast.Name)
                and statement.iter.id in self.strings
            ):
                self.loop_keys[statement.target.id] = self.strings[statement.iter.id]
            self.statements(statement.body)
            self.statements(statement.orelse)
        elif isinstance(statement, (ast.If, ast.While)):
            self.ev(statement.test)
            self.statements(statement.body)
            self.statements(statement.orelse)
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            for item in statement.items:
                paths = self.ev(item.context_expr)
                if item.optional_vars is not None:
                    self.bind(item.optional_vars, paths, statement)
            self.statements(statement.body)
        elif isinstance(statement, ast.Try):
            self.statements(statement.body)
            for handler in statement.handlers:
                self.statements(handler.body)
            self.statements(statement.orelse)
            self.statements(statement.finalbody)
        elif isinstance(statement, ast.Match):
            if self.ev(statement.subject):
                self._refuse(statement, "match")
            for case in statement.cases:
                self.statements(case.body)
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if self.tracked(statement):
                self._refuse(statement, "nested function")
        elif isinstance(statement, ast.Expr):
            self.ev(statement.value)
        elif isinstance(statement, ast.Raise):
            self.ev(statement.exc)
        elif isinstance(statement, ast.Assert):
            self.ev(statement.test)
            self.ev(statement.msg)
        elif isinstance(statement, (ast.Pass, ast.Break, ast.Continue, ast.Global, ast.Nonlocal)):
            pass
        elif isinstance(statement, (ast.Import, ast.ImportFrom)):
            pass
        elif self.tracked(statement):
            self._refuse(statement, f"{type(statement).__name__} statement")

    def run(self, check_escapes: bool = True) -> Set[str]:
        # Twice: a name bound late in a loop body reaches the reads before it.
        self.statements(self.function.body)
        self.statements(self.function.body)
        stale = sorted(set(self.escapes) - self.used_escapes)
        if check_escapes and stale:
            raise UnresolvedRead(f"stale escape(s) {stale}: the function no longer does this")
        return self.reads


def field_reads(
    source: str,
    qualname: str,
    roots: Optional[Dict[str, str]] = None,
    *,
    decodes: bool = False,
    escapes: Optional[Dict[str, str]] = None,
    helpers: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Set[str]:
    """The fields ``qualname`` in ``source`` reads on its decoded JSON."""
    tree = ast.parse(source)
    reads: Set[str] = set()
    _FieldWalk(
        find_function(tree, qualname),
        roots or {},
        _module_strings(tree),
        decodes=decodes,
        escapes=escapes or {},
        helpers=helpers or {},
        tree=tree,
        reads=reads,
    ).run()
    return reads


def _helpers_of(relative: str) -> Dict[str, Dict[str, Any]]:
    """The designated functions of ``relative`` a reader may hand values to."""
    return {
        reader["function"].split(".")[-1]: reader
        for reader in FIELD_READERS
        if reader["file"] == relative and "." not in reader["function"]
    }


def _reader_helpers(reader: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    helpers = _helpers_of(reader["file"])
    # A designated function of another module, imported by name.
    for other in FIELD_READERS:
        if other["file"] != reader["file"] and "." not in other["function"]:
            helpers.setdefault(other["function"], {**other, "_file": other["file"]})
    helpers.pop(reader["function"].split(".")[-1], None)
    return helpers


def _reads_of(reader: Dict[str, Any]) -> Set[str]:
    source = (REPO_ROOT / reader["file"]).read_text(encoding="utf-8")
    tree = ast.parse(source)
    helpers = _reader_helpers(reader)
    # A helper of another module is walked in its own module's tree.
    local = {name: spec for name, spec in helpers.items() if "_file" not in spec}
    reads: Set[str] = set()
    walk = _FieldWalk(
        find_function(tree, reader["function"]),
        reader.get("roots", {}),
        _module_strings(tree),
        decodes=reader.get("decodes", False),
        escapes=reader.get("escapes", {}),
        helpers={**local, **{n: s for n, s in helpers.items() if "_file" in s}},
        tree=tree,
        reads=reads,
    )
    walk.follow = _cross_module_follow(walk, helpers)  # type: ignore[method-assign]
    walk.run()
    return reads


def _cross_module_follow(walk: _FieldWalk, helpers: Dict[str, Dict[str, Any]]):
    original = walk.follow

    def follow(name: str, arguments: List[Set[str]]) -> None:
        spec = helpers[name]
        if "_file" not in spec:
            original(name, arguments)
            return
        other_source = (REPO_ROOT / spec["_file"]).read_text(encoding="utf-8")
        other_tree = ast.parse(other_source)
        function = find_function(other_tree, name)
        params = [a.arg for a in function.args.args]
        other = _FieldWalk(
            function,
            {},
            _module_strings(other_tree),
            decodes=False,
            escapes=spec.get("escapes", {}),
            helpers=_helpers_of(spec["_file"]),
            tree=other_tree,
            reads=walk.reads,
            depth=walk.depth + 1,
        )
        for param, paths in zip(params, arguments):
            if paths:
                other.env[param] = set(paths)
        other.run(check_escapes=False)

    return follow


def reads_section() -> Dict[str, List[str]]:
    out: Dict[str, Set[str]] = {}
    for reader in FIELD_READERS:
        if not reader.get("roots") and not reader.get("decodes"):
            continue  # followed only, from a designated caller
        found = _reads_of(reader)
        if not found:
            raise ValueError(f"{reader['file']}::{reader['function']} reads no field")
        out.setdefault(reader["what"], set()).update(found)
    return {what: sorted(paths) for what, paths in sorted(out.items())}


def _own_nodes(function: ast.AST) -> Iterator[ast.AST]:
    """The nodes of ``function``'s body, its nested functions and classes left out."""
    stack = list(ast.iter_child_nodes(function))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))


def _decodes(function: ast.AST) -> bool:
    """Whether ``function`` itself decodes JSON: ``<x>.json()``,
    ``json.loads``, ``json.load``."""
    for node in _own_nodes(function):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr == "json" and not node.args:
            return True
        if (
            node.func.attr in ("loads", "load")
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "json"
        ):
            return True
    return False


def _decoders() -> List[str]:
    """``file::qualname`` of every function of the scope that decodes JSON
    or receives langchain_openai's raw chunks."""
    found: List[str] = []
    for path in _scope_files(FIELD_READER_SCOPE):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for qualname, function in _functions(tree):
            if _decodes(function) or function.name in RAW_CHUNK_METHODS:
                found.append(f"{_rel(path)}::{qualname}")
    return found


def undesignated_json_decoders() -> List[str]:
    designated = {f"{r['file']}::{r['function']}" for r in FIELD_READERS}
    return [
        name for name in _decoders() if name not in designated and name not in NOT_WIRE_DECODERS
    ]


def stale_non_wire_decoders() -> List[str]:
    """Entries of ``NOT_WIRE_DECODERS`` that no longer decode anything."""
    found = set(_decoders())
    return sorted(name for name in NOT_WIRE_DECODERS if name not in found)


def _functions(node: ast.AST, prefix: str = "") -> Iterator[Tuple[str, ast.AST]]:
    """Every function under ``node``, nested ones included, by dotted
    qualname (``outer.Class.method``)."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield f"{prefix}{child.name}", child
            yield from _functions(child, f"{prefix}{child.name}.")
        elif isinstance(child, ast.ClassDef):
            yield from _functions(child, f"{prefix}{child.name}.")
        else:
            yield from _functions(child, prefix)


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
