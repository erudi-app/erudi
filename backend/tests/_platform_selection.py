"""The test modules whose behaviour depends on the platform.

backend-ci's macos-15 leg runs only these modules on a pull request and in
the merge queue (``pytest --platform-dependent-only``, registered in
``tests/conftest.py``); the full suite runs there on a push to main (after
every merge), on a ``v*`` tag and on ``workflow_dispatch``, and on every run
of the Linux and Windows legs. The list lives in ``platform_dependent.txt`` beside this file, one path
relative to ``backend/tests`` per line.

``platform_signals`` is the scan ``test_platform_selection.py`` holds the list
to: a module that shows one of the signals below and is not listed fails it.
The scan reads code only (an AST walk: comments and docstrings never count)
and is deliberately broad, since a module listed for nothing costs a few
seconds of a macOS runner while a module missed hides a Mac-only defect until
the merge. A module the scan does not flag can still be listed by hand;
its line then says why after a ``#``.
"""

from __future__ import annotations

import ast
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_DIR = TESTS_DIR.parents[1]
LIST_FILE = TESTS_DIR / "platform_dependent.txt"

# Reading or forcing the platform: `sys.platform`, `os.name`, the `platform`
# module, and the helpers that mirror the engine choice.
_PLATFORM_ATTRIBUTES = {("sys", "platform"), ("os", "name"), ("os", "uname")}
_PLATFORM_PATCHED = {"platform", "name", "system", "machine", "mac_ver", "release", "uname"}
_PLATFORM_HELPERS = {"is_mlx_platform", "is_cuda_platform", "is_cpu_platform", "MLX_Engine"}
# The engine this machine runs (`MLX_Engine` on a Mac): reading
# `config.LLM_Engine` (patching it by name is no read) or asking
# `BaseEngine.get_engine()`.
_ENGINE_CHOICE = {"LLM_Engine", "get_engine"}
# Loading a script by path (scripts/, tools/): the script is scanned in turn.
_PATH_LOADERS = {"spec_from_file_location", "run_path", "run_module"}
_SCRIPT_DIRS = ("scripts", "tools")
# A fresh interpreter, an in-process MLX child (tests/_helpers.py).
_PLATFORM_HELPERS |= {"run_without_transformers", "isolate_mlx_runner"}
_PLATFORM_NAMES = {"darwin", "win32", "linux", "cygwin", "nt", "posix"}
_PLATFORM_NAMES |= {"Darwin", "Windows", "Linux", "arm64", "x86_64", "AMD64"}
_PLATFORM_TEXT = (
    "sys.platform",
    "os.name",
    "platform.system",
    "platform.machine",
    "Library/Application Support",
    "/var/folders",
    "mac-silicon",
    ".app/Contents",
)

# Modules that exist on one platform only, or that behave differently per
# platform: the MLX stack, file locks, Windows APIs, the C runtime, the
# multiprocessing start method, signals, real child processes.
_PLATFORM_MODULES = {
    "mlx",
    "mlx_vlm",
    "mlx_lm",
    "fcntl",
    "msvcrt",
    "winreg",
    "_winapi",
    "resource",
    "termios",
    "pwd",
    "grp",
    "ctypes",
    "platform",
    "multiprocessing",
    "signal",
    "subprocess",
}
_PROCESS_NAMES = {
    "creationflags",
    "start_new_session",
    "preexec_fn",
    "CREATE_NEW_PROCESS_GROUP",
    "CREATE_NO_WINDOW",
    "DETACHED_PROCESS",
    "CTRL_BREAK_EVENT",
    "killpg",
    "setsid",
    "getpgid",
    "create_subprocess_exec",
    "create_subprocess_shell",
    "symlink_to",
    "realpath",
}

# Product code that branches on the platform or whose job is platform-specific:
# the launcher (the embedded Postgres, the data folder lock, the runtime paths,
# the Windows job object), the console flags of child processes, pg_dump, the
# engine choice and the three engines (`BaseEngine.get_engine`, the llama.cpp
# engines' `os.name` and `platform` reads, the MLX engine and its child), the
# chunker's C runtime calls, the embedding child, the memory and hardware
# sensors, the diagnostics environment summary. A test that imports one (or
# patches it by name) exercises a platform branch. `src/__init__.py` (the BLAS
# thread variables it sets on macOS) is not one: every test process imports
# it, so whatever runs on the macOS leg runs with it.
_PLATFORM_SOURCES = (
    "run",
    "src.launcher",
    "src.core.subprocess_flags",
    "src.database.backup",
    "src.engines.base_engine",
    "src.engines.base_llama_cpp_engine",
    "src.engines.cpu_engine",
    "src.engines.cuda_engine",
    "src.engines.mlx_engine",
    "src.engines._mlx_vlm_server_runner",
    "src.engines.mlx_child_log",
    "src.engines.memory_pressure",
    "src.engines.memory_observations",
    "src.engines.process_footprint",
    "src.engines.cpu_brand",
    "src.ingestion.chunking",
    "src.ingestion.mlx_embedder",
    "src.ingestion.llama_embedder",
    "src.ingestion.embedder_child",
    "src.domains.diagnostics.services",
)


# Test-side helper modules imported for what they do in general (a fake chat
# model, the reference embeddings, this scan): importing one is no signal. Any
# other helper under tests/ that shows a signal passes it on to the test modules
# importing it (the quality session's process launcher, the real llama-server's
# driver).
_NEUTRAL_HELPERS = {"tests._helpers", "tests._e5_reference", "tests._platform_selection"}


def _helper_paths(module: str, names: list[str]) -> list[Path]:
    """The files under tests/ an ``import``/``from ... import`` of ``module`` may load."""
    if module in _NEUTRAL_HELPERS or not module.startswith("tests."):
        return []
    base = TESTS_DIR.joinpath(*module.split(".")[1:])
    candidates = [base.with_suffix(".py"), base / "__init__.py"]
    candidates += [base / f"{name}.py" for name in names]
    # Test modules importing each other's fixtures pass nothing on: each is
    # scanned, and listed, on its own.
    return [path for path in candidates if path.is_file() and not path.name.startswith("test_")]


def _is_platform_source(name: str) -> bool:
    return any(name == src or name.startswith(src + ".") for src in _PLATFORM_SOURCES)


def _is_sys_executable(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "executable"
        and isinstance(node.value, ast.Name)
        and node.value.id == "sys"
    )


def _scripts_loaded(tree: ast.AST, seen: frozenset) -> set[str]:
    """The scripts under scripts/ or tools/ a module loads by path, when they
    show a signal: ``check_build_flags.py`` loaded with
    ``spec_from_file_location`` runs ``run.py`` in a child process."""
    names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    if not names & _PATH_LOADERS:
        return set()
    files = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.endswith(".py")
        and "/" not in node.value
    }
    found = set()
    for folder in _SCRIPT_DIRS:
        for script in sorted((REPO_DIR / folder).rglob("*.py")):
            if script.name in files and script not in seen and platform_signals(script, seen):
                found.add(f"loads {script.relative_to(REPO_DIR).as_posix()}")
    return found


def _docstring_ids(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                ids.add(id(first.value))
    return ids


def platform_signals(path: Path, _seen: frozenset = frozenset()) -> set[str]:
    """What in ``path``'s code ties its behaviour to the platform (empty: nothing)."""
    seen = _seen | {path}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    docstrings = _docstring_ids(tree)
    found: set[str] = set()
    found |= _scripts_loaded(tree, seen)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _PLATFORM_MODULES:
                    found.add(f"imports {alias.name}")
                if _is_platform_source(alias.name):
                    found.add(f"imports {alias.name}")
                helpers = _helper_paths(alias.name, [])
                if any(platform_signals(h, seen) for h in helpers if h not in seen):
                    found.add(f"imports {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.split(".")[0] in _PLATFORM_MODULES:
                found.add(f"imports {node.module}")
            for alias in node.names:
                full = f"{node.module}.{alias.name}"
                if _is_platform_source(node.module) or _is_platform_source(full):
                    found.add(f"imports {full}")
                if alias.name in _PLATFORM_HELPERS | _PROCESS_NAMES:
                    found.add(f"imports {alias.name}")
            helpers = _helper_paths(node.module, [alias.name for alias in node.names])
            if any(platform_signals(h, seen) for h in helpers if h not in seen):
                found.add(f"imports {node.module}")
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and (node.value.id, node.attr) in (
                _PLATFORM_ATTRIBUTES
            ):
                found.add(f"{node.value.id}.{node.attr}")
            if node.attr in _PLATFORM_HELPERS | _PROCESS_NAMES:
                found.add(node.attr)
            if node.attr in _ENGINE_CHOICE and isinstance(node.ctx, ast.Load):
                found.add(f"reads {node.attr}")
        elif isinstance(node, ast.Name) and node.id in _PLATFORM_HELPERS | _PROCESS_NAMES:
            found.add(node.id)
        elif isinstance(node, (ast.List, ast.Tuple)) and any(
            _is_sys_executable(element) for element in node.elts
        ):
            found.add("runs sys.executable")
        elif isinstance(node, ast.keyword) and node.arg in _PROCESS_NAMES:
            found.add(f"{node.arg}=")
        elif isinstance(node, ast.Call):
            # monkeypatch.setattr(sys, "platform", ...), patch.object(os, "name", ...)
            modules = {a.id for a in node.args if isinstance(a, ast.Name)}
            names = {a.value for a in node.args if isinstance(a, ast.Constant)}
            if modules & {"sys", "os", "platform"} and names & _PLATFORM_PATCHED:
                found.add("patches the platform")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
        ):
            if node.value in _PLATFORM_NAMES:
                found.add(repr(node.value))
            for text in _PLATFORM_TEXT:
                if text in node.value:
                    found.add(f"mentions {text!r}")
            # A patch target or an import by name: "src.launcher.runtime_paths.X"
            dotted = "." in node.value and not node.value.endswith(".py")
            if dotted and _is_platform_source(node.value):
                found.add(f"names {node.value}")
    return found


def listed_modules() -> dict[str, str]:
    """``platform_dependent.txt``: path (relative to ``backend/tests``) -> reason ('' if none)."""
    modules: dict[str, str] = {}
    for line in LIST_FILE.read_text(encoding="utf-8").splitlines():
        entry, _, reason = line.partition("#")
        entry = entry.strip()
        if entry:
            modules[entry] = reason.strip()
    return modules
