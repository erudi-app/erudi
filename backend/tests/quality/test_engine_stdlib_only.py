"""The engine and the session import nothing outside the standard library.

They run beside a backend they must not share code with (a frozen build has
no `src` to import) and in the session job before any test dependency is
installed. Two guards:
- every import of every module under engine/ and session/ is inspected: a
  standard-library module, or a relative import of a sibling module (and, for
  session/, of the engine); the ways around an import statement
  (`__import__`, `importlib.import_module`, `builtins`, `runpy`, `exec`,
  `eval`) are refused outright;
- both packages are imported in a fresh interpreter without site-packages.
"""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[2]
ENGINE = Path(__file__).resolve().parent / "engine"
SESSION = Path(__file__).resolve().parent / "session"
FORBIDDEN_MODULES = {"builtins", "runpy", "importlib"}
FORBIDDEN_CALLS = {"__import__", "exec", "eval", "import_module"}


def _modules(package=ENGINE):
    files = sorted(package.glob("*.py"))
    assert files, f"no module under {package}"
    return files


def _offenders(path, siblings, parent=None):
    """`parent`: the one package a module may reach with `from ..<parent>`."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []
    for node in ast.walk(tree):
        where = f"{path.name}:{getattr(node, 'lineno', 0)}"
        if isinstance(node, ast.Import):
            names = [(0, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [(node.level, node.module or "")]
        elif isinstance(node, ast.Call):
            func = node.func
            called = getattr(func, "id", None) or getattr(func, "attr", None)
            if called in FORBIDDEN_CALLS:
                found.append(f"{where} {called}() (dynamic code or import)")
            continue
        else:
            continue
        for level, name in names:
            top = name.split(".")[0]
            if level == 1:
                if name and top not in siblings:
                    found.append(f"{where} .{name} (not a sibling module)")
            elif level == 2 and parent and top == parent:
                continue
            elif level > 1:
                found.append(f"{where} {name or '.'} (reaches outside engine/)")
            elif top in FORBIDDEN_MODULES:
                found.append(f"{where} {name} (dynamic code or import)")
            elif top not in sys.stdlib_module_names:
                found.append(f"{where} {name} (not standard library)")
    return found


@pytest.mark.unit
def test_engine_imports_only_the_standard_library():
    siblings = {path.stem for path in _modules()}
    offenders = [o for path in _modules() for o in _offenders(path, siblings)]
    assert offenders == []


@pytest.mark.unit
def test_the_session_imports_only_the_standard_library_and_the_engine():
    siblings = {path.stem for path in _modules(SESSION)}
    offenders = [o for path in _modules(SESSION) for o in _offenders(path, siblings, "engine")]
    assert offenders == []


@pytest.mark.unit
def test_the_guard_lets_the_session_reach_the_engine_only(tmp_path):
    module = tmp_path / "mod.py"
    module.write_text("from ..engine import Turn\nfrom ..elsewhere import x\n", encoding="utf-8")
    found = _offenders(module, {"mod"}, "engine")
    assert len(found) == 1 and "elsewhere" in found[0], found


@pytest.mark.unit
def test_the_guard_sees_every_way_around_it(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text(
        "import yaml\n"
        "from src.core import config\n"
        "from .. import x\n"
        "from .elsewhere import y\n"
        "import builtins\n"
        "import runpy\n"
        "from importlib import import_module\n"
        "__import__('yaml')\n"
        "exec('import yaml')\n"
        "eval('1')\n",
        encoding="utf-8",
    )
    found = _offenders(bad, {"bad"})
    for needle in (
        "yaml (not standard library)",
        "src.core (not standard library)",
        "(reaches outside engine/)",
        ".elsewhere (not a sibling module)",
        "builtins (dynamic",
        "runpy (dynamic",
        "importlib (dynamic",
        "__import__()",
        "exec()",
        "eval()",
    ):
        assert any(needle in line for line in found), (needle, found)


@pytest.mark.unit
def test_the_engine_imports_without_site_packages():
    """A fresh interpreter, isolated (-I) and without site-packages (-S): the
    engine and the session import, and nothing outside the standard library
    is loaded."""
    code = (
        "import sys; sys.path.insert(0, '.'); import tests.quality.engine; "
        "import tests.quality.session.cli; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] not in sys.stdlib_module_names "
        "and m != '__main__' and not m.startswith('tests')))"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"
