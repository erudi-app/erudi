"""The engine imports nothing outside the standard library.

It runs beside a backend it must not share code with (a frozen build has no
`src` to import) and in the session job before any test dependency is
installed, so every import of every module under engine/ is inspected: a
standard-library module, or a relative import of a sibling module.
"""

import ast
import sys
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parent / "engine"


def _modules():
    files = sorted(ENGINE.glob("*.py"))
    assert files, f"no engine module under {ENGINE}"
    return files


def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, 0, alias.name
        elif isinstance(node, ast.ImportFrom):
            yield node.lineno, node.level, node.module or ""
        elif isinstance(node, ast.Call) and getattr(node.func, "id", None) == "__import__":
            yield node.lineno, -1, "__import__"
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "import_module":
            yield node.lineno, -1, "importlib.import_module"


@pytest.mark.unit
def test_engine_imports_only_the_standard_library():
    siblings = {path.stem for path in _modules()}
    offenders = []
    for path in _modules():
        for lineno, level, name in _imports(path):
            where = f"{path.name}:{lineno} {name or '.'}"
            if level < 0:
                offenders.append(f"{where} (dynamic import)")
            elif level == 1:
                if name and name.split(".")[0] not in siblings:
                    offenders.append(f"{where} (not a sibling module)")
            elif level > 1:
                offenders.append(f"{where} (reaches outside engine/)")
            elif name.split(".")[0] not in sys.stdlib_module_names:
                offenders.append(f"{where} (not standard library)")
    assert offenders == []


@pytest.mark.unit
def test_the_guard_sees_a_third_party_import(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import yaml\nfrom src.core import config\nfrom .. import x\n", encoding="utf-8")
    found = [(level, name) for _, level, name in _imports(bad)]
    assert found == [(0, "yaml"), (0, "src.core"), (2, "")]
    assert "yaml" not in sys.stdlib_module_names
    assert "src" not in sys.stdlib_module_names
