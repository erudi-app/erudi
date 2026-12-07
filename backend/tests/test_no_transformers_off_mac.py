"""The backend imports without ``transformers``, as the Windows and Linux apps run.

Those builds ship no ``transformers`` (#820): only the MLX engine and mlx_vlm
use it, on macOS. The dev venvs carry it for the tests (meta/dev.txt), so an
unconditional import of it in production code would pass every other test and
break the Windows and Linux apps at start. This guard imports ``src.main`` and
every module of ``src`` except the MLX ones in a fresh interpreter that refuses
``transformers``, and fails on any import error.
"""

import pytest

from tests._helpers import run_without_transformers

pytestmark = pytest.mark.unit

_IMPORT_ALL = """
import importlib, json, pkgutil, traceback

import src
import src.main  # what uvicorn imports before serving

failed = {}

def _record(name):
    failed[name] = traceback.format_exc(limit=3)

modules = []
for info in pkgutil.walk_packages(src.__path__, "src.", onerror=_record):
    if "mlx" in info.name:
        continue  # macOS-only: the MLX engine, its child and its embedder
    modules.append(info.name)
    try:
        importlib.import_module(info.name)
    except Exception:
        _record(info.name)

print(json.dumps({"modules": modules, "failed": failed}))
"""


def test_every_backend_module_imports_without_transformers():
    result = run_without_transformers(_IMPORT_ALL)
    assert "src.main" in result["modules"]
    assert "src.ingestion.chunking" in result["modules"]
    assert len(result["modules"]) > 100
    assert result["failed"] == {}, "\n".join(
        f"{name}:\n{error}" for name, error in result["failed"].items()
    )
