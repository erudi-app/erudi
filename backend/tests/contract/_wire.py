"""Shared helpers for the wire-contract suites (``tests/contract``).

The contract's generator lives in ``scripts/dev/wire_contract.py`` (outside
the backend package); the suites load it by path, once per run, so a
contract is always compared with what the generator would write.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[3]
GENERATOR = REPO_ROOT / "scripts" / "dev" / "wire_contract.py"
REGENERATE = "python scripts/dev/contract_snapshots.py wire-contract"


def generator() -> ModuleType:
    name = "erudi_wire_contract"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, GENERATOR)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def stored() -> Dict[str, Any]:
    """``backend/tests/fixtures/wire_contract.json`` as committed."""
    return json.loads(generator().WIRE_CONTRACT_FILE.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def _generated() -> str:
    return json.dumps(generator().generate())


def generated() -> Dict[str, Any]:
    """A fresh generation from the backend's code (once per run)."""
    return json.loads(_generated())
