"""Every event type the backend emits is registered in ``EVENT_CAPABILITIES``.

The conversation and Arena streams (NDJSON) and the trace stored with each
answer are lists of events keyed by ``"t"``. This test reads ``backend/src``
with ``ast`` and collects every place an event type is written: a dict literal
with a ``"t"`` key, ``dict(t=...)`` and ``event["t"] = ...``. The value is
resolved when it is a string literal or a module-level string constant (of the
same module, or imported from another ``src`` module); anything else is a
dynamic site, accepted only when ``DYNAMIC_EVENT_SITES`` below names it with
the types it can produce.

Red when an emitted type is missing from ``EVENT_CAPABILITIES``, when a
registered type is no longer emitted, when a dynamic site is not in the list
(or a listed one is gone), and when an event names a capability that
``coverage.json`` does not plan. How to register an event:
``docs/dev/contracts.md``.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from src.core.capabilities import BASE, EVENT_CAPABILITIES

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent

pytestmark = pytest.mark.unit

# The sites whose event type is computed, keyed
# "<path from backend/>:<enclosing function>:<expression>", with every type the
# expression can produce. A new one is a deliberate choice: prefer a literal or
# a module constant, which this test resolves by itself.
DYNAMIC_EVENT_SITES: dict[str, frozenset[str]] = {
    "src/agents/think_splitter.py:ThinkSplitter.feed:self._label()": frozenset(
        {"answer", "thinking"}
    ),
    "src/agents/think_splitter.py:ThinkSplitter.flush:self._label()": frozenset(
        {"answer", "thinking"}
    ),
}


def _load(relative: str):
    path = REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


snapshots = _load("scripts/dev/contract_snapshots.py")


@dataclass(frozen=True)
class Site:
    path: str  # relative to the scanned root, POSIX separators
    line: int
    function: str
    expression: str

    @property
    def key(self) -> str:
        return f"{self.path}:{self.function}:{self.expression}"


@dataclass
class Scan:
    literal: dict[str, list[Site]]  # event type -> where it is written
    dynamic: list[Site]


def _module_name(root: Path, path: Path) -> str:
    return ".".join(path.relative_to(root).with_suffix("").parts)


def _string_constants(tree: ast.Module) -> dict[str, str]:
    constants: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        if (
            isinstance(target, ast.Name)
            and isinstance(value, ast.Constant)
            and isinstance(value.value, str)
        ):
            constants[target.id] = value.value
    return constants


def _src_imports(tree: ast.Module) -> dict[str, tuple[str, str]]:
    """Local name -> (module, name) for every ``from src... import name``."""
    imports: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module == "src" or node.module.startswith("src."):
                for alias in node.names:
                    imports[alias.asname or alias.name] = (node.module, alias.name)
    return imports


class _SiteCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.stack: list[str] = []
        self.values: list[tuple[ast.expr, int, str]] = []

    def _scoped(self, node) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_ClassDef = visit_FunctionDef = visit_AsyncFunctionDef = _scoped

    def _add(self, value: ast.expr, line: int) -> None:
        self.values.append((value, line, ".".join(self.stack) or "<module>"))

    def visit_Dict(self, node: ast.Dict) -> None:
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and key.value == "t":
                self._add(value, node.lineno)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id == "dict":
            for keyword in node.keywords:
                if keyword.arg == "t":
                    self._add(keyword.value, node.lineno)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.slice, ast.Constant)
                and target.slice.value == "t"
            ):
                self._add(node.value, node.lineno)
        self.generic_visit(node)


def scan_event_sites(root: Path) -> Scan:
    """Every place an event type is written under ``root/src``."""
    trees = {
        _module_name(root, path): (path, ast.parse(path.read_text(encoding="utf-8")))
        for path in sorted((root / "src").rglob("*.py"))
    }
    constants = {name: _string_constants(tree) for name, (_, tree) in trees.items()}
    imports = {name: _src_imports(tree) for name, (_, tree) in trees.items()}

    def resolve(module: str, name: str, seen: frozenset = frozenset()) -> str | None:
        if (module, name) in seen:
            return None
        if name in constants.get(module, {}):
            return constants[module][name]
        if name in imports.get(module, {}):
            origin, original = imports[module][name]
            return resolve(origin, original, seen | {(module, name)})
        return None

    scan = Scan(literal={}, dynamic=[])
    for module, (path, tree) in trees.items():
        collector = _SiteCollector()
        collector.visit(tree)
        relative = path.relative_to(root).as_posix()
        for value, line, function in collector.values:
            site = Site(relative, line, function, ast.unparse(value))
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                event = value.value
            elif isinstance(value, ast.Name):
                event = resolve(module, value.id)
            else:
                event = None
            if event is None:
                scan.dynamic.append(site)
            else:
                scan.literal.setdefault(event, []).append(site)
    return scan


def registry_problems(
    scan: Scan,
    registry: dict[str, str],
    allowlist: dict[str, frozenset[str]],
    planned: set[str],
) -> list[str]:
    problems: list[str] = []
    emitted: dict[str, list[str]] = {
        event: [f"{s.path}:{s.line}" for s in sites] for event, sites in scan.literal.items()
    }
    dynamic_keys = {site.key for site in scan.dynamic}
    for site in scan.dynamic:
        if site.key not in allowlist:
            problems.append(
                f"dynamic event site {site.path}:{site.line} ({site.key}): emit a string "
                f"literal or a module constant, or list the site in DYNAMIC_EVENT_SITES "
                f"(tests/test_event_registry.py) with the types it produces"
            )
            continue
        for event in allowlist[site.key]:
            emitted.setdefault(event, []).append(f"{site.path}:{site.line}")
    for key in sorted(set(allowlist) - dynamic_keys):
        problems.append(f"DYNAMIC_EVENT_SITES lists {key}, which no longer exists")
    for event in sorted(set(emitted) - set(registry)):
        problems.append(
            f"event type {event!r} is emitted ({', '.join(emitted[event])}) but not "
            f"registered: add it to EVENT_CAPABILITIES (src/core/capabilities.py)"
        )
    for event in sorted(set(registry) - set(emitted)):
        problems.append(
            f"event type {event!r} is registered in EVENT_CAPABILITIES but emitted nowhere"
        )
    for event, capability in sorted(registry.items()):
        if capability != BASE and capability not in planned:
            problems.append(
                f"event type {event!r} names capability {capability!r}, which "
                f"coverage.json does not list"
            )
    return problems


def _planned_capabilities() -> set[str]:
    coverage = json.loads(snapshots.COVERAGE_FILE.read_text(encoding="utf-8"))
    return set(coverage["capabilities"])


# ------------------------------------------------------------- the real code


def test_every_event_type_is_registered():
    problems = registry_problems(
        scan_event_sites(BACKEND_DIR),
        EVENT_CAPABILITIES,
        DYNAMIC_EVENT_SITES,
        _planned_capabilities(),
    )
    assert problems == [], "\n".join(problems)


def test_module_constants_are_resolved_in_the_real_code():
    scan = scan_event_sites(BACKEND_DIR)
    # runner.COMPACTION_EVENT, used in runner.py and imported by services.py.
    sites = {site.path for site in scan.literal["compaction"]}
    assert "src/agents/runner.py" in sites
    assert "src/domains/conversations/services.py" not in {s.path for s in scan.dynamic}


# ------------------------------------------------- the guard on synthetic code


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    for relative, body in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    return tmp_path


def test_new_event_type_is_reported(tmp_path):
    root = _tree(tmp_path, {"src/stream.py": 'def go():\n    return {"t": "brand_new"}\n'})
    problems = registry_problems(scan_event_sites(root), {}, {}, set())
    assert any("'brand_new'" in p and "not registered" in p for p in problems), problems


def test_registered_event_emitted_nowhere_is_reported(tmp_path):
    root = _tree(tmp_path, {"src/stream.py": "X = 1\n"})
    problems = registry_problems(scan_event_sites(root), {"gone": BASE}, {}, set())
    assert any("'gone'" in p and "emitted nowhere" in p for p in problems), problems


def test_imported_constant_is_resolved(tmp_path):
    root = _tree(
        tmp_path,
        {
            "src/a.py": 'KIND = "answer"\n',
            "src/b.py": "from src.a import KIND as K\n\ndef go():\n    return dict(t=K)\n",
            "src/c.py": 'def go(e):\n    e["t"] = "thinking"\n',
        },
    )
    scan = scan_event_sites(root)
    assert scan.dynamic == []
    assert set(scan.literal) == {"answer", "thinking"}
    assert registry_problems(scan, {"answer": BASE, "thinking": BASE}, {}, set()) == []


def test_dynamic_site_outside_the_allowlist_is_reported(tmp_path):
    root = _tree(tmp_path, {"src/stream.py": 'def go(kind):\n    return {"t": kind()}\n'})
    problems = registry_problems(scan_event_sites(root), {}, {}, set())
    assert any("dynamic event site src/stream.py:2" in p for p in problems), problems


def test_allowlisted_dynamic_site_contributes_its_types(tmp_path):
    root = _tree(tmp_path, {"src/stream.py": 'def go(kind):\n    return {"t": kind()}\n'})
    allowlist = {"src/stream.py:go:kind()": frozenset({"answer"})}
    assert registry_problems(scan_event_sites(root), {"answer": BASE}, allowlist, set()) == []
    problems = registry_problems(scan_event_sites(root), {}, allowlist, set())
    assert any("'answer'" in p and "not registered" in p for p in problems), problems


def test_stale_allowlist_entry_is_reported(tmp_path):
    root = _tree(tmp_path, {"src/stream.py": "X = 1\n"})
    allowlist = {"src/stream.py:go:kind()": frozenset({"answer"})}
    problems = registry_problems(scan_event_sites(root), {"answer": BASE}, allowlist, set())
    assert any("no longer exists" in p for p in problems), problems


def test_event_naming_an_unplanned_capability_is_reported(tmp_path):
    root = _tree(tmp_path, {"src/stream.py": 'def go():\n    return {"t": "slipped"}\n'})
    problems = registry_problems(scan_event_sites(root), {"slipped": "mystery"}, {}, set())
    assert any("'mystery'" in p for p in problems), problems
    assert (
        registry_problems(
            scan_event_sites(root), {"slipped": "mid_turn_insert"}, {}, {"mid_turn_insert"}
        )
        == []
    )
