"""Every event type the backend emits is registered in ``EVENT_CAPABILITIES``.

The conversation and Arena streams (NDJSON) and the trace stored with each
answer are lists of events keyed by ``"t"``. This test reads ``backend/src``
with ``ast`` and collects every place an event type is written: a dict literal
with a ``"t"`` key, ``dict(t=...)``, ``.update(t=...)``, ``.setdefault("t", ...)``
and ``event["t"] = ...``. The value is resolved when it is a string literal, a
module-level string constant (of the same module, or imported from another
``src`` module) or a conditional expression whose branches both resolve. A name
the enclosing function binds (a parameter, an assignment) is never resolved,
even when it shadows a module constant. Anything else is a dynamic site,
accepted only when ``DYNAMIC_EVENT_SITES`` below names it with the types it can
produce. Not seen: ``dict([("t", ...)])`` and event JSON written as raw text.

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
# expression can produce. Empty: every type the backend emits is a literal, a
# module constant or a conditional of those, which this test resolves itself.
# A site that cannot be written so is listed here only together with a test
# that runs it and checks the types it emits are among the declared ones;
# without that test the declaration could not go red.
DYNAMIC_EVENT_SITES: dict[str, frozenset[str]] = {}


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


def _is_src_import(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.ImportFrom)
        and node.level == 0
        and node.module is not None
        and (node.module == "src" or node.module.startswith("src."))
    )


def _src_imports(tree: ast.Module) -> dict[str, tuple[str, str]]:
    """Local name -> (module, name) for every ``from src... import name``,
    at module level or inside a function."""
    imports: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if _is_src_import(node):
            for alias in node.names:
                imports[alias.asname or alias.name] = (node.module, alias.name)
    return imports


def _bound_names(function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> set[str]:
    """The names a function binds locally: its parameters and every name it
    (or a function nested in it) stores to. Over-inclusive on purpose: a name
    counted local when it is not only makes its site dynamic, never wrong."""
    arguments = function.args
    names = {
        arg.arg
        for arg in (
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
            *(a for a in (arguments.vararg, arguments.kwarg) if a is not None),
        )
    }
    body = function.body if isinstance(function.body, list) else [function.body]
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                names.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)) and not _is_src_import(node):
                # A local ``from src... import NAME`` stays resolvable (_src_imports).
                names.update((a.asname or a.name).split(".")[0] for a in node.names)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
    return names


class _SiteCollector(ast.NodeVisitor):
    """Every expression written as an event type, with the names bound by the
    functions around it."""

    def __init__(self) -> None:
        self.stack: list[str] = []
        self.bound: list[set[str]] = []
        self.values: list[tuple[ast.expr, int, str, frozenset[str]]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def _function(self, node) -> None:
        self.stack.append(getattr(node, "name", "<lambda>"))
        self.bound.append(_bound_names(node))
        self.generic_visit(node)
        self.bound.pop()
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _function

    def _add(self, value: ast.expr, line: int) -> None:
        local = frozenset().union(*self.bound)
        self.values.append((value, line, ".".join(self.stack) or "<module>", local))

    def visit_Dict(self, node: ast.Dict) -> None:
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and key.value == "t":
                self._add(value, node.lineno)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if (isinstance(func, ast.Name) and func.id == "dict") or (
            isinstance(func, ast.Attribute) and func.attr == "update"
        ):
            for keyword in node.keywords:
                if keyword.arg == "t":
                    self._add(keyword.value, node.lineno)
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "setdefault"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "t"
        ):
            default = node.args[1] if len(node.args) > 1 else ast.Constant(None)
            self._add(default, node.lineno)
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

    def types_of(value: ast.expr, module: str, local: frozenset[str]) -> set[str] | None:
        """The event types ``value`` can take, or None when it is computed."""
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return {value.value}
        if isinstance(value, ast.Name) and value.id not in local:
            resolved = resolve(module, value.id)
            return None if resolved is None else {resolved}
        if isinstance(value, ast.IfExp):
            body = types_of(value.body, module, local)
            orelse = types_of(value.orelse, module, local)
            return None if body is None or orelse is None else body | orelse
        return None

    scan = Scan(literal={}, dynamic=[])
    for module, (path, tree) in trees.items():
        collector = _SiteCollector()
        collector.visit(tree)
        relative = path.relative_to(root).as_posix()
        for value, line, function, local in collector.values:
            site = Site(relative, line, function, ast.unparse(value))
            events = types_of(value, module, local)
            if events is None:
                scan.dynamic.append(site)
            else:
                for event in sorted(events):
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


@pytest.fixture(scope="module")
def real_scan() -> Scan:
    """One read-only scan of ``backend/src``, shared by the real-code tests."""
    return scan_event_sites(BACKEND_DIR)


def test_every_event_type_is_registered(real_scan):
    problems = registry_problems(
        real_scan,
        EVENT_CAPABILITIES,
        DYNAMIC_EVENT_SITES,
        _planned_capabilities(),
    )
    assert problems == [], "\n".join(problems)


def test_module_constants_are_resolved_in_the_real_code(real_scan):
    # runner.COMPACTION_EVENT, used in runner.py and imported by services.py.
    sites = {site.path for site in real_scan.literal["compaction"]}
    assert "src/agents/runner.py" in sites
    assert "src/domains/conversations/services.py" not in {s.path for s in real_scan.dynamic}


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


def test_conditional_of_literals_and_constants_is_resolved(tmp_path):
    root = _tree(
        tmp_path,
        {
            "src/a.py": 'THINKING = "thinking"\n',
            "src/b.py": (
                "from src.a import THINKING\n\n"
                "class S:\n"
                "    def go(self):\n"
                '        return {"t": THINKING if self.inside else "answer"}\n'
            ),
        },
    )
    scan = scan_event_sites(root)
    assert scan.dynamic == []
    assert set(scan.literal) == {"answer", "thinking"}


def test_conditional_with_a_computed_branch_is_dynamic(tmp_path):
    root = _tree(
        tmp_path,
        {"src/s.py": 'def go(x, kind):\n    return {"t": "answer" if x else kind()}\n'},
    )
    assert [site.expression for site in scan_event_sites(root).dynamic] == [
        "'answer' if x else kind()"
    ]


def test_update_and_setdefault_are_sites(tmp_path):
    root = _tree(
        tmp_path,
        {
            "src/s.py": (
                "def go(event):\n"
                '    event.update(t="updated")\n'
                '    event.setdefault("t", "defaulted")\n'
            )
        },
    )
    problems = registry_problems(scan_event_sites(root), {}, {}, set())
    assert any("'updated'" in p and "not registered" in p for p in problems), problems
    assert any("'defaulted'" in p and "not registered" in p for p in problems), problems


@pytest.mark.parametrize(
    "body",
    [
        # A parameter shadows the module constant.
        'KIND = "answer"\n\ndef go(KIND):\n    return {"t": KIND}\n',
        # So does an assignment inside the function.
        'KIND = "answer"\n\ndef go(x):\n    KIND = x\n    return {"t": KIND}\n',
        # And a name bound by the function enclosing a closure.
        'KIND = "answer"\n\ndef go(x):\n    for KIND in x:\n'
        '        def emit():\n            return {"t": KIND}\n',
    ],
    ids=["parameter", "assignment", "closure"],
)
def test_a_locally_bound_name_is_dynamic_even_when_it_shadows_a_constant(tmp_path, body):
    root = _tree(tmp_path, {"src/s.py": body})
    scan = scan_event_sites(root)
    assert scan.literal == {}
    assert [site.expression for site in scan.dynamic] == ["KIND"]


def test_module_constant_unshadowed_inside_a_function_is_resolved(tmp_path):
    root = _tree(
        tmp_path,
        {"src/s.py": 'KIND = "answer"\n\ndef go(x):\n    y = x\n    return {"t": KIND}\n'},
    )
    scan = scan_event_sites(root)
    assert scan.dynamic == [] and set(scan.literal) == {"answer"}


def test_the_real_code_has_no_dynamic_event_site():
    # Every type the backend emits is static: the allowlist stays empty. A
    # dynamic site in the real code is reported by
    # test_every_event_type_is_registered.
    assert DYNAMIC_EVENT_SITES == {}


def test_think_splitter_types_are_resolved_statically(real_scan):
    for event in ("answer", "thinking"):
        assert "src/agents/think_splitter.py" in {site.path for site in real_scan.literal[event]}
