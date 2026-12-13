#!/usr/bin/env python3
"""Regenerate the contract snapshots the backend tests hold the code against.

    python scripts/dev/contract_snapshots.py api-surface
    python scripts/dev/contract_snapshots.py capabilities-doc
    python scripts/dev/contract_snapshots.py db-schema
    python scripts/dev/contract_snapshots.py wire-contract

Run from the repository root with the backend's venv active (the commands
import the backend). Each one rewrites one file:

- ``api-surface``: ``backend/tests/quality/api_surface.json``, every route,
  parameter and schema property of the API, and the operations whose response
  names no model. Classifications already in the
  file are kept, entries the app no longer has leave it, and new entries are
  written ``null``: ``tests/test_api_surface.py`` stays red until each is set
  to ``"base"`` or to the capability it belongs to.
- ``capabilities-doc``: ``docs/dev/chat-capabilities.md``, rendered from
  ``backend/tests/quality/coverage.json`` (the one machine source of the
  capability plan, edited by hand).
- ``db-schema``: ``backend/tests/fixtures/db_schema.json``, the schema the
  backend builds on a fresh throwaway cluster (migrations, checkpointer setup,
  KB store), read from the PostgreSQL catalog.
- ``wire-contract``: ``backend/tests/fixtures/wire_contract.json``, what the
  backend sends to its inference children and reads back
  (``scripts/dev/wire_contract.py``). It prints the hash the inference mock
  declares in ``tools/inference-mock/CONTRACT``, which it never writes: the
  mock is brought in line with the contract first, by hand.

The tests load this module for the same functions, so a snapshot is always
compared to what this script would write. What each snapshot holds and when to
regenerate it: ``docs/dev/contracts.md``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.core.capabilities import BASE  # noqa: E402  (needs BACKEND_DIR on the path)

COVERAGE_FILE = BACKEND_DIR / "tests" / "quality" / "coverage.json"
API_SURFACE_FILE = BACKEND_DIR / "tests" / "quality" / "api_surface.json"
DB_SCHEMA_FILE = BACKEND_DIR / "tests" / "fixtures" / "db_schema.json"
CAPABILITIES_DOC = REPO_ROOT / "docs" / "dev" / "chat-capabilities.md"

STATUSES = ("planned", "active")
ENTRY_KEYS = ("description", "release", "status", "activated_by", "scenarios")
CAPABILITY_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
SCENARIO_ID = re.compile(r"^CH-[A-Z]+[0-9]+$")
API_SECTIONS = ("routes", "parameters", "properties", "untyped_responses")
DB_SCHEMAS = ("public", "rag")


def command(name: str) -> str:
    return f"python scripts/dev/contract_snapshots.py {name}"


def json_text(data: dict) -> str:
    """How every snapshot file is written: the given key order, two-space
    indent, ASCII, one trailing newline."""
    return json.dumps(data, indent=2, sort_keys=False, ensure_ascii=True) + "\n"


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json_text(data), encoding="utf-8", newline="\n")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# ------------------------------------------------------------- capabilities


def coverage_problems(coverage: dict) -> list[str]:
    """What is wrong with ``coverage.json`` on its own."""
    problems: list[str] = []
    capabilities = coverage.get("capabilities")
    if not isinstance(capabilities, dict):
        return ["coverage.json: a top-level 'capabilities' object is required"]
    for name, entry in capabilities.items():
        where = f"coverage.json: {name!r}"
        if name == BASE or not CAPABILITY_NAME.match(name):
            problems.append(f"{where}: not a capability name (snake_case, never {BASE!r})")
        if not isinstance(entry, dict):
            problems.append(f"{where}: an object is required")
            continue
        for key in sorted(set(entry) - set(ENTRY_KEYS)):
            problems.append(f"{where}: unknown key {key!r}")
        for key in sorted(set(ENTRY_KEYS) - set(entry)):
            problems.append(f"{where}: missing key {key!r}")
        for key in ("description", "release"):
            if key in entry and not (isinstance(entry[key], str) and entry[key].strip()):
                problems.append(f"{where}: {key} must be a non-empty string")
        status = entry.get("status")
        if "status" in entry and status not in STATUSES:
            problems.append(f"{where}: status {status!r} is not one of {', '.join(STATUSES)}")
        activated_by = entry.get("activated_by")
        if "activated_by" in entry and not (
            isinstance(activated_by, list)
            and activated_by
            and all(isinstance(pr, str) and pr.strip() for pr in activated_by)
        ):
            problems.append(f"{where}: activated_by must list the pull request(s)")
        scenarios = entry.get("scenarios")
        if "scenarios" in entry:
            if not isinstance(scenarios, list):
                problems.append(f"{where}: scenarios must be a list")
                continue
            for scenario in scenarios:
                if not (isinstance(scenario, str) and SCENARIO_ID.match(scenario)):
                    problems.append(f"{where}: scenario {scenario!r} is not a CH-* id")
            if len(set(scenarios)) != len(scenarios):
                problems.append(f"{where}: a scenario is listed twice")
            if status == "active" and not scenarios:
                problems.append(f"{where}: active with no scenario")
    return problems


def app_capabilities_problems(coverage: dict, app_capabilities: frozenset[str]) -> list[str]:
    """``APP_CAPABILITIES`` against the ``active`` entries of ``coverage.json``."""
    entries = coverage.get("capabilities", {})
    active = {name for name, entry in entries.items() if entry.get("status") == "active"}
    problems: list[str] = []
    for name in sorted(set(app_capabilities) - active):
        state = entries[name].get("status") if name in entries else "absent"
        problems.append(
            f"{name!r} is declared in APP_CAPABILITIES but not active in coverage.json "
            f"({state})"
        )
    for name in sorted(active - set(app_capabilities)):
        problems.append(
            f"{name!r} is active in coverage.json but not declared in APP_CAPABILITIES "
            f"(src/core/capabilities.py)"
        )
    return problems


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_capabilities_doc(coverage: dict) -> str:
    """``docs/dev/chat-capabilities.md``, rendered from ``coverage.json``."""
    lines = [
        "<!--",
        "  Generated from backend/tests/quality/coverage.json; do not edit by hand.",
        f"  Regenerate: {command('capabilities-doc')}",
        "-->",
        "",
        "# Chat capabilities",
        "",
        "The chat capabilities of each release, their state, the pull request that",
        "activates each one and the end-to-end scenarios that prove it. The source is",
        "`backend/tests/quality/coverage.json`; this page is generated from it.",
        "",
        "A capability is `planned` until the pull request that activates it lands with",
        "its scenarios. It is then `active` and declared in `APP_CAPABILITIES`",
        "(`backend/src/core/capabilities.py`); an `active` capability has at least one",
        "scenario. How to change the plan: [Contracts and registries](contracts.md).",
        "",
        "| Capability | What it does | Release | Status | Activated by | Scenarios |",
        "|---|---|---|---|---|---|",
    ]
    for name, entry in coverage.get("capabilities", {}).items():
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{name}`",
                    _cell(entry["description"]),
                    _cell(entry["release"]),
                    entry["status"],
                    ", ".join(entry["activated_by"]),
                    ", ".join(entry["scenarios"]) or "none yet",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------- API surface


def api_surface_keys(app) -> dict[str, set[str]]:
    """Every route, parameter and schema property of a FastAPI ``app``."""
    routes: set[str] = set()
    for route in app.routes:
        path = getattr(route, "path", repr(route))
        methods = getattr(route, "methods", None)
        if methods:
            routes.update(f"{method} {path}" for method in methods)
        else:
            routes.add(f"{type(route).__name__.upper()} {path}")
    schema = app.openapi()
    parameters = {
        f"{method.upper()} {path} {parameter['in']}:{parameter['name']}"
        for path, operations in schema.get("paths", {}).items()
        for method, operation in operations.items()
        for parameter in operation.get("parameters", [])
    }
    properties = {
        f"{name}.{prop}"
        for name, model in schema.get("components", {}).get("schemas", {}).items()
        for prop in model.get("properties", {})
    }
    untyped_responses = {
        f"{method.upper()} {path}"
        for path, operations in schema.get("paths", {}).items()
        for method, operation in operations.items()
        if not _names_a_model(
            [
                response
                for code, response in operation.get("responses", {}).items()
                if str(code).startswith("2")
            ]
        )
    }
    return {
        "routes": routes,
        "parameters": parameters,
        "properties": properties,
        "untyped_responses": untyped_responses,
    }


def _names_a_model(node) -> bool:
    """Whether an OpenAPI fragment references a component schema anywhere
    (``$ref``, also under ``items`` or ``additionalProperties``)."""
    if isinstance(node, dict):
        return "$ref" in node or any(_names_a_model(value) for value in node.values())
    if isinstance(node, list):
        return any(_names_a_model(value) for value in node)
    return False


def merge_api_surface(keys: dict[str, set[str]], stored: dict) -> dict:
    """The file the generator writes: the app's entries, sorted, with the
    classifications ``stored`` already has and ``None`` for the new ones."""
    return {
        section: {key: stored.get(section, {}).get(key) for key in sorted(keys[section])}
        for section in API_SECTIONS
    }


def api_surface_problems(
    keys: dict[str, set[str]], stored: dict, capabilities: set[str]
) -> list[str]:
    problems: list[str] = []
    regenerate = command("api-surface")
    for section in API_SECTIONS:
        entries = stored.get(section, {})
        for key in sorted(keys[section]):
            if entries.get(key) is None:
                problems.append(
                    f"{section}: {key!r} is unclassified: run `{regenerate}`, then set it "
                    f'to "{BASE}" or to its capability in api_surface.json'
                )
        for key in sorted(set(entries) - keys[section]):
            problems.append(f"{section}: {key!r} is no longer in the app: run `{regenerate}`")
        for key, value in sorted(entries.items()):
            if value is not None and value != BASE and value not in capabilities:
                problems.append(
                    f"{section}: {key!r} names capability {value!r}, which coverage.json "
                    f"does not list"
                )
    return problems


# ----------------------------------------------------------------- DB schema


def build_schema(handle) -> None:
    """Build on ``handle``'s cluster the schema the backend's boot builds:
    the Alembic migrations, the checkpointer's tables, the KB store."""
    import asyncio

    from src.agents.checkpoint import open_checkpointer
    from src.database.migrations import run_migrations
    from src.ingestion import vector_store

    run_migrations(handle)

    async def _setup_checkpointer() -> None:
        async with open_checkpointer(handle.psycopg_url):
            pass

    asyncio.run(_setup_checkpointer())
    vector_store.init_kb_store(handle)
    vector_store.close_kb_store()


def _column_definition(
    type_: str, not_null: bool, default: str | None, generated: str, identity: str
) -> str:
    """A column the way DDL reads it: ``text not null default ''::text``."""
    parts = [type_]
    if not_null:
        parts.append("not null")
    if identity:
        parts.append(
            "generated always as identity"
            if identity == "a"
            else "generated by default as identity"
        )
    elif generated:
        parts.append(f"generated always as ({default}) stored")
    elif default is not None:
        parts.append(f"default {default}")
    return " ".join(parts)


def db_schema(conn) -> dict:
    """The tables of the ``public`` and ``rag`` schemas, read from the catalog
    through the psycopg connection ``conn`` (inside its transaction).

    The search path is emptied first, so the catalog functions qualify every
    name they print (``public.knowledge_base``, ``public.vector(384)``): the
    snapshot does not depend on the connection's settings. The setting holds
    for the rest of the session, unless the caller rolls the transaction back."""
    conn.execute("SET search_path = ''")
    tables: dict[str, dict] = {}
    relations = conn.execute(
        "SELECT n.nspname, c.relname, c.oid, c.relkind FROM pg_class c"
        " JOIN pg_namespace n ON n.oid = c.relnamespace"
        " WHERE n.nspname = ANY(%s) AND c.relkind IN ('r', 'p', 'v', 'm', 'f')"
        " ORDER BY n.nspname, c.relname",
        (list(DB_SCHEMAS),),
    ).fetchall()
    for schema, name, oid, kind in relations:
        columns = {
            column: _column_definition(*definition)
            for column, *definition in conn.execute(
                "SELECT a.attname, format_type(a.atttypid, a.atttypmod), a.attnotnull,"
                " pg_get_expr(d.adbin, d.adrelid), a.attgenerated, a.attidentity"
                " FROM pg_attribute a"
                " LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum"
                " WHERE a.attrelid = %s AND a.attnum > 0 AND NOT a.attisdropped"
                " ORDER BY a.attname",
                (oid,),
            ).fetchall()
        }
        constraints = dict(
            conn.execute(
                "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint"
                " WHERE conrelid = %s ORDER BY conname",
                (oid,),
            ).fetchall()
        )
        indexes = dict(
            conn.execute(
                "SELECT indexname, indexdef FROM pg_indexes"
                " WHERE schemaname = %s AND tablename = %s ORDER BY indexname",
                (schema, name),
            ).fetchall()
        )
        triggers = dict(
            conn.execute(
                "SELECT tgname, pg_get_triggerdef(oid) FROM pg_trigger"
                " WHERE tgrelid = %s AND NOT tgisinternal ORDER BY tgname",
                (oid,),
            ).fetchall()
        )
        tables[f"{schema}.{name}"] = {
            "kind": {"r": "table", "p": "partitioned table", "v": "view"}.get(kind, kind),
            "columns": columns,
            "constraints": constraints,
            "indexes": indexes,
            "triggers": triggers,
        }
    extensions = [row[0] for row in conn.execute("SELECT extname FROM pg_extension ORDER BY 1")]
    return {"extensions": extensions, "tables": tables}


def schema_differences(stored, live, path: tuple[str, ...] = ()) -> list[str]:
    """Each difference between two schema snapshots, one line each."""
    where = " / ".join(path) or "schema"
    if isinstance(stored, dict) and isinstance(live, dict):
        differences: list[str] = []
        for key in sorted(set(stored) | set(live)):
            here = " / ".join((*path, key))
            if key not in live:
                differences.append(f"{here}: in the snapshot, not in the database")
            elif key not in stored:
                differences.append(f"{here}: in the database, not in the snapshot")
            else:
                differences.extend(schema_differences(stored[key], live[key], (*path, key)))
        return differences
    if stored != live:
        return [f"{where}: snapshot {stored!r}, database {live!r}"]
    return []


def write_db_schema() -> None:
    import psycopg

    import run
    from src.launcher.postgres_runtime import start_postgres, stop_postgres

    run.set_event_loop_policy()  # psycopg's async mode needs the selector loop on Windows
    with tempfile.TemporaryDirectory(prefix="erudi-schema-") as tmp:
        handle = start_postgres(Path(tmp) / "data")
        try:
            build_schema(handle)
            with psycopg.connect(handle.psycopg_url) as conn:
                schema = db_schema(conn)
        finally:
            stop_postgres(handle)
    _write_json(DB_SCHEMA_FILE, schema)


# ----------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "snapshot", choices=("api-surface", "capabilities-doc", "db-schema", "wire-contract")
    )
    args = parser.parse_args(argv)

    if args.snapshot == "api-surface":
        from src.main import app

        merged = merge_api_surface(api_surface_keys(app), _read_json(API_SURFACE_FILE))
        _write_json(API_SURFACE_FILE, merged)
        unclassified = [
            f"{section}: {key}"
            for section, entries in merged.items()
            for key, value in entries.items()
            if value is None
        ]
        print(f"Wrote {API_SURFACE_FILE.relative_to(REPO_ROOT)}")
        if unclassified:
            print(f'Classify these ("{BASE}" or a capability of coverage.json):')
            print("\n".join(f"  {line}" for line in unclassified))
    elif args.snapshot == "capabilities-doc":
        coverage = _read_json(COVERAGE_FILE)
        problems = coverage_problems(coverage)
        if problems:
            print("\n".join(problems), file=sys.stderr)
            return 1
        CAPABILITIES_DOC.write_text(
            render_capabilities_doc(coverage), encoding="utf-8", newline="\n"
        )
        print(f"Wrote {CAPABILITIES_DOC.relative_to(REPO_ROOT)}")
    elif args.snapshot == "db-schema":
        write_db_schema()
        print(f"Wrote {DB_SCHEMA_FILE.relative_to(REPO_ROOT)}")
    else:
        import wire_contract

        contract = wire_contract.generate()
        _write_json(wire_contract.WIRE_CONTRACT_FILE, contract)
        print(f"Wrote {wire_contract.WIRE_CONTRACT_FILE.relative_to(REPO_ROOT)}")
        print(
            f"Its hash, for {wire_contract.MOCK_CONTRACT_FILE.relative_to(REPO_ROOT)} once the "
            f"mock implements it: {wire_contract.contract_hash(contract)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
