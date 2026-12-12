"""The whole database schema, held by a snapshot.

Alembic owns the business tables, and ``test_migrations.py`` holds the
migration chain and the models together (``alembic check``). Two other
tenants share the database without Alembic: the LangGraph checkpointer tables
(``AsyncPostgresSaver.setup``) and ``rag.kb_chunks`` (langchain-postgres,
``init_kb_store``). A library upgrade can change them with no test noticing.

``backend/tests/fixtures/db_schema.json`` is the schema the backend builds on
a fresh cluster, along the boot path (migrations, checkpointer setup, KB
store): every table of ``public`` and ``rag`` with its columns, constraints,
indexes and triggers, and the installed extensions, every name
schema-qualified. Any schema change, intended or not, turns this test red until the
snapshot is regenerated in the same change. How to: ``docs/dev/contracts.md``.
"""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import psycopg
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(relative: str):
    path = REPO_ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


snapshots = _load("scripts/dev/contract_snapshots.py")

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def built_cluster(tmp_path_factory):
    """A throwaway cluster carrying the schema the boot path builds.

    Its own cluster: the session one is shared, and other modules create and
    drop ``rag.kb_chunks`` on it."""
    from src.launcher.postgres_runtime import start_postgres, stop_postgres

    handle = start_postgres(tmp_path_factory.mktemp("pg-schema-snapshot") / "data")
    try:
        snapshots.build_schema(handle)
        yield handle
    finally:
        stop_postgres(handle)


def _stored() -> dict:
    return json.loads(snapshots.DB_SCHEMA_FILE.read_text(encoding="utf-8"))


def test_schema_matches_the_snapshot(built_cluster):
    with psycopg.connect(built_cluster.psycopg_url) as conn:
        live = snapshots.db_schema(conn)
    differences = snapshots.schema_differences(_stored(), live)
    assert differences == [], (
        "The database schema differs from tests/fixtures/db_schema.json:\n"
        + "\n".join(differences)
        + f"\nIf the change is intended, run `{snapshots.command('db-schema')}`."
    )


def test_snapshot_covers_the_three_tenants():
    tables = set(_stored()["tables"])
    assert {"public.llms", "public.conversations", "public.messages"} <= tables
    assert {
        "public.checkpoints",
        "public.checkpoint_blobs",
        "public.checkpoint_writes",
        "public.checkpoint_migrations",
    } <= tables
    assert "rag.kb_chunks" in tables


def test_every_name_in_the_snapshot_is_schema_qualified():
    # Read under an empty search_path: a reference never depends on the
    # connection's settings, and public.x cannot pass for rag.x.
    kb_chunks = _stored()["tables"]["rag.kb_chunks"]
    assert kb_chunks["constraints"]["fk_kb_chunks_kb_id"] == (
        "FOREIGN KEY (kb_id) REFERENCES public.knowledge_base(id) ON DELETE CASCADE"
    )
    assert kb_chunks["columns"]["embedding"] == "public.vector(384) not null"


def test_a_schema_change_on_the_cluster_is_reported(built_cluster):
    # DDL is transactional in PostgreSQL: the change is read, then rolled back.
    with psycopg.connect(built_cluster.psycopg_url) as conn:
        conn.execute("ALTER TABLE rag.kb_chunks ADD COLUMN probe INTEGER")
        conn.execute("DROP INDEX public.checkpoint_blobs_thread_id_idx")
        live = snapshots.db_schema(conn)
        conn.rollback()
    differences = snapshots.schema_differences(_stored(), live)
    assert any("rag.kb_chunks" in d and "probe" in d for d in differences), differences
    assert any("checkpoint_blobs_thread_id_idx" in d for d in differences), differences


def test_a_mutated_snapshot_is_reported(built_cluster):
    with psycopg.connect(built_cluster.psycopg_url) as conn:
        live = snapshots.db_schema(conn)
    mutated = copy.deepcopy(_stored())
    del mutated["tables"]["public.checkpoint_writes"]["columns"]["task_path"]
    mutated["tables"]["public.messages"]["columns"]["content"] = "text"
    differences = snapshots.schema_differences(mutated, live)
    assert any("public.checkpoint_writes" in d and "task_path" in d for d in differences)
    assert any("public.messages" in d and "content" in d for d in differences)
