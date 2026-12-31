"""Alembic migration guards (#96).

These spin their OWN throwaway pgserver cluster because they mutate the schema
(the session-scoped cluster is shared and migrated to head once). The module
starts one cluster, and every test gets a database of its own on it, created
empty (no ``alembic_version``) with the ``vector`` extension, as
``start_postgres`` leaves the ``erudi`` database, and a backups folder of its
own. Two guarantees:

1. ``run_migrations`` on a fresh DB brings it to head AND the migration chain
   stays in sync with the SQLAlchemy models (``alembic check`` finds no diff).
2. ``run_migrations`` on a pre-Alembic DB (created by ``create_all``, no
   ``alembic_version``) ADOPTS it by stamping the baseline — it must not replay
   the baseline's CREATE TABLEs (which would collide) and must keep the data.
"""

import itertools
import uuid
import logging
import subprocess
from dataclasses import replace

import psycopg
import pytest
from alembic import command
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.core import config
from src.database.backup import (
    _dump_target,
    backup_database,
    backups_dir_for,
    describe_dump_failure,
)
from src.database.core import Base
from src.database.migrations import (
    BASELINE_REVISION,
    ROOT_DIR,
    _alembic_config,
    _head_revision,
    run_migrations,
)
from src.database.seed import Database_Seeder
from src.engines.cpu_engine import CPU_Engine
from src.entities.Llm import Llm
from src.launcher.postgres_runtime import _uri_for_db, start_postgres, stop_postgres


def _alembic_version(url: str) -> str | None:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            if not inspect(conn).has_table("alembic_version"):
                return None
            return conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
    finally:
        engine.dispose()


_DATABASE_NUMBERS = itertools.count()


@pytest.fixture(scope="module")
def migrations_cluster(tmp_path_factory):
    handle = start_postgres(tmp_path_factory.mktemp("pg-migrations") / "data")
    try:
        yield handle
    finally:
        stop_postgres(handle)


@pytest.fixture
def fresh_cluster(migrations_cluster, tmp_path):
    """A handle on an empty database of this test's own, on the module cluster.

    ``data_dir`` is a folder of this test's own as well: ``backups_dir_for``
    (data_dir.parent/db-backups) is the only thing the migrations and the
    backups read from it, so each test gets its own snapshots folder.
    """
    name = f"mig_{next(_DATABASE_NUMBERS)}"
    with psycopg.connect(migrations_cluster.psycopg_url, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    psycopg_url = _uri_for_db(migrations_cluster.psycopg_url, name)
    # Extensions are per database: the same as start_postgres gives `erudi`.
    with psycopg.connect(psycopg_url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    yield replace(
        migrations_cluster,
        data_dir=data_dir,
        psycopg_url=psycopg_url,
        sqlalchemy_url=psycopg_url.replace("postgresql://", "postgresql+psycopg://", 1),
    )


@pytest.mark.integration
def test_fresh_db_upgrades_to_head_and_matches_models(fresh_cluster):
    url = fresh_cluster.sqlalchemy_url

    run_migrations(fresh_cluster)

    # Nothing to lose on a fresh install: run_migrations takes no snapshot.
    backups = backups_dir_for(fresh_cluster.data_dir)
    assert not backups.exists() or not list(backups.glob("*.dump"))

    engine = create_engine(url)
    try:
        tables = set(inspect(engine).get_table_names())
    finally:
        engine.dispose()
    assert "llms" in tables and "conversations" in tables
    # training_jobs was dropped by revision 7bc061d58b4e (dead fine-tuning code).
    assert "training_jobs" not in tables
    assert _alembic_version(url) == _head_revision(_alembic_config(url))

    # The migration chain must equal the models: autogenerate detects no diff.
    # command.check raises CommandError if the schema drifts from Base.metadata.
    command.check(_alembic_config(url))


@pytest.mark.integration
def test_pre_alembic_db_is_stamped_not_replayed(fresh_cluster):
    url = fresh_cluster.sqlalchemy_url

    # Simulate a database created by the old create_all path: the FULL historical
    # schema (including the since-dropped training_jobs) but no alembic_version
    # table. Build it from the baseline revision, then strip alembic_version so it
    # looks pre-Alembic — Base.metadata.create_all no longer carries training_jobs
    # and so cannot stand in for the schema the drop migration expects.
    cfg = _alembic_config(url)
    command.upgrade(cfg, BASELINE_REVISION)
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(text("DROP TABLE alembic_version"))
        assert inspect(engine).has_table("training_jobs")
    finally:
        engine.dispose()
    assert _alembic_version(url) is None

    # Must STAMP the baseline (no CREATE TABLE collision), then apply newer
    # revisions to head — here, dropping training_jobs.
    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    engine = create_engine(url)
    try:
        tables = set(inspect(engine).get_table_names())
    finally:
        engine.dispose()
    assert "llms" in tables
    assert "training_jobs" not in tables


GENERATION_HINTS_REVISION = "f3b7a9c2d5e1"


@pytest.mark.integration
def test_generation_hints_column_is_nullable_and_backfills_null(fresh_cluster):
    """#388: llms.generation_hints lands as a nullable JSON column; rows that
    predate the revision read NULL (= "no hints", the fallback sampling)."""
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, f"{GENERATION_HINTS_REVISION}-1")
    engine = create_engine(url)
    try:
        assert "generation_hints" not in {c["name"] for c in inspect(engine).get_columns("llms")}
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, is_base, category, "
                    "is_attached_to_kb) VALUES ('Old', 0, 'org/old', 'qwen', true, false, "
                    "'general', false)"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    engine = create_engine(url)
    try:
        columns = {c["name"]: c for c in inspect(engine).get_columns("llms")}
        assert columns["generation_hints"]["nullable"] is True
        with engine.connect() as conn:
            stored = conn.execute(
                text("SELECT generation_hints FROM llms WHERE link='org/old'")
            ).scalar()
        assert stored is None
    finally:
        engine.dispose()
    assert _alembic_version(url) == _head_revision(cfg)


ARTIFACT_SIZE_REVISION = "b6e1a4d8c2f7"


@pytest.mark.integration
def test_artifact_size_bytes_column_is_nullable_bigint_and_backfills_null(fresh_cluster):
    """llms.artifact_size_bytes lands as a nullable BIGINT (model artifacts exceed
    2^31 bytes); rows that predate the revision read NULL (= size unknown, the
    frontend keeps its estimate)."""
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, f"{ARTIFACT_SIZE_REVISION}-1")
    engine = create_engine(url)
    try:
        assert "artifact_size_bytes" not in {c["name"] for c in inspect(engine).get_columns("llms")}
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, is_base, category, "
                    "is_attached_to_kb) VALUES ('Old', 0, 'org/old', 'qwen', true, false, "
                    "'general', false)"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    engine = create_engine(url)
    try:
        columns = {c["name"]: c for c in inspect(engine).get_columns("llms")}
        assert columns["artifact_size_bytes"]["nullable"] is True
        assert "BIGINT" in str(columns["artifact_size_bytes"]["type"]).upper()
        with engine.begin() as conn:
            stored = conn.execute(
                text("SELECT artifact_size_bytes FROM llms WHERE link='org/old'")
            ).scalar()
            assert stored is None
            conn.execute(
                text("UPDATE llms SET artifact_size_bytes = 3090000000 WHERE link='org/old'")
            )
            assert (
                conn.execute(
                    text("SELECT artifact_size_bytes FROM llms WHERE link='org/old'")
                ).scalar()
                == 3_090_000_000
            )
    finally:
        engine.dispose()
    assert _alembic_version(url) == _head_revision(cfg)


@pytest.mark.integration
def test_language_column_backfills_existing_settings_row(fresh_cluster):
    # #385: a pre-existing user_settings row (created before the language
    # setting existed) must come out of the migration with language='en'
    # and the column NOT NULL, so the API never serves a null language.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "d1a4f7c39b52")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO user_settings (web_search_enabled) VALUES (true)"))
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            row = conn.execute(text("SELECT web_search_enabled, language FROM user_settings")).one()
            columns = {c["name"]: c for c in inspect(conn).get_columns("user_settings")}
    finally:
        engine.dispose()
    assert row == (True, "en")
    assert columns["language"]["nullable"] is False


@pytest.mark.integration
def test_reasoning_effort_columns_backfill_existing_rows(fresh_cluster):
    # 1.1.2: the level is NOT NULL with a server default, so a settings row and
    # a conversation that predate the feature both come out of the migration at
    # "medium" -- the level at which nothing about their behaviour changes.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "c1d5b83f9a24")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO user_settings (web_search_enabled) VALUES (true)"))
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, is_base, category, "
                    "is_attached_to_kb) VALUES ('Old', 0, 'org/old', 'qwen', true, false, "
                    "'general', false)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO conversations (llm_id, name, web_search_enabled) "
                    "SELECT id, 'Old chat', false FROM llms WHERE link='org/old'"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            assert (
                conn.execute(text("SELECT default_reasoning_effort FROM user_settings")).scalar()
                == "medium"
            )
            assert (
                conn.execute(text("SELECT reasoning_effort FROM conversations")).scalar()
                == "medium"
            )
            settings_columns = {c["name"]: c for c in inspect(conn).get_columns("user_settings")}
            conversation_columns = {
                c["name"]: c for c in inspect(conn).get_columns("conversations")
            }
    finally:
        engine.dispose()
    assert settings_columns["default_reasoning_effort"]["nullable"] is False
    assert conversation_columns["reasoning_effort"]["nullable"] is False
    assert _alembic_version(url) == _head_revision(cfg)


@pytest.mark.integration
def test_compaction_threshold_columns_backfill_existing_rows(fresh_cluster):
    # #607: the threshold is NOT NULL with a server default, so a settings row
    # and a conversation that predate the feature both come out of the
    # migration at 80 -- the percentage compaction always fired at.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "b7f1c4e9a25d")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO user_settings (web_search_enabled) VALUES (true)"))
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, is_base, category, "
                    "is_attached_to_kb) VALUES ('Old', 0, 'org/old', 'qwen', true, false, "
                    "'general', false)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO conversations (llm_id, name, web_search_enabled) "
                    "SELECT id, 'Old chat', false FROM llms WHERE link='org/old'"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            assert (
                conn.execute(
                    text("SELECT default_compaction_threshold FROM user_settings")
                ).scalar()
                == 80
            )
            assert (
                conn.execute(text("SELECT compaction_threshold FROM conversations")).scalar() == 80
            )
            settings_columns = {c["name"]: c for c in inspect(conn).get_columns("user_settings")}
            conversation_columns = {
                c["name"]: c for c in inspect(conn).get_columns("conversations")
            }
    finally:
        engine.dispose()
    for column in (
        settings_columns["default_compaction_threshold"],
        conversation_columns["compaction_threshold"],
    ):
        assert column["nullable"] is False
        assert str(column["type"]) == "SMALLINT"
    assert _alembic_version(url) == _head_revision(cfg)


@pytest.mark.integration
def test_model_defaults_table_lands_on_a_populated_database(fresh_cluster):
    # #609: the per-model conversation defaults get their own table, keyed by
    # the model and deleted with it. A 1.1.3 database (settings, models and a
    # conversation) migrates without touching a row, starts with nothing
    # saved, and the chain still equals the models.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "a3e8c6f1d742")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO user_settings (web_search_enabled) VALUES (true)"))
            for link in ("org/kept", "org/deleted"):
                conn.execute(
                    text(
                        "INSERT INTO llms (name, local, link, type, quantized, is_base, "
                        "category, is_attached_to_kb) VALUES (:link, 1, :link, 'qwen', true, "
                        "false, 'general', false)"
                    ),
                    {"link": link},
                )
            conn.execute(
                text(
                    "INSERT INTO conversations (llm_id, name, web_search_enabled) "
                    "SELECT id, 'Old chat', false FROM llms WHERE link='org/deleted'"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    command.check(cfg)
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            columns = {c["name"]: c for c in inspect(conn).get_columns("model_defaults")}
            (foreign_key,) = inspect(conn).get_foreign_keys("model_defaults")
            assert conn.execute(text("SELECT count(*) FROM model_defaults")).scalar() == 0
            assert conn.execute(text("SELECT count(*) FROM llms")).scalar() == 2
            assert conn.execute(text("SELECT count(*) FROM conversations")).scalar() == 1
            conn.execute(
                text(
                    "INSERT INTO model_defaults (llm_id, reasoning_effort) "
                    "SELECT id, 'high' FROM llms"
                )
            )
            conn.execute(text("DELETE FROM llms WHERE link='org/deleted'"))
            remaining = conn.execute(
                text(
                    "SELECT l.link FROM model_defaults d JOIN llms l ON l.id = d.llm_id "
                    "ORDER BY l.link"
                )
            ).scalars()
            assert list(remaining) == ["org/kept"]
            # The conversation survives its model, as before (SET NULL).
            assert conn.execute(text("SELECT llm_id FROM conversations")).scalar() is None
    finally:
        engine.dispose()

    assert columns["llm_id"]["nullable"] is False
    for name in (
        "reasoning_effort",
        "temperature",
        "top_p",
        "compaction_threshold",
        "web_search_enabled",
        "custom_prompt",
    ):
        assert columns[name]["nullable"] is True, name
    assert str(columns["reasoning_effort"]["type"]) == "VARCHAR(8)"
    assert str(columns["compaction_threshold"]["type"]) == "SMALLINT"
    assert str(columns["web_search_enabled"]["type"]) == "BOOLEAN"
    assert str(columns["custom_prompt"]["type"]) == "TEXT"
    assert foreign_key["referred_table"] == "llms"
    assert foreign_key["options"].get("ondelete") == "CASCADE"


@pytest.mark.integration
@pytest.mark.parametrize("check_for_updates", [True, False])
def test_update_opt_ins_land_off_on_a_populated_database(fresh_cluster, check_for_updates):
    # #563: downloading and installing become two opt-ins. An install updated
    # from 1.1.3 starts with both off whatever automatic updates did before,
    # and its old switch keeps its value as "Check for updates".
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "e2c7a9f4b6d1")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO user_settings (web_search_enabled, auto_update_enabled) "
                    "VALUES (true, :check)"
                ),
                {"check": check_for_updates},
            )
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, is_base, category, "
                    "is_attached_to_kb) VALUES ('Old', 1, 'org/old', 'qwen', true, false, "
                    "'general', false)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO conversations (llm_id, name, web_search_enabled) "
                    "SELECT id, 'Old chat', false FROM llms WHERE link='org/old'"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    command.check(cfg)
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT web_search_enabled, auto_update_enabled, auto_download_updates, "
                    "auto_install_updates FROM user_settings"
                )
            ).one()
            columns = {c["name"]: c for c in inspect(conn).get_columns("user_settings")}
            assert conn.execute(text("SELECT count(*) FROM conversations")).scalar() == 1
    finally:
        engine.dispose()
    assert row == (True, check_for_updates, False, False)
    for name in ("auto_download_updates", "auto_install_updates"):
        assert columns[name]["nullable"] is False, name
        assert str(columns[name]["type"]) == "BOOLEAN", name


@pytest.mark.integration
def test_idle_unload_delay_lands_at_five_minutes_on_a_populated_database(fresh_cluster):
    # #619: an install updated from a version without the setting keeps the
    # five-minute delay it always had; the column is NOT NULL (never is 0).
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "717291e2cad1")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO user_settings (web_search_enabled, auto_update_enabled, "
                    "auto_download_updates) VALUES (true, false, true)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, is_base, category, "
                    "is_attached_to_kb) VALUES ('Old', 1, 'org/old', 'qwen', true, false, "
                    "'general', false)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO conversations (llm_id, name, web_search_enabled) "
                    "SELECT id, 'Old chat', false FROM llms WHERE link='org/old'"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    command.check(cfg)
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT web_search_enabled, auto_update_enabled, auto_download_updates, "
                    "idle_unload_minutes FROM user_settings"
                )
            ).one()
            column = {c["name"]: c for c in inspect(conn).get_columns("user_settings")}[
                "idle_unload_minutes"
            ]
            assert conn.execute(text("SELECT count(*) FROM conversations")).scalar() == 1
            assert conn.execute(text("SELECT count(*) FROM llms")).scalar() == 1
    finally:
        engine.dispose()
    assert row == (True, False, True, 5)
    assert column["nullable"] is False
    assert str(column["type"]) == "SMALLINT"


@pytest.mark.integration
def test_ephemeral_flag_lands_off_on_a_populated_database(fresh_cluster):
    # #428: a conversation that predates ephemeral conversations is a regular
    # one -- kept, listed -- so the column is NOT NULL with a false default.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "c4d9e2a7f318")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, is_base, category, "
                    "is_attached_to_kb) VALUES ('Old', 1, 'org/old', 'qwen', true, false, "
                    "'general', false)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO conversations (llm_id, name, web_search_enabled) "
                    "SELECT id, 'Old chat', false FROM llms WHERE link='org/old'"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    command.check(cfg)
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            assert conn.execute(text("SELECT ephemeral FROM conversations")).scalar() is False
            column = {c["name"]: c for c in inspect(conn).get_columns("conversations")}["ephemeral"]
    finally:
        engine.dispose()
    assert column["nullable"] is False
    assert str(column["type"]) == "BOOLEAN"


@pytest.mark.integration
def test_download_error_code_lands_null_on_a_populated_database(fresh_cluster):
    # #780: a failed download stores a code the interface translates. A job
    # that failed before the column existed has none: the interface shows its
    # generic sentence for it, so the column is nullable and nothing is guessed.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "a6e3f9d2c815")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO download_jobs (remote_model_id, remote_model_link, status, "
                    "error_message, total_bytes, progress, total_time_elapsed, time_left) "
                    "VALUES ('org/old', 'org/old', 'failed', 'disk full', 0, 0, 0, 0)"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    command.check(cfg)
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            row = conn.execute(text("SELECT error_code, error_message FROM download_jobs")).one()
            column = {c["name"]: c for c in inspect(conn).get_columns("download_jobs")}[
                "error_code"
            ]
    finally:
        engine.dispose()
    assert row == (None, "disk full")
    assert column["nullable"] is True


def _messages_columns_and_indexes(url: str) -> tuple[dict, dict]:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            inspector = inspect(conn)
            columns = {c["name"]: c for c in inspector.get_columns("messages")}
            indexes = {i["name"]: i for i in inspector.get_indexes("messages")}
    finally:
        engine.dispose()
    return columns, indexes


@pytest.mark.integration
def test_client_turn_id_lands_null_on_a_populated_database_and_goes_back_down(fresh_cluster):
    # 1.4.0: the client names each turn so a later operation finds it by
    # identity. A message stored before the column existed has no name: the
    # column is nullable and nothing is guessed for the old rows. A name is
    # one turn of its conversation: unique per conversation (the NULLs of the
    # old rows, the answers and the unnamed turns never collide).
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "b2d6f8a4c3e9")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, is_base, category, "
                    "is_attached_to_kb) VALUES ('Old', 1, 'org/old', 'qwen', true, false, "
                    "'general', false)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO conversations (llm_id, name, web_search_enabled) "
                    "SELECT id, 'Old chat', false FROM llms WHERE link='org/old'"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO messages (conversation_id, sender, content, starred) "
                    "SELECT id, 'user', 'Old question', false FROM conversations"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    command.check(cfg)
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            row = conn.execute(text("SELECT content, client_turn_id FROM messages")).one()
    finally:
        engine.dispose()
    assert row == ("Old question", None)
    columns, indexes = _messages_columns_and_indexes(url)
    assert columns["client_turn_id"]["nullable"] is True
    assert str(columns["client_turn_id"]["type"]) == "VARCHAR(36)"
    index = indexes["ix_messages_conversation_id_client_turn_id"]
    assert index["unique"] is True
    assert index["column_names"] == ["conversation_id", "client_turn_id"]

    command.downgrade(cfg, "b2d6f8a4c3e9")

    columns, indexes = _messages_columns_and_indexes(url)
    assert "client_turn_id" not in columns
    assert "ix_messages_conversation_id_client_turn_id" not in indexes
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            assert conn.execute(text("SELECT content FROM messages")).scalar() == "Old question"
    finally:
        engine.dispose()


@pytest.mark.integration
def test_conversation_queue_lands_on_a_populated_database_and_goes_back_down(fresh_cluster):
    # 1.4.0: the messages a user queues behind an answer are mirrored in a
    # table of their own, so a reload or a quit finds them again. Created
    # empty on a database that already holds conversations; its rows go with
    # their conversation (ON DELETE CASCADE, server-side).
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "c5e8a1f3d7b2")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, is_base, category, "
                    "is_attached_to_kb) VALUES ('Old', 1, 'org/old', 'qwen', true, false, "
                    "'general', false)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO conversations (llm_id, name, web_search_enabled) "
                    "SELECT id, 'Old chat', false FROM llms WHERE link='org/old'"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    command.check(cfg)
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            inspector = inspect(conn)
            columns = {c["name"]: c for c in inspector.get_columns("conversation_queue")}
            indexes = {i["name"]: i for i in inspector.get_indexes("conversation_queue")}
            (foreign_key,) = inspector.get_foreign_keys("conversation_queue")
            assert conn.execute(text("SELECT count(*) FROM conversation_queue")).scalar() == 0
        assert str(columns["id"]["type"]) == "VARCHAR(36)"
        assert columns["question"]["nullable"] is False
        assert columns["image_paths"]["nullable"] is True
        assert columns["attachments"]["nullable"] is True
        assert columns["position"]["nullable"] is False
        assert columns["created_at"]["nullable"] is False
        index = indexes["ix_conversation_queue_conversation_id_position"]
        assert index["column_names"] == ["conversation_id", "position"]
        assert foreign_key["referred_table"] == "conversations"
        assert foreign_key["options"]["ondelete"] == "CASCADE"

        # The cascade is the server's: a raw DELETE of the conversation takes
        # its queued messages with it.
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO conversation_queue (id, conversation_id, position) "
                    "SELECT '6f1c2b9e-0d4a-4e7b-8c3f-2a5d9e1b7c40', id, 1 FROM conversations"
                )
            )
            row = conn.execute(text("SELECT question, created_at FROM conversation_queue")).one()
            assert row.question == ""
            assert row.created_at is not None
            conn.execute(text("DELETE FROM conversations"))
            assert conn.execute(text("SELECT count(*) FROM conversation_queue")).scalar() == 0
    finally:
        engine.dispose()

    command.downgrade(cfg, "c5e8a1f3d7b2")

    engine = create_engine(url)
    try:
        assert "conversation_queue" not in set(inspect(engine).get_table_names())
    finally:
        engine.dispose()


@pytest.mark.integration
def test_message_attachments_land_null_on_a_populated_database_and_go_back_down(fresh_cluster):
    # 1.4.0: a user row records what its question carried (its words, its
    # images' and documents' paths) so a regenerate sends the same question
    # again without reading anything back from the displayed text. A message
    # stored before the column existed has none: nothing is guessed.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "e7a3c9d1f5b8")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, is_base, category, "
                    "is_attached_to_kb) VALUES ('Old', 1, 'org/old', 'qwen', true, false, "
                    "'general', false)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO conversations (llm_id, name, web_search_enabled) "
                    "SELECT id, 'Old chat', false FROM llms WHERE link='org/old'"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO messages (conversation_id, sender, content, starred) "
                    "SELECT id, 'user', 'Old question [file_path:/d/a.txt]', false "
                    "FROM conversations"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    command.check(cfg)
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            row = conn.execute(text("SELECT content, attachments FROM messages")).one()
    finally:
        engine.dispose()
    assert row == ("Old question [file_path:/d/a.txt]", None)
    columns, _ = _messages_columns_and_indexes(url)
    assert columns["attachments"]["nullable"] is True
    assert str(columns["attachments"]["type"]) == "JSON"

    command.downgrade(cfg, "e7a3c9d1f5b8")

    columns, _ = _messages_columns_and_indexes(url)
    assert "attachments" not in columns


@pytest.mark.integration
def test_system_notifications_land_on_for_a_populated_database_and_go_back_down(fresh_cluster):
    # 1.4.0: an install updated from a version without the switch announces
    # answers that end out of sight, like a fresh one; the column is NOT NULL.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "f4b8d2a6c1e9")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO user_settings (web_search_enabled, auto_update_enabled, "
                    "auto_download_updates) VALUES (true, false, true)"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    command.check(cfg)
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT web_search_enabled, auto_update_enabled, "
                    "system_notifications_enabled FROM user_settings"
                )
            ).one()
            column = {c["name"]: c for c in inspect(conn).get_columns("user_settings")}[
                "system_notifications_enabled"
            ]
    finally:
        engine.dispose()
    assert row == (True, False, True)
    assert column["nullable"] is False
    assert str(column["type"]) == "BOOLEAN"

    command.downgrade(cfg, "f4b8d2a6c1e9")

    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            columns = {c["name"] for c in inspect(conn).get_columns("user_settings")}
            assert conn.execute(text("SELECT web_search_enabled FROM user_settings")).scalar()
    finally:
        engine.dispose()
    assert "system_notifications_enabled" not in columns


@pytest.mark.integration
def test_the_catalog_refresh_lands_on_for_a_populated_database_and_goes_back_down(fresh_cluster):
    # #403: an install updated from a version without the refresh gets it, and
    # has accepted no catalog yet.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    before = ScriptDirectory.from_config(cfg).get_revision("b6e2d9a4c8f3").down_revision
    command.upgrade(cfg, before)
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO user_settings (web_search_enabled) VALUES (true)"))
            conn.execute(
                text(
                    "INSERT INTO startup_variables (welcome_popup_has_already_displayed, "
                    "models_seeded, offline_mode) VALUES (true, true, false)"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    command.check(cfg)
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            assert conn.execute(
                text("SELECT catalog_refresh_enabled FROM user_settings")
            ).scalars().all() == [True]
            assert conn.execute(
                text("SELECT catalog_sequence FROM startup_variables")
            ).scalars().all() == [0]
    finally:
        engine.dispose()

    command.downgrade(cfg, before)

    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            for table, column in (
                ("user_settings", "catalog_refresh_enabled"),
                ("startup_variables", "catalog_sequence"),
            ):
                assert column not in {c["name"] for c in inspect(conn).get_columns(table)}
            assert conn.execute(text("SELECT web_search_enabled FROM user_settings")).scalar()
    finally:
        engine.dispose()


@pytest.mark.integration
def test_model_updates_land_on_a_populated_database_and_go_back_down(fresh_cluster):
    # #560: a download made before updates existed is an ordinary one, and the
    # job outlives the model it updated.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    before = ScriptDirectory.from_config(cfg).get_revision("c8a4e1f6b2d7").down_revision
    command.upgrade(cfg, before)
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, category, "
                    "is_attached_to_kb) VALUES ('Old', 1, '/models/1', 'qwen', true, "
                    "'general', false)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO download_jobs (remote_model_id, remote_model_link, status, "
                    "total_bytes, progress, total_time_elapsed, time_left) "
                    "VALUES ('org/m', 'org/m', 'completed', 0, 100, 0, 0)"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    command.check(cfg)
    columns = ("update_of_llm_id", "update_keep_old", "update_state", "update_error_code")
    read = text(f"SELECT {', '.join(columns)} FROM download_jobs")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            assert tuple(conn.execute(read).one()) == (None, False, None, None)
            conn.execute(
                text(
                    "UPDATE download_jobs SET update_state = 'moved', "
                    "update_of_llm_id = (SELECT id FROM llms)"
                )
            )
            conn.execute(text("DELETE FROM llms"))
            assert tuple(conn.execute(read).one()) == (None, False, "moved", None)
    finally:
        engine.dispose()

    command.downgrade(cfg, before)
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            left = {c["name"] for c in inspect(conn).get_columns("download_jobs")}
            assert not left & set(columns)
            assert conn.execute(text("SELECT status FROM download_jobs")).scalar() == "completed"
    finally:
        engine.dispose()


@pytest.mark.integration
def test_tool_permissions_land_on_a_populated_database_and_go_back_down(fresh_cluster):
    # #902: an install updated from a version without permissions asks
    # nothing new: the global mode is ``ask`` and no rule is stored (every
    # tool keeps its default, Allow today); an existing conversation follows
    # the global mode (NULL); the rules and approvals tables follow their
    # conversation.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "d8b3f5a7c2e4")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO user_settings (web_search_enabled) VALUES (false)"))
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, is_base, category, "
                    "is_attached_to_kb) VALUES ('Old', 1, 'org/old', 'qwen', true, false, "
                    "'general', false)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO conversations (llm_id, name, web_search_enabled) "
                    "SELECT id, 'Old chat', false FROM llms WHERE link='org/old'"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    command.check(cfg)
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            assert conn.execute(text("SELECT permission_mode FROM user_settings")).scalar() == "ask"
            assert conn.execute(text("SELECT permission_mode FROM conversations")).scalar() is None
            assert conn.execute(text("SELECT count(*) FROM permission_rules")).scalar() == 0
            assert conn.execute(text("SELECT count(*) FROM tool_approvals")).scalar() == 0
            conversation = conn.execute(text("SELECT id FROM conversations")).scalar()
            conn.execute(
                text(
                    "INSERT INTO permission_rules (conversation_id, tool_key, decision) "
                    "VALUES (NULL, 'calculator', 'ask'), (:c, 'calculator', 'allow')"
                ),
                {"c": conversation},
            )
            conn.execute(
                text(
                    "INSERT INTO tool_approvals (id, approval_id, conversation_id, message_id, "
                    "tool_call_id, tool_name, tool_key, status) VALUES "
                    "('r1', 'a1', :c, 'm1', 't1', 'calculator', 'calculator', 'pending')"
                ),
                {"c": conversation},
            )
        # One global rule per key.
        with pytest.raises(Exception):
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO permission_rules (conversation_id, tool_key, decision) "
                        "VALUES (NULL, 'calculator', 'refuse')"
                    )
                )
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM conversations"))
            assert conn.execute(text("SELECT count(*) FROM tool_approvals")).scalar() == 0
            assert conn.execute(text("SELECT count(*) FROM permission_rules")).scalar() == 1
    finally:
        engine.dispose()

    command.downgrade(cfg, "d8b3f5a7c2e4")

    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            columns = {c["name"] for c in inspect(conn).get_columns("user_settings")}
            tables = set(inspect(conn).get_table_names())
    finally:
        engine.dispose()
    assert "permission_mode" not in columns
    assert not {"permission_rules", "tool_approvals"} & tables


@pytest.mark.integration
def test_workdir_ids_land_unique_on_a_populated_database_and_go_back_down(fresh_cluster):
    # Every existing conversation gets a work folder name of its own (its
    # folder is created at the agent's first write); two never share one.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "b9c4e1a7d3f2")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            for name in ("One", "Two"):
                conn.execute(
                    text("INSERT INTO conversations (name, web_search_enabled) VALUES (:n, false)"),
                    {"n": name},
                )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    assert _alembic_version(url) == _head_revision(cfg)
    command.check(cfg)
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            ids = [r[0] for r in conn.execute(text("SELECT workdir_id FROM conversations"))]
        assert len(ids) == 2 and len(set(ids)) == 2
        assert all(uuid.UUID(i) for i in ids)
        with pytest.raises(Exception):
            with engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO conversations (name, web_search_enabled, workdir_id) "
                        "VALUES ('Three', false, :w)"
                    ),
                    {"w": ids[0]},
                )
    finally:
        engine.dispose()

    command.downgrade(cfg, "b9c4e1a7d3f2")

    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            columns = {c["name"] for c in inspect(conn).get_columns("conversations")}
    finally:
        engine.dispose()
    assert "workdir_id" not in columns


@pytest.mark.integration
def test_existing_conversations_stay_free_of_a_folder_and_the_columns_go_back_down(fresh_cluster):
    # A conversation from before folders works in none (#541).
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "d7f1b3e9a5c2")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text("INSERT INTO conversations (name, web_search_enabled) VALUES ('One', false)")
            )
        run_migrations(fresh_cluster)
        assert _alembic_version(url) == _head_revision(cfg)
        with engine.connect() as conn:
            row = conn.execute(text("SELECT folder_path, folder_volume FROM conversations")).one()
        assert tuple(row) == (None, None)
        command.downgrade(cfg, "d7f1b3e9a5c2")
        with engine.connect() as conn:
            columns = {c["name"] for c in inspect(conn).get_columns("conversations")}
    finally:
        engine.dispose()
    assert not columns & {"folder_path", "folder_volume"}


@pytest.mark.integration
def test_the_skills_state_lands_empty_on_a_populated_database_and_goes_back_down(fresh_cluster):
    # No row: every skill is on (#542). The conversations are left alone.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "c8e1f5b3a9d2")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO conversations (name, web_search_enabled, workdir_id) "
                    "VALUES ('One', false, 'w1')"
                )
            )
        run_migrations(fresh_cluster)
        assert _alembic_version(url) == _head_revision(cfg)
        command.check(cfg)
        with engine.begin() as conn:
            assert conn.execute(text("SELECT count(*) FROM skills_state")).scalar() == 0
            conn.execute(text("INSERT INTO skills_state VALUES ('report', false, 'imported')"))
        with pytest.raises(IntegrityError):  # one row a name
            with engine.begin() as conn:
                conn.execute(text("INSERT INTO skills_state VALUES ('report', true, 'added')"))
        command.downgrade(cfg, "c8e1f5b3a9d2")
        with engine.connect() as conn:
            assert "skills_state" not in inspect(conn).get_table_names()
            assert conn.execute(text("SELECT count(*) FROM conversations")).scalar() == 1
    finally:
        engine.dispose()


@pytest.mark.integration
def test_backup_database_writes_a_dump(fresh_cluster):
    # pg_dump (custom format) of the LIVE cluster produces a non-empty snapshot.
    engine = create_engine(fresh_cluster.sqlalchemy_url)
    try:
        Base.metadata.create_all(bind=engine)
    finally:
        engine.dispose()

    dump = backup_database(fresh_cluster.psycopg_url, fresh_cluster.data_dir, label="baseline")

    assert dump.exists() and dump.stat().st_size > 0
    assert dump.parent == backups_dir_for(fresh_cluster.data_dir)


@pytest.mark.unit
def test_dump_target_keeps_the_password_out_of_the_command_line():
    # pg_dump's argv is visible in the process list and echoed by
    # CalledProcessError on failure: the cluster password goes through the
    # environment (PGPASSWORD), never through --dbname.
    conninfo, env = _dump_target("postgresql://postgres:s3cr-_et@127.0.0.1:5433/erudi")
    assert "s3cr-_et" not in conninfo
    assert "dbname=erudi" in conninfo and "host=127.0.0.1" in conninfo and "port=5433" in conninfo
    assert env["PGPASSWORD"] == "s3cr-_et"


@pytest.mark.unit
def test_a_failed_pg_dump_is_described_by_its_stderr(tmp_path):
    """The run captures stderr and used to throw it away, leaving a record
    that said a backup failed and nothing about why. Runs the real pg_dump
    against a port nothing listens on."""
    with pytest.raises(subprocess.CalledProcessError) as excinfo:
        backup_database("postgresql://postgres:s3cret@127.0.0.1:1/erudi", tmp_path, label="x")

    described = describe_dump_failure(excinfo.value)
    assert "pg_dump exited" in described
    assert "no output on stderr" not in described  # the reason, not a shrug
    # ...and nothing of the command line, which carries the connection string.
    assert "s3cret" not in described
    assert "--dbname" not in described


@pytest.mark.unit
def test_describe_dump_failure_survives_a_silent_pg_dump():
    exc = subprocess.CalledProcessError(returncode=2, cmd=["pg_dump", "--dbname", "host=/tmp/x"])
    described = describe_dump_failure(exc)
    assert "pg_dump exited 2" in described
    assert "/tmp/x" not in described


@pytest.mark.integration
def test_a_failed_backup_aborts_the_migration_without_logging_the_command(
    fresh_cluster, monkeypatch, caplog
):
    """The abort is the safety net (never migrate with no snapshot); the record
    of it lands in a file people paste into public issues, so it carries
    pg_dump's reason and not its argv."""
    engine = create_engine(fresh_cluster.sqlalchemy_url)
    try:
        Base.metadata.create_all(bind=engine)  # a pre-Alembic database
    finally:
        engine.dispose()

    failure = subprocess.CalledProcessError(
        returncode=1,
        cmd=["pg_dump", "--dbname", "user=postgres host=/tmp/erudi-pg-secret"],
        stderr="pg_dump: error: connection to server failed: No such file or directory\n",
    )

    def _fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr("src.database.migrations.backup_database", _fail)

    with caplog.at_level(logging.ERROR, logger="erudi"):
        with pytest.raises(subprocess.CalledProcessError):
            run_migrations(fresh_cluster)

    records = [r for r in caplog.records if "Pre-migration backup failed" in r.getMessage()]
    assert records, "the aborted migration left no record"
    text = records[0].getMessage()
    assert "connection to server failed" in text
    assert "/tmp/erudi-pg-secret" not in text
    assert records[0].exc_info is None  # the traceback would repeat the argv


@pytest.mark.unit
def test_pruning_a_snapshot_it_cannot_delete_is_recorded(tmp_path, monkeypatch, caplog):
    """Retention that silently stops retaining fills the user's disk."""
    from pathlib import Path as _Path

    from src.database import backup as backup_module

    for index in range(backup_module.KEEP_BACKUPS + 1):
        (tmp_path / f"erudi-{index}.dump").write_text("x")

    def _refuse(self):
        raise PermissionError("[Errno 13] Permission denied")

    monkeypatch.setattr(_Path, "unlink", _refuse)
    with caplog.at_level(logging.WARNING, logger="erudi"):
        backup_module._prune(tmp_path)

    assert any("stale database snapshot" in r.getMessage() for r in caplog.records)


@pytest.mark.unit
def test_dump_target_socket_form_without_password():
    conninfo, env = _dump_target("postgresql://postgres:@/erudi?host=/tmp/erudi-pg-ab12")
    assert conninfo == "user=postgres dbname=erudi host=/tmp/erudi-pg-ab12"
    assert "PGPASSWORD" not in env


@pytest.mark.unit
def test_alembic_config_survives_a_percent_sign_in_the_url():
    # ConfigParser interpolates '%' in set_main_option values; a percent-encoded
    # password must round-trip unchanged (Alembic documents the %% escape).
    url = "postgresql+psycopg://postgres:a%2Fb@127.0.0.1:1/erudi"
    assert _alembic_config(url).get_main_option("sqlalchemy.url") == url


@pytest.mark.unit
def test_alembic_ini_is_pure_ascii():
    # A packaged app can launch without a UTF-8 locale (macOS Finder sets no LANG),
    # so configparser reads alembic.ini with the ASCII codec. Any non-ASCII byte
    # then crashes the boot-time migration with UnicodeDecodeError (#149). Keep the
    # file pure ASCII (comments included) so it loads under any locale.
    raw = (ROOT_DIR / "alembic.ini").read_bytes()
    try:
        raw.decode("ascii")
    except UnicodeDecodeError as exc:
        pytest.fail(
            f"alembic.ini has a non-ASCII byte at offset {exc.start} "
            f"(0x{raw[exc.start]:02x}); it must stay pure ASCII so it loads under an "
            f"ASCII locale (macOS Finder launch). See #149."
        )


@pytest.mark.unit
def test_the_migration_engine_keeps_no_pool(monkeypatch):
    # run_migrations opens its engine beside the business one at boot: with
    # NullPool each connection closes when released, so it holds at most the
    # one connection the budget counts (MIGRATION_CONNECTIONS) and none after.
    from sqlalchemy.pool import NullPool

    import src.database.migrations as migrations

    recorded = {}

    def fake_create_engine(url, **kwargs):
        recorded.update(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr(migrations, "create_engine", fake_create_engine)
    handle = type("H", (), {"sqlalchemy_url": "postgresql+psycopg://x@h/erudi"})()
    with pytest.raises(RuntimeError, match="stop here"):
        migrations.run_migrations(handle)
    assert recorded.get("poolclass") is NullPool


CATALOG_FACTS_REVISION = "c5e2a8f4b7d1"


@pytest.mark.integration
def test_catalog_facts_column_lands_nullable_and_downgrades_away(fresh_cluster):
    """llms.catalog_facts lands as a nullable JSON column; rows that predate it
    read NULL (no facts, the Update state reads none until the boot reconcile
    and backfill fill them); the downgrade drops it."""
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, f"{CATALOG_FACTS_REVISION}-1")
    engine = create_engine(url)
    try:
        assert "catalog_facts" not in {c["name"] for c in inspect(engine).get_columns("llms")}
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, is_base, category, "
                    "is_attached_to_kb) VALUES ('Old', 1, '/models/1', 'qwen', true, false, "
                    "'general', false)"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    engine = create_engine(url)
    try:
        columns = {c["name"]: c for c in inspect(engine).get_columns("llms")}
        assert columns["catalog_facts"]["nullable"] is True
        with engine.connect() as conn:
            stored = conn.execute(
                text("SELECT catalog_facts FROM llms WHERE link='/models/1'")
            ).scalar()
        assert stored is None
    finally:
        engine.dispose()

    command.downgrade(cfg, f"{CATALOG_FACTS_REVISION}-1")
    engine = create_engine(url)
    try:
        assert "catalog_facts" not in {c["name"] for c in inspect(engine).get_columns("llms")}
    finally:
        engine.dispose()


@pytest.mark.integration
def test_dropping_is_base_and_the_next_reconcile_keep_what_is_the_users(fresh_cluster, monkeypatch):
    # #560: a database seeded with community suggestions, upgraded then reconciled
    # with the bundled catalog, loses those suggestions and the is_base column only.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "d3a7c9e1f4b2-1")
    community = "Mungert/DeepSeek-R1-Distill-Llama-70B-GGUF"
    insert_llm = (
        "INSERT INTO llms (name, local, link, type, quantized, is_base, category, "
        "is_attached_to_kb, model_metadata) VALUES (:name, :local, :link, 'qwen', true, false, "
        "'general', :attached, :metadata) RETURNING id"
    )
    engine = create_engine(url)
    try:
        with engine.begin() as conn:

            def llm(name, local, link, attached=False):
                values = {"name": name, "local": local, "link": link, "attached": attached}
                values["metadata"] = f"Model ID: {community}"
                return conn.execute(text(insert_llm), values).scalar_one()

            llm("Suggestion", 0, community)
            installed = llm("Installed", 1, "/models/7")
            assistant = llm("Assistant", 1, "/models/7", attached=True)
            coming = llm("Coming", 2, "/models/8")
            for model in (installed, assistant):
                conn.execute(
                    text(
                        "INSERT INTO conversations (llm_id, name, web_search_enabled) "
                        "VALUES (:llm, 'Chat', false)"
                    ),
                    {"llm": model},
                )
            conn.execute(
                text("INSERT INTO model_defaults (llm_id) VALUES (:llm)"), {"llm": installed}
            )
            for local_model, status in ((coming, "running"), (None, "failed")):
                conn.execute(
                    text(
                        "INSERT INTO download_jobs (remote_model_id, remote_model_link, "
                        "local_model_id, status, total_bytes, progress, total_time_elapsed, time_left) "
                        "VALUES (:link, :link, :llm, :status, 0, 0, 0, 0)"
                    ),
                    {"link": community, "llm": local_model, "status": status},
                )
    finally:
        engine.dispose()

    # The columns the database had before: later migrations add their own.
    kept: dict = {}

    def users_data():
        queries = (
            "SELECT id, name, local, link, is_attached_to_kb, model_metadata FROM llms "
            "WHERE local <> 0 ORDER BY id",
            "SELECT * FROM conversations ORDER BY id",
            "SELECT * FROM model_defaults ORDER BY llm_id",
            "SELECT * FROM download_jobs ORDER BY id",
        )
        engine = create_engine(url)
        try:
            with engine.connect() as conn:
                read = []
                for query in queries:
                    result = conn.execute(text(query))
                    columns = kept.setdefault(query, list(result.keys()))
                    read.append([tuple(row[c] for c in columns) for row in result.mappings()])
                return read
        finally:
            engine.dispose()

    before = users_data()
    run_migrations(fresh_cluster)
    monkeypatch.setattr(config, "LLM_Engine", CPU_Engine)
    engine = create_engine(url)
    try:
        with Session(engine) as db:
            assert Database_Seeder().reconcile_catalog_from_snapshot(db)["resynced"] is True
            assert db.query(Llm).filter(Llm.link == community).count() == 0
    finally:
        engine.dispose()
    assert users_data() == before

    command.downgrade(cfg, "d3a7c9e1f4b2-1")
    assert users_data() == before
    command.upgrade(cfg, "head")
    assert users_data() == before


@pytest.mark.integration
def test_the_mcp_tables_land_on_a_populated_database_and_go_back_down(fresh_cluster):
    # The conversations stay, a choice goes with its conversation, its server
    # or its tool, and a level holds one switch.
    url = fresh_cluster.sqlalchemy_url
    cfg = _alembic_config(url)
    command.upgrade(cfg, "d3a7c1e9f4b6")
    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO llms (name, local, link, type, quantized, category, "
                    "is_attached_to_kb) VALUES ('m', 1, 'org/m', 't', true, 'general', false)"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO conversations (llm_id, name, workdir_id) "
                    "SELECT id, 'Old chat', 'w1' FROM llms"
                )
            )
    finally:
        engine.dispose()

    run_migrations(fresh_cluster)

    engine = create_engine(url)
    try:
        with engine.begin() as conn:
            chat = conn.execute(text("SELECT id FROM conversations")).scalar()
            server = conn.execute(
                text(
                    "INSERT INTO mcp_servers (name, kind) VALUES ('GitHub', 'online') RETURNING id"
                )
            ).scalar()
            tool = conn.execute(
                text(
                    "INSERT INTO mcp_tools (server_id, name, input_schema) "
                    "VALUES (:s, 'get_issue', '{}') RETURNING id"
                ),
                {"s": server},
            ).scalar()
            row = conn.execute(text("SELECT enabled, discovered, env_names FROM mcp_servers")).one()
            assert tuple(row) == (True, False, [])
            assert conn.execute(text("SELECT enabled, changed FROM mcp_tools")).one() == (
                False,
                False,
            )
            choice = text(
                "INSERT INTO conversation_mcp_choices (conversation_id, server_id, tool_id, enabled) "
                "VALUES (:c, :s, :t, true)"
            )
            for tool_id in (None, tool):
                conn.execute(choice, {"c": chat, "s": server, "t": tool_id})
        for refused in (
            (choice, {"c": chat, "s": server, "t": None}),
            (choice, {"c": chat, "s": server, "t": tool}),
            (text("INSERT INTO mcp_servers (name, kind) VALUES ('GITHUB', 'local')"), {}),
        ):
            with pytest.raises(IntegrityError), engine.begin() as conn:
                conn.execute(*refused)
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM mcp_tools"))
            count = text("SELECT count(*) FROM conversation_mcp_choices")
            assert conn.execute(count).scalar() == 1
            conn.execute(text("DELETE FROM mcp_servers"))
            assert conn.execute(count).scalar() == 0
    finally:
        engine.dispose()

    command.downgrade(cfg, "d3a7c1e9f4b6")
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            tables = set(inspect(conn).get_table_names())
            assert conn.execute(text("SELECT name FROM conversations")).scalar() == "Old chat"
    finally:
        engine.dispose()
    assert not {"mcp_servers", "mcp_tools", "conversation_mcp_choices"} & tables
