"""The catalog kept in the data folder, and which one the app starts on.

The cache is what a signed publication was, verified again at every read; the newest of the
cached and the bundled catalog wins. Anything wrong with the cache leaves the bundled one.
"""

import json
import logging
import time

import pytest
from sqlalchemy import delete, event, insert, select, text, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from src.core import catalog_trust as trust
from src.core import config
from src.database import catalog_store as store
from src.database.seed import Database_Seeder
from src.entities.Llm import Llm
from src.entities.StartupVariables import StartupVariables
from tests._catalog_signer import Signer, row

T0 = 1_790_000_000
BUNDLED = row("org/Bundled-GGUF")
CACHED = row("org/Cached-GGUF")


class _Engine:
    FORMAT_TAG = "gguf"


@pytest.fixture
def signer(monkeypatch, tmp_path):
    signer = Signer()
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", (signer.public,))
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "ROOT_DIR", tmp_path / "app")
    monkeypatch.setattr(config, "LLM_Engine", _Engine)
    (tmp_path / "data").mkdir()
    bundle(tmp_path, T0)
    return signer


def bundle(tmp_path, sequence, rows=(BUNDLED,)):
    folder = tmp_path / "app" / "src" / "database"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "catalog_snapshot_gguf.json").write_text(json.dumps(list(rows)), encoding="utf-8")
    version = folder / "catalog_snapshot_version.json"
    if sequence is None:
        version.unlink(missing_ok=True)
    else:
        at = {"sequence": sequence, "generated_at": trust.generated_at(sequence)}
        version.write_text(json.dumps(at), encoding="utf-8")


def cache(signer, sequence, rows=(CACHED,), **changes):
    files = signer.publish(sequence, list(rows), **changes)
    payload = files[trust.payload_name(sequence)]
    store.save(files[trust.MANIFEST_NAME], trust.payload_name(sequence), payload)
    return files


def warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.unit
class TestWhichCatalog:
    def test_a_newer_cached_catalog_is_the_one_in_use(self, signer):
        cache(signer, T0 + 1)
        cached = store.cached_catalog("gguf")
        assert [r["link"] for r in cached.rows] == ["org/Cached-GGUF"]
        assert cached.sequence == store.sequence_in_use("gguf") == T0 + 1

    @pytest.mark.parametrize("bundled", [T0 + 1, T0 + 2])
    def test_an_app_that_ships_a_newer_or_the_same_catalog_wins(self, signer, tmp_path, bundled):
        cache(signer, T0 + 1)
        bundle(tmp_path, bundled)
        assert store.cached_catalog("gguf") is None
        assert store.sequence_in_use("gguf") == bundled

    def test_a_bundled_catalog_without_a_version_is_older_than_any(self, signer, tmp_path):
        bundle(tmp_path, None)
        assert store.sequence_in_use("gguf") == 0
        cache(signer, T0)
        assert store.sequence_in_use("gguf") == T0

    def test_each_engine_gets_its_own_format(self, signer):
        cache(signer, T0 + 1, mlx=[row("mlx-community/Cached-4bit")])
        assert [r["link"] for r in store.cached_catalog("mlx").rows] == [
            "mlx-community/Cached-4bit"
        ]

    def test_no_cache_says_nothing(self, signer, caplog):
        assert store.cached_catalog("gguf") is None
        assert warnings(caplog) == []

    def test_a_computer_clock_set_back_keeps_the_catalog_it_had(self, signer):
        # Seen from a clock set back by a month, a catalog of today is a month ahead.
        ahead = int(time.time()) + 30 * 86400
        cache(signer, ahead)
        assert store.sequence_in_use("gguf") == ahead

    def test_without_a_committed_key_the_cache_is_not_even_read(self, signer, monkeypatch, caplog):
        cache(signer, T0 + 1)
        monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", ())
        assert store.cached_catalog("gguf") is None
        assert warnings(caplog) == []
        assert (store.cache_dir() / trust.MANIFEST_NAME).exists()


def _cut(path):
    path.write_bytes(path.read_bytes()[:-20])


@pytest.mark.unit
class TestABrokenCache:
    @pytest.mark.parametrize(
        "damage",
        [
            lambda d: _cut(d / trust.MANIFEST_NAME),
            lambda d: (d / trust.MANIFEST_NAME).write_bytes(b""),
            lambda d: _cut(d / trust.payload_name(T0 + 1)),
            lambda d: (d / trust.payload_name(T0 + 1)).unlink(),
        ],
        ids=["manifest-cut", "manifest-empty", "payload-cut", "payload-missing"],
    )
    def test_it_leaves_the_bundled_catalog_and_says_so_once(self, signer, caplog, damage):
        cache(signer, T0 + 1)
        damage(store.cache_dir())
        assert store.sequence_in_use("gguf") == T0
        assert store.sequence_in_use("gguf") == T0
        (said,) = warnings(caplog)
        assert said.startswith("The saved model catalog is not used") and said.isascii()

    def test_one_signed_by_a_key_no_longer_trusted_is_dropped(self, signer, monkeypatch):
        cache(signer, T0 + 1)
        monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", (Signer().public,))
        assert store.cached_catalog("gguf") is None
        assert list(store.cache_dir().iterdir()) == []

    def test_one_for_a_newer_app_is_dropped(self, signer):
        # The user went back to an older Erudi.
        cache(signer, T0 + 1, schema=2, min_app_schema=2)
        assert store.cached_catalog("gguf") is None

    def test_one_with_no_base_model_is_dropped(self, signer):
        cache(signer, T0 + 1, rows=[row("org/Community-GGUF", is_base=False)])
        assert store.cached_catalog("gguf") is None


@pytest.mark.unit
class TestSaving:
    def test_only_the_last_catalog_is_kept(self, signer):
        cache(signer, T0 + 1)
        (store.cache_dir() / ".catalog-9.json.gz.part").write_bytes(b"cut")
        cache(signer, T0 + 2)
        assert sorted(p.name for p in store.cache_dir().iterdir()) == [
            f"catalog-{T0 + 2}.json.gz",
            "catalog-manifest.signed",
        ]

    @pytest.mark.parametrize("cut_at", [1, 2])
    def test_a_write_that_fails_leaves_the_previous_catalog(self, signer, monkeypatch, cut_at):
        cache(signer, T0 + 1)
        calls = []
        replace = store.os.replace

        def full_disk(source, target):
            calls.append(target)
            if len(calls) == cut_at:
                raise OSError(28, "No space left on device")
            replace(source, target)

        with monkeypatch.context() as disk:
            disk.setattr(store.os, "replace", full_disk)
            with pytest.raises(OSError):
                cache(signer, T0 + 2)
        assert store.sequence_in_use("gguf") == T0 + 1

    def test_every_byte_is_on_the_disk_before_a_file_takes_its_name(self, signer, monkeypatch):
        calls = []
        fsync, replace = store.os.fsync, store.os.replace
        monkeypatch.setattr(store.os, "fsync", lambda fd: (calls.append("sync"), fsync(fd)))
        monkeypatch.setattr(
            store.os, "replace", lambda a, b: (calls.append(store.Path(b).name), replace(a, b))
        )
        cache(signer, T0 + 1)
        assert calls == ["sync", trust.payload_name(T0 + 1), "sync", trust.MANIFEST_NAME]


@pytest.mark.integration
class TestAtBoot:
    def _links(self, db):
        db.expire_all()
        return {m.link for m in db.query(Llm).filter(Llm.local == 0)}

    @pytest.fixture
    def db(self, test_db_session):
        test_db_session.query(Llm).delete()
        test_db_session.query(StartupVariables).delete()
        test_db_session.add(StartupVariables())
        test_db_session.commit()
        return test_db_session

    def test_the_catalog_is_the_cached_one_when_it_is_newer(self, signer, db):
        cache(signer, T0 + 1)
        assert Database_Seeder().reconcile_catalog_from_snapshot(db)["resynced"]
        assert self._links(db) == {"org/Cached-GGUF"}
        assert db.query(StartupVariables).one().catalog_sequence == T0 + 1

    def test_the_highest_sequence_survives_a_lost_cache(self, signer, db):
        cache(signer, T0 + 5)
        Database_Seeder().reconcile_catalog_from_snapshot(db)
        store.discard()
        Database_Seeder().reconcile_catalog_from_snapshot(db)
        assert self._links(db) == {"org/Bundled-GGUF"}
        assert db.query(StartupVariables).one().catalog_sequence == T0 + 5

    def test_a_cached_catalog_the_database_refuses_never_stops_the_start(self, signer, db, caplog):
        # Authentic, of the right types, and still impossible to store: PostgreSQL has no NUL
        # in a text. Applied again at every start, it would lock the user out of the app.
        cache(signer, T0 + 1, rows=[row("org/Bad-GGUF", model_metadata="a\x00b")])
        assert Database_Seeder().reconcile_catalog_from_snapshot(db)["resynced"]
        assert self._links(db) == {"org/Bundled-GGUF"}
        assert store.cached_catalog("gguf") is None
        (said,) = warnings(caplog)
        assert "could not be applied" in said

    def test_an_older_catalog_put_in_the_data_folder_is_not_applied(self, signer, db, caplog):
        db.query(StartupVariables).one().catalog_sequence = T0 + 9
        db.commit()
        cache(signer, T0 + 1)
        Database_Seeder().reconcile_catalog_from_snapshot(db)
        assert self._links(db) == {"org/Bundled-GGUF"}
        (said,) = warnings(caplog)
        assert "older" in said
        assert store.sequence_in_use("gguf") == T0

    def test_an_older_app_starts_on_its_own_catalog(self, signer, db, caplog):
        # Installed over a newer one: what it ships with is below the floor, and is all it has.
        # The floor stays, so the next check brings the published one back.
        db.query(StartupVariables).one().catalog_sequence = T0 + 9
        db.commit()
        Database_Seeder().reconcile_catalog_from_snapshot(db)
        assert self._links(db) == {"org/Bundled-GGUF"}
        assert db.query(StartupVariables).one().catalog_sequence == T0 + 9
        assert warnings(caplog) == []

    def test_after_an_app_update_the_catalog_it_replaced_is_no_warning(
        self, signer, db, tmp_path, caplog
    ):
        cache(signer, T0 + 1)
        bundle(tmp_path, T0 + 9)
        for _start in range(2):
            Database_Seeder().reconcile_catalog_from_snapshot(db)
        assert self._links(db) == {"org/Bundled-GGUF"}
        assert warnings(caplog) == []

    def test_a_row_cannot_become_an_installed_model_while_it_is_replaced(
        self, signer, test_db_engine
    ):
        # Read as a suggestion, then deleted: switched to installed in between, a model of the
        # user's would go with it. The other write waits for the end instead.
        gone = Llm.name == "Switched in between"
        refused = []
        with test_db_engine.connect() as other, test_db_engine.connect() as mine:
            other.execute(
                insert(Llm).values(name="Switched in between", link="org/Gone", local=0, type="x")
            )
            other.commit()
            whole = mine.begin()
            db = Session(bind=mine, autoflush=False, join_transaction_mode="create_savepoint")

            @event.listens_for(db, "before_flush")
            def between_the_read_and_the_write(*_):
                other.execute(text("SET LOCAL lock_timeout = '200ms'"))
                try:
                    other.execute(update(Llm).where(gone).values(local=1))
                    refused.append(False)
                except OperationalError:
                    refused.append(True)
                other.rollback()

            try:
                Database_Seeder().reconcile_catalog_from_snapshot(db)
            finally:
                db.close()
                whole.rollback()
                other.execute(delete(Llm).where(gone))
                other.commit()
        assert refused and refused[0]

    def test_the_files_are_written_before_the_start_up_row_is_held(self, signer, db):
        # A disk that takes seconds must not hold the welcome dialog, which writes that row.
        stamped = []
        Database_Seeder().apply_catalog(
            db,
            store.Catalog([BUNDLED], T0 + 3),
            before_commit=lambda: stamped.append(
                db.scalar(select(StartupVariables.catalog_sequence))
            ),
        )
        assert stamped == [0]
        assert db.query(StartupVariables).one().catalog_sequence == T0 + 3
