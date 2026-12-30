"""Zero-network catalog reconcile from the bundled snapshot (#131, #163).

The live-HF background resync is gone: at every boot the catalog is reconciled
from the snapshot that ships with the app, with the same in-place semantics as
the old resync (#123) — match by link, stable ids, downloaded (local=1) and
in-progress (local=2) rows never touched. The boot needs zero network; a newer
published catalog is saved by the refresh (test_catalog_refresh.py). Runs against the real
pgserver test cluster (savepoint rollback per test).
"""

import asyncio

import pytest

from src.core import config
from src.database import catalog_snapshot as snap_mod
from src.database import seed as seed_mod
from src.database.seed import Database_Seeder
from src.entities.Llm import Llm
from src.entities.StartupVariables import StartupVariables

pytestmark = pytest.mark.integration


class _Eng:
    FORMAT_TAG = "gguf"


def _entry(link, name=None, is_base=True, **overrides):
    """Fabricate a snapshot entry the way catalog_snapshot.llm_to_dict writes them."""
    entry = {
        "name": name or link.split("/")[-1],
        "link": link,
        "type": "qwen",
        "quantized": True,
        "model_metadata": None,
        "param_size": 1.0,
        "supports_tools": None,
        "is_base": is_base,
        "category": "general",
    }
    entry.update(overrides)
    return entry


def _llm(**kw):
    kw.setdefault("type", "x")
    kw.setdefault("quantized", False)
    kw.setdefault("param_size", 1.0)
    kw.setdefault("is_base", False)
    return Llm(**kw)


def _use_snapshot(monkeypatch, entries):
    """Serve `entries` through the exact loader the reconcile path uses."""
    monkeypatch.setattr(config, "LLM_Engine", _Eng)
    monkeypatch.setattr(snap_mod, "load_catalog_snapshot", lambda tag: entries)


def _stub_side_steps(monkeypatch):
    """Keep the unrelated startup steps cheap + DB-only (mirrors test_model_catalog)."""

    class _NoCleanup:
        def __init__(self, *a, **k):
            pass

        def cleanup_all_unfinished_jobs(self):
            return {}

    class _NoHw:
        def __init__(self, *a, **k):
            pass

        def initialize_if_needed(self):
            return False

    monkeypatch.setattr(seed_mod, "Job_Cleanup_Service", _NoCleanup)
    monkeypatch.setattr(seed_mod, "Hardware_Initializer", _NoHw)


class TestReconcileCatalogFromSnapshot:
    """reconcile_catalog_from_snapshot applies the bundled snapshot to local=0."""

    def test_empty_catalog_inserts_all_snapshot_entries(self, test_db_session, monkeypatch):
        db = test_db_session
        _use_snapshot(
            monkeypatch,
            [
                _entry("org/base-GGUF", is_base=True),
                _entry("org/derived-GGUF", is_base=False),
            ],
        )

        res = Database_Seeder().reconcile_catalog_from_snapshot(db)

        assert res["resynced"] is True
        assert res["base_models_added"] == 2  # 2 inserted
        assert res["derived_models_added"] == 0  # 0 updated
        rows = {r.link: r for r in db.query(Llm).filter(Llm.local == 0).all()}
        assert set(rows) == {"org/base-GGUF", "org/derived-GGUF"}
        assert rows["org/base-GGUF"].is_base is True
        assert rows["org/derived-GGUF"].is_base is False

    def test_changed_entry_updates_in_place_same_pk(self, test_db_session, monkeypatch):
        db = test_db_session
        db.add(_llm(name="Old Name", local=0, link="org/base-GGUF", param_size=1.0))
        db.commit()
        old_id = db.query(Llm).filter(Llm.link == "org/base-GGUF").one().id

        _use_snapshot(monkeypatch, [_entry("org/base-GGUF", name="New Name", param_size=1.5)])
        Database_Seeder().reconcile_catalog_from_snapshot(db)

        row = db.query(Llm).filter(Llm.link == "org/base-GGUF").one()
        assert row.id == old_id  # in-place update → pk preserved
        assert row.name == "New Name"
        assert row.param_size == 1.5

    def test_gated_row_disappears_once_snapshot_drops_it(self, test_db_session, monkeypatch):
        # A local=0 row the snapshot no longer lists is deleted. The resolver
        # used to pick google/gemma-2b-it (gated: manual) as the GGUF quant of
        # its own base, so shipped snapshots carried it. Once a refreshed
        # snapshot no longer lists it, the boot reconcile must drop the catalog
        # row -- and only that one: the row the snapshot still lists stays, and
        # a user's installed copy of the same model (local=1) is theirs.
        db = test_db_session
        db.add_all(
            [
                _llm(name="Gemma 2B Instruct", local=0, link="google/gemma-2b-it", is_base=True),
                _llm(name="Gemma 2B Instruct", local=1, link="/data/models/gemma-2b-it"),
                _llm(name="Qwen", local=0, link="org/base-GGUF"),
            ]
        )
        db.commit()

        _use_snapshot(monkeypatch, [_entry("org/base-GGUF")])
        Database_Seeder().reconcile_catalog_from_snapshot(db)

        rows = {r.link: r.local for r in db.query(Llm).all()}
        assert "google/gemma-2b-it" not in rows
        assert rows == {"/data/models/gemma-2b-it": 1, "org/base-GGUF": 0}

    def test_downloaded_and_in_progress_rows_never_touched(self, test_db_session, monkeypatch):
        db = test_db_session
        db.add_all(
            [
                _llm(name="Mine", local=1, link="/data/models/9"),
                _llm(name="WIP", local=2, link="repo/wip-GGUF"),
            ]
        )
        db.commit()

        _use_snapshot(monkeypatch, [_entry("org/base-GGUF")])
        Database_Seeder().reconcile_catalog_from_snapshot(db)

        rows = {r.link: r.local for r in db.query(Llm).all()}
        assert rows["/data/models/9"] == 1  # local=1 untouched
        assert rows["repo/wip-GGUF"] == 2  # local=2 untouched
        assert rows["org/base-GGUF"] == 0

    def test_supports_tools_survives_reconcile_update(self, test_db_session, monkeypatch):
        db = test_db_session
        db.add(_llm(name="Base", local=0, link="org/base-GGUF", supports_tools=True))
        db.commit()

        # Snapshot carries supports_tools=None — the post-download detection must
        # not be clobbered (excluded from the reconciled fields).
        _use_snapshot(monkeypatch, [_entry("org/base-GGUF", name="Refreshed")])
        Database_Seeder().reconcile_catalog_from_snapshot(db)

        row = db.query(Llm).filter(Llm.link == "org/base-GGUF").one()
        assert row.supports_tools is True
        assert row.name == "Refreshed"  # but mutable fields did refresh

    def test_no_snapshot_is_a_noop(self, test_db_session, monkeypatch):
        db = test_db_session
        db.add(_llm(name="Keep Me", local=0, link="keep/me-GGUF"))
        db.commit()

        _use_snapshot(monkeypatch, [])
        res = Database_Seeder().reconcile_catalog_from_snapshot(db)

        assert res == {"resynced": False}
        assert db.query(Llm).filter(Llm.link == "keep/me-GGUF").count() == 1

    def test_offline_mode_flag_cleared_on_successful_reconcile(self, test_db_session, monkeypatch):
        """An install whose FIRST boot fell back to the minimal offline JSON
        (offline_mode=True) must stop reporting offline once a boot applies the
        FULL bundled snapshot — the snapshot is not the JSON fallback."""
        db = test_db_session
        db.add(StartupVariables(offline_mode=True))
        db.commit()

        _use_snapshot(monkeypatch, [_entry("org/base-GGUF")])
        res = Database_Seeder().reconcile_catalog_from_snapshot(db)

        assert res["resynced"] is True
        sv = db.query(StartupVariables).first()
        assert sv.offline_mode is False  # cleared with the other stamps

    def test_reconcile_makes_zero_network_calls(self, test_db_session, monkeypatch):
        """ZERO NETWORK guarantee: the reconcile path must never construct an HF
        client nor probe connectivity."""
        db = test_db_session

        def _no_network(*a, **k):
            raise AssertionError("HF client must never be constructed on the reconcile path")

        # Nothing on the reconcile path may reach the network: neither an HF
        # client nor a bare requests call (the connectivity probe that used to
        # live in seed.py is gone -- #109/#166).
        import requests

        monkeypatch.setattr(requests, "head", _no_network)
        monkeypatch.setattr(requests, "get", _no_network)
        monkeypatch.setattr(config, "get_hf_api", _no_network)

        _use_snapshot(monkeypatch, [_entry("org/base-GGUF")])
        res = Database_Seeder().reconcile_catalog_from_snapshot(db)
        assert res["resynced"] is True


class TestCategoryReconcileFromSnapshot:
    """#192 (regression of #184): booting against an UNCLASSIFIED snapshot (a
    pre-#122 artifact — no ``category`` key, or an explicit null) must never
    collapse the DB's classified categories to "general". Snapshots that DO
    carry real categories still propagate them, and brand-new unclassified
    entries still land on the default bucket."""

    def test_entry_without_category_key_keeps_existing_category(self, test_db_session, monkeypatch):
        # An explicit null reads the same (``dict_to_llm`` uses ``entry.get``).
        db = test_db_session
        db.add(_llm(name="Coder", local=0, link="org/coder-GGUF", category="code"))
        db.commit()

        entry = _entry("org/coder-GGUF", name="Coder refreshed")
        del entry["category"]  # shape of the bundled #192 snapshots
        _use_snapshot(monkeypatch, [entry])
        Database_Seeder().reconcile_catalog_from_snapshot(db)

        row = db.query(Llm).filter(Llm.link == "org/coder-GGUF").one()
        assert row.category == "code"  # classification survives the boot
        assert row.name == "Coder refreshed"  # other mutable fields did refresh

    def test_fresh_generation_hints_propagate_in_place(self, test_db_session, monkeypatch):
        """#388: a snapshot entry carrying hints refreshes the row's hints."""
        db = test_db_session
        db.add(_llm(name="Q", local=0, link="org/q-GGUF", generation_hints=None))
        db.commit()
        hints = {
            "base_repo": "org/q",
            "generation_config": {"temperature": 0.6},
            "supports_thinking": False,
            "context_length": 8192,
            "captured_at": "d",
        }

        _use_snapshot(monkeypatch, [_entry("org/q-GGUF", generation_hints=hints)])
        Database_Seeder().reconcile_catalog_from_snapshot(db)

        row = db.query(Llm).filter(Llm.link == "org/q-GGUF").one()
        assert row.generation_hints == hints

    def test_entry_without_generation_hints_keeps_existing_hints(
        self, test_db_session, monkeypatch
    ):
        """#388, same shape as #192: an old snapshot (no key, or null) must never
        wipe the hints a row already carries -- otherwise the first boot on a
        stale snapshot would reset every model to the fallback sampling."""
        db = test_db_session
        hints = {
            "base_repo": "org/q",
            "generation_config": {"temperature": 0.6},
            "supports_thinking": False,
            "context_length": 8192,
            "captured_at": "d",
        }
        db.add(_llm(name="Q", local=0, link="org/q-GGUF", generation_hints=hints))
        db.commit()

        entry = _entry("org/q-GGUF")
        entry.pop("generation_hints", None)
        _use_snapshot(monkeypatch, [entry])
        Database_Seeder().reconcile_catalog_from_snapshot(db)
        assert db.query(Llm).filter(Llm.link == "org/q-GGUF").one().generation_hints == hints

        _use_snapshot(monkeypatch, [_entry("org/q-GGUF", generation_hints=None)])
        Database_Seeder().reconcile_catalog_from_snapshot(db)
        assert db.query(Llm).filter(Llm.link == "org/q-GGUF").one().generation_hints == hints

    def test_fresh_artifact_size_propagates_in_place(self, test_db_session, monkeypatch):
        db = test_db_session
        db.add(_llm(name="Q", local=0, link="org/q-GGUF", artifact_size_bytes=None))
        db.commit()

        _use_snapshot(monkeypatch, [_entry("org/q-GGUF", artifact_size_bytes=3_090_000_000)])
        Database_Seeder().reconcile_catalog_from_snapshot(db)

        row = db.query(Llm).filter(Llm.link == "org/q-GGUF").one()
        assert row.artifact_size_bytes == 3_090_000_000

    def test_entry_without_artifact_size_keeps_existing_size(self, test_db_session, monkeypatch):
        """Same #192 rule: a snapshot that predates the column (no key, or null)
        means "unknown", never "clear" -- a known size survives the boot."""
        db = test_db_session
        db.add(_llm(name="Q", local=0, link="org/q-GGUF", artifact_size_bytes=3_090_000_000))
        db.commit()

        entry = _entry("org/q-GGUF")
        entry.pop("artifact_size_bytes", None)
        _use_snapshot(monkeypatch, [entry])
        Database_Seeder().reconcile_catalog_from_snapshot(db)
        row = db.query(Llm).filter(Llm.link == "org/q-GGUF").one()
        assert row.artifact_size_bytes == 3_090_000_000

        _use_snapshot(monkeypatch, [_entry("org/q-GGUF", artifact_size_bytes=None)])
        Database_Seeder().reconcile_catalog_from_snapshot(db)
        row = db.query(Llm).filter(Llm.link == "org/q-GGUF").one()
        assert row.artifact_size_bytes == 3_090_000_000

    def test_catalog_facts_propagate_and_survive_an_entry_without_them(
        self, test_db_session, monkeypatch
    ):
        """Same #192 rule for the catalog facts: a fresh entry's facts replace
        the row's, an entry built before them (no key, or null) keeps them."""
        db = test_db_session
        db.add(_llm(name="Q", local=0, link="org/q-GGUF"))
        db.commit()
        facts = {"base_repo": "Qwen/Qwen3-4B", "family": "Qwen", "moe": False}

        _use_snapshot(monkeypatch, [_entry("org/q-GGUF", catalog_facts=facts)])
        Database_Seeder().reconcile_catalog_from_snapshot(db)
        assert db.query(Llm).filter(Llm.link == "org/q-GGUF").one().catalog_facts == facts

        _use_snapshot(monkeypatch, [_entry("org/q-GGUF", catalog_facts=None)])
        Database_Seeder().reconcile_catalog_from_snapshot(db)
        assert db.query(Llm).filter(Llm.link == "org/q-GGUF").one().catalog_facts == facts

        # A build that could not read the config keeps the known architecture.
        unread = {**facts, "moe": None, "downloads": 7}
        _use_snapshot(monkeypatch, [_entry("org/q-GGUF", catalog_facts=unread)])
        Database_Seeder().reconcile_catalog_from_snapshot(db)
        stored = db.query(Llm).filter(Llm.link == "org/q-GGUF").one().catalog_facts
        assert stored == {**facts, "downloads": 7}

    def test_classified_entry_updates_category(self, test_db_session, monkeypatch):
        # A release whose snapshot reclassifies a model must still propagate it.
        db = test_db_session
        db.add(_llm(name="Model", local=0, link="org/model-GGUF", category="general"))
        db.commit()

        _use_snapshot(monkeypatch, [_entry("org/model-GGUF", category="reasoning")])
        Database_Seeder().reconcile_catalog_from_snapshot(db)

        row = db.query(Llm).filter(Llm.link == "org/model-GGUF").one()
        assert row.category == "reasoning"

    def test_new_entry_without_category_inserts_as_general(self, test_db_session, monkeypatch):
        # Coalescing to the default bucket is an INSERT-only behavior.
        db = test_db_session

        entry = _entry("org/new-GGUF")
        del entry["category"]
        _use_snapshot(monkeypatch, [entry])
        Database_Seeder().reconcile_catalog_from_snapshot(db)

        row = db.query(Llm).filter(Llm.link == "org/new-GGUF").one()
        assert row.category == "general"

    def test_first_boot_seed_from_unclassified_snapshot_lands_on_general(
        self, test_db_session, monkeypatch
    ):
        """First boot seeds via a raw add_all of dict_to_llm rows (no reconcile):
        an unclassified entry (category=None) must still satisfy the NOT NULL
        column on the REAL cluster, landing on the "general" default."""
        db = test_db_session

        entry = _entry("org/first-GGUF")
        del entry["category"]
        _use_snapshot(monkeypatch, [entry])

        n = seed_mod.Model_Seeder(db=db, hf_api=None).seed_from_snapshot()

        assert n == 1
        row = db.query(Llm).filter(Llm.link == "org/first-GGUF").one()
        assert row.category == "general"


class TestPopulateStartupData:
    """populate_startup_data reconciles from the snapshot at every boot — no
    background-refresh flag, StartupVariables stamped on success."""

    def test_no_background_refresh_key_and_stamps_last_seeded_at(
        self, test_db_session, monkeypatch
    ):
        db = test_db_session
        _use_snapshot(monkeypatch, [_entry("org/base-GGUF")])
        _stub_side_steps(monkeypatch)

        res = asyncio.run(Database_Seeder().populate_startup_data(db=db))

        assert "needs_background_refresh" not in res
        assert res["base_models_added"] == 1
        assert res["models_seeded"] is True
        sv = db.query(StartupVariables).first()
        assert sv is not None
        assert sv.models_seeded is True
        assert sv.last_seeded_at is not None  # stamped by the reconcile

    def test_empty_catalog_no_snapshot_falls_back_to_initial_seed(
        self, test_db_session, monkeypatch
    ):
        db = test_db_session
        _use_snapshot(monkeypatch, [])

        class _CountingSeeder:
            def __init__(self, *a, **k):
                pass

            def seed_initial_catalog(self):
                return 7

        monkeypatch.setattr(seed_mod, "Model_Seeder", _CountingSeeder)
        _stub_side_steps(monkeypatch)

        res = asyncio.run(Database_Seeder().populate_startup_data(db=db))

        assert "needs_background_refresh" not in res
        assert res["base_models_added"] == 7  # minimal offline fallback used
