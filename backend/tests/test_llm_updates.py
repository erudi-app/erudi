"""The Update state on ``GET /erudi/llms/local`` and the startup backfill of
installed rows' catalog facts (``src.domains.llms.updates``)."""

import json

from fastapi import status

from src.domains.llms.updates import (
    backfill_local_catalog_facts,
    model_id_of,
    moe_from_local_artifact,
)
from src.entities.HardwareProfile import HardwareProfile
from src.entities.Llm import Llm


def _profile(total_memory_gb):
    """A CPU computer: half its RAM is usable, so 32 GB recommends up to ~24B."""
    return HardwareProfile(
        backend_type="cpu",
        cpu_model="Test CPU",
        total_memory_gb=total_memory_gb,
        available_memory_gb=total_memory_gb / 2,
        disk_total_gb=512.0,
        disk_available_gb=256.0,
        global_inference_score=40.0,
        global_inference_label="Medium",
        cpu_score=50.0,
        memory_score=60.0,
        architecture="x86_64",
        system_platform="Linux",
    )


def _catalog(repo, link, *, moe=False, size=4.0, artifact=None):
    return Llm(
        name=repo.split("/")[1],
        local=0,
        type="qwen",
        link=link,
        is_base=True,
        param_size=size,
        artifact_size_bytes=artifact,
        model_metadata=f"Model ID: {repo}",
        catalog_facts={
            "base_repo": repo,
            "moe": moe,
            "params_total_b": size,
            "release_date": "2026-02-01T00:00:00+00:00",
            "downloads": 100,
        },
    )


def _installed(repo, link, facts=None, **extra):
    return Llm(
        name=repo.split("/")[1],
        local=1,
        type="qwen",
        link=link,
        param_size=4.0,
        model_metadata=f"Model ID: {repo}\nSource Repo: someone/{repo.split('/')[1]}-GGUF",
        catalog_facts=facts,
        **extra,
    )


def _local_by_id(client):
    response = client.get("/erudi/llms/local")
    assert response.status_code == status.HTTP_200_OK
    return {row["id"]: row for row in response.json()}


def test_local_rows_carry_their_update_state(client, test_db_session):
    db = test_db_session
    db.add(_profile(32.0))
    newer = _catalog("Qwen/Qwen3.5-4B", "unsloth/Qwen3.5-4B-GGUF", artifact=3_000_000_000)
    own = _catalog("Qwen/Qwen3-4B", "unsloth/Qwen3-4B-GGUF")
    db.add_all([newer, own])
    db.flush()
    old = _installed("Qwen/Qwen3-4B", "/models/1", {"base_repo": "Qwen/Qwen3-4B", "moe": False})
    # Downloaded before the facts existed: the catalog row of its base lends them.
    legacy = _installed("Qwen/Qwen3-4B", "/models/3")
    community = _installed("mlx-community/Qwen3-4B-4bit", "/models/4")
    assistant = _installed(
        "Qwen/Qwen3-4B",
        "/models/5",
        {"base_repo": "Qwen/Qwen3-4B", "moe": False},
        is_attached_to_kb=True,
    )
    db.add_all([old, legacy, community, assistant])
    db.commit()

    rows = _local_by_id(client)

    target = {
        "llm_id": newer.id,
        "name": "Qwen3.5-4B",
        "base_repo": "Qwen/Qwen3.5-4B",
        "release_date": "2026-02-01T00:00:00+00:00",
        "artifact_size_bytes": 3_000_000_000,
        "params_b": 4.0,
    }
    assert rows[old.id]["update"] == {"state": "available", "target": target}
    assert rows[legacy.id]["update"] == {"state": "available", "target": target}
    assert rows[community.id]["update"] == {"state": "none", "target": None}
    assert rows[assistant.id]["update"] == {"state": "none", "target": None}
    assert rows[old.id]["catalog_facts"] == {"base_repo": "Qwen/Qwen3-4B", "moe": False}


def test_a_newer_release_already_installed_is_not_offered(client, test_db_session, tmp_path):
    db = test_db_session
    db.add(_profile(32.0))
    db.add_all(
        [
            _catalog("Qwen/Qwen3.5-4B", "unsloth/Qwen3.5-4B-GGUF", artifact=3_000_000_000),
            _catalog("Qwen/Qwen3-4B", "unsloth/Qwen3-4B-GGUF"),
        ]
    )
    old = _installed("Qwen/Qwen3-4B", "/models/1", {"base_repo": "Qwen/Qwen3-4B", "moe": False})
    weights = tmp_path / "2"
    weights.mkdir()
    latest = _installed(
        "Qwen/Qwen3.5-4B", str(weights), {"base_repo": "Qwen/Qwen3.5-4B", "moe": False}
    )
    db.add_all([old, latest])
    db.commit()

    rows = _local_by_id(client)

    assert rows[old.id]["update"] == {"state": "none", "target": None}
    assert rows[latest.id]["update"] == {"state": "up_to_date", "target": None}

    # Its folder removed by hand: the row is there, the model is not.
    weights.rmdir()
    assert _local_by_id(client)[old.id]["update"]["state"] == "available"


def test_a_newer_release_too_big_for_this_computer_reads_no_fit(client, test_db_session):
    db = test_db_session
    db.add(_profile(8.0))  # recommends up to ~4B
    db.add(_catalog("Qwen/Qwen3.5-9B", "q/9", size=9.0, artifact=6_500_000_000))
    old = _installed("Qwen/Qwen3-8B", "/models/1", {"base_repo": "Qwen/Qwen3-8B", "moe": False})
    db.add(old)
    db.commit()

    assert _local_by_id(client)[old.id]["update"] == {"state": "no_fit", "target": None}


def test_without_a_hardware_profile_nothing_is_judged(client, test_db_session):
    db = test_db_session
    db.add(_catalog("Qwen/Qwen3.5-9B", "q/9", size=9.0))
    old = _installed("Qwen/Qwen3-8B", "/models/1", {"base_repo": "Qwen/Qwen3-8B", "moe": False})
    db.add(old)
    db.commit()

    assert _local_by_id(client)[old.id]["update"]["state"] == "none"


def test_backfill_completes_installed_rows(test_db_session, tmp_path):
    db = test_db_session
    db.add(_catalog("Qwen/Qwen3-4B", "unsloth/Qwen3-4B-GGUF"))
    legacy = _installed("Qwen/Qwen3-4B", str(tmp_path / "missing"))
    mlx_dir = tmp_path / "moe"
    mlx_dir.mkdir()
    (mlx_dir / "config.json").write_text(json.dumps({"num_experts": 128}), encoding="utf-8")
    dropped = _installed("Qwen/Qwen3-30B-A3B", str(mlx_dir))
    community = _installed("mlx-community/Qwen3-4B-4bit", str(mlx_dir))
    unreadable = _installed("Qwen/Qwen2-7B", str(tmp_path / "missing"))
    # A gated base behind a GGUF quant: copied facts without an architecture.
    gated = _installed(
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
        str(mlx_dir),
        {"base_repo": "Qwen/Qwen3-30B-A3B-Instruct-2507", "moe": None},
    )
    # Weights gone, but the name states experts.
    named = _installed("Qwen/Qwen3-235B-A22B", str(tmp_path / "missing"))
    db.add_all([legacy, dropped, community, unreadable, gated, named])
    db.commit()

    assert backfill_local_catalog_facts(db) == 4

    assert legacy.catalog_facts["base_repo"] == "Qwen/Qwen3-4B"
    assert legacy.catalog_facts["moe"] is False
    assert legacy.catalog_facts["release_date"] == "2026-02-01T00:00:00+00:00"
    assert dropped.catalog_facts == {"base_repo": "Qwen/Qwen3-30B-A3B", "moe": True}
    assert community.catalog_facts is None
    # Unknown, and marked as read by this reader: not read again at each start.
    assert unreadable.catalog_facts == {"base_repo": "Qwen/Qwen2-7B", "architecture_read_by": 1}
    assert gated.catalog_facts["moe"] is True
    assert named.catalog_facts == {"base_repo": "Qwen/Qwen3-235B-A22B", "moe": True}
    # Every row it could complete is complete: a second boot writes nothing.
    assert backfill_local_catalog_facts(db) == 0


def test_a_failing_update_rule_leaves_the_list_served(client, test_db_session, monkeypatch):
    from src.domains.llms import updates

    row = _installed("Qwen/Qwen3-4B", "/models/1", {"base_repo": "Qwen/Qwen3-4B", "moe": False})
    test_db_session.add(row)
    test_db_session.commit()

    def broken(*_args):
        raise TypeError("unexpected facts")

    monkeypatch.setattr(updates, "compute_updates", broken)
    assert _local_by_id(client)[row.id]["update"] == {"state": "none", "target": None}


def test_moe_from_local_artifact_reads_a_gguf_header(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.engines import gguf_header

    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"")
    (tmp_path / "mmproj-model-f16.gguf").write_bytes(b"")
    read = []

    def fake_read_header(path):
        read.append(path.name)
        return SimpleNamespace(
            fields={"general.architecture": "qwen3moe", "qwen3moe.expert_count": 128}
        )

    monkeypatch.setattr(gguf_header, "read_header", fake_read_header)
    assert moe_from_local_artifact(tmp_path) is True
    assert read == ["model-Q4_K_M.gguf"]
    assert moe_from_local_artifact(tmp_path / "absent") is None


def test_model_id_of_reads_the_metadata_line():
    row = Llm(
        name="x", local=1, type="qwen", model_metadata="Author: a\nModel ID:  Qwen/Qwen3-4B \n"
    )
    assert model_id_of(row) == "Qwen/Qwen3-4B"
    assert model_id_of(Llm(name="x", local=1, type="qwen")) is None


def _gguf_header(monkeypatch, fields_by_name):
    from types import SimpleNamespace

    from src.engines import gguf_header

    read = []

    def fake_read_header(path):
        read.append(path.name)
        return SimpleNamespace(fields=fields_by_name[path.name])

    monkeypatch.setattr(gguf_header, "read_header", fake_read_header)
    return read


def test_a_split_gguf_is_read_from_its_first_part(tmp_path, monkeypatch):
    sub = tmp_path / "UD-Q4_K_M"
    sub.mkdir()
    for part in (3, 1, 2):
        (sub / f"M-UD-Q4_K_M-0000{part}-of-00003.gguf").write_bytes(b"")
    first = "M-UD-Q4_K_M-00001-of-00003.gguf"
    later = {"split.no": 1}  # a later part carries the split keys only
    read = _gguf_header(
        monkeypatch,
        {
            first: {"general.architecture": "qwen3moe", "qwen3moe.expert_count": 128},
            "M-UD-Q4_K_M-00002-of-00003.gguf": later,
            "M-UD-Q4_K_M-00003-of-00003.gguf": later,
        },
    )
    assert moe_from_local_artifact(tmp_path) is True
    assert read == [first]


def test_a_header_without_an_architecture_is_unknown(tmp_path, monkeypatch):
    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"")
    _gguf_header(monkeypatch, {"model-Q4_K_M.gguf": {"split.no": 1}})
    assert moe_from_local_artifact(tmp_path) is None


def test_weights_that_contradict_the_name_leave_the_architecture_unknown(
    test_db_session, tmp_path, monkeypatch
):
    (tmp_path / "model-Q4_K_M.gguf").write_bytes(b"")
    _gguf_header(monkeypatch, {"model-Q4_K_M.gguf": {"general.architecture": "qwen3"}})
    row = _installed("Qwen/Qwen3-30B-A3B", str(tmp_path))
    test_db_session.add(row)
    test_db_session.commit()

    assert backfill_local_catalog_facts(test_db_session) == 0
    assert row.catalog_facts.get("moe") is None


def test_a_failed_backfill_query_leaves_the_session_usable(test_db_session, monkeypatch):
    from sqlalchemy import text

    from src.domains.llms import updates

    db = test_db_session
    db.add(_installed("Qwen/Qwen3-4B", "/models/1"))
    db.commit()

    def broken(_db):
        _db.execute(text("SELECT * FROM no_such_table"))

    monkeypatch.setattr(updates, "_catalog_candidates", broken)
    assert backfill_local_catalog_facts(db) == 0
    # The next startup step reads on the same session.
    assert db.query(HardwareProfile).count() == 0


def test_a_backfill_that_does_nothing_logs_nothing(test_db_session, caplog):
    import logging

    with caplog.at_level(logging.INFO):
        assert backfill_local_catalog_facts(test_db_session) == 0
    assert "Catalog facts backfill" not in caplog.text


def test_a_by_link_download_of_a_catalog_quant_carries_its_facts(
    client, test_db_session, tmp_path, monkeypatch
):
    from src.core import config
    from src.domains.llms import endpoints as llm_endpoints

    monkeypatch.setattr(config, "LLM_DIR", tmp_path)
    monkeypatch.setattr(llm_endpoints, "_run_download_task", lambda *args: None)
    catalog = _catalog("Qwen/Qwen3-4B", "unsloth/Qwen3-4B-GGUF")
    test_db_session.add(catalog)
    test_db_session.commit()

    response = client.post(
        "/erudi/llms/download/huggingface", json={"link": "unsloth/Qwen3-4B-GGUF"}
    )

    assert response.status_code == status.HTTP_200_OK
    placeholder = test_db_session.query(Llm).filter(Llm.local == 2).one()
    assert placeholder.catalog_facts == catalog.catalog_facts


def test_an_installed_multimodal_model_keeps_image_input(client, test_db_session):
    db = test_db_session
    db.add(_profile(32.0))
    text_only = _catalog("Qwen/Qwen3.5-4B", "q/4")
    text_only.catalog_facts = {**text_only.catalog_facts, "multimodal": False}
    db.add(text_only)
    seen = _installed(
        "Qwen/Qwen3-4B",
        "/models/1",
        {"base_repo": "Qwen/Qwen3-4B", "moe": False, "multimodal": True},
    )
    db.add(seen)
    db.commit()

    assert _local_by_id(client)[seen.id]["update"]["state"] == "no_fit"


def test_the_degradation_is_logged_once(client, test_db_session, monkeypatch, caplog):
    import logging

    from src.domains.llms import updates

    test_db_session.add(_installed("Qwen/Qwen3-4B", "/models/1", {"base_repo": "Qwen/Qwen3-4B"}))
    test_db_session.commit()
    monkeypatch.setattr(updates, "_degradation_logged", False)

    def broken(*_args):
        raise TypeError("unexpected facts")

    monkeypatch.setattr(updates, "compute_updates", broken)
    with caplog.at_level(logging.WARNING):
        _local_by_id(client)
        _local_by_id(client)
    assert caplog.text.count("Update states unavailable") == 1
