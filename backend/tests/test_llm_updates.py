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
    latest = _installed(
        "Qwen/Qwen3.5-4B", "/models/2", {"base_repo": "Qwen/Qwen3.5-4B", "moe": False}
    )
    # Downloaded before the facts existed: the catalog row of its base lends them.
    legacy = _installed("Qwen/Qwen3-4B", "/models/3")
    community = _installed("mlx-community/Qwen3-4B-4bit", "/models/4")
    assistant = _installed(
        "Qwen/Qwen3-4B",
        "/models/5",
        {"base_repo": "Qwen/Qwen3-4B", "moe": False},
        is_attached_to_kb=True,
    )
    db.add_all([old, latest, legacy, community, assistant])
    db.commit()

    rows = _local_by_id(client)

    target = {
        "llm_id": newer.id,
        "name": "Qwen3.5-4B",
        "base_repo": "Qwen/Qwen3.5-4B",
        "release_date": "2026-02-01T00:00:00+00:00",
        "artifact_size_bytes": 3_000_000_000,
        "params_b": 4.0,
        "installed_llm_id": latest.id,
    }
    assert rows[old.id]["update"] == {"state": "available", "target": target}
    assert rows[legacy.id]["update"] == {"state": "available", "target": target}
    assert rows[latest.id]["update"] == {"state": "up_to_date", "target": None}
    assert rows[community.id]["update"] == {"state": "none", "target": None}
    assert rows[assistant.id]["update"] == {"state": "none", "target": None}
    assert rows[old.id]["catalog_facts"] == {"base_repo": "Qwen/Qwen3-4B", "moe": False}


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
    (mlx_dir / "config.json").write_text(json.dumps({"num_experts": 128}))
    dropped = _installed("Qwen/Qwen3-30B-A3B", str(mlx_dir))
    community = _installed("mlx-community/Qwen3-4B-4bit", str(mlx_dir))
    unreadable = _installed("Qwen/Qwen2-7B", str(tmp_path / "missing"))
    # A gated base behind a GGUF quant: copied facts without an architecture.
    gated = _installed(
        "Qwen/Qwen3-30B-A3B-Instruct-2507", str(mlx_dir), {"base_repo": "x", "moe": None}
    )
    # Weights gone, but the name states experts.
    named = _installed("Qwen/Qwen3-235B-A22B", str(tmp_path / "missing"))
    db.add_all([legacy, dropped, community, unreadable, gated, named])
    db.commit()

    assert backfill_local_catalog_facts(db) == 4

    assert legacy.catalog_facts["base_repo"] == "Qwen/Qwen3-4B"
    assert legacy.catalog_facts["downloads"] == 100
    assert dropped.catalog_facts == {"base_repo": "Qwen/Qwen3-30B-A3B", "moe": True}
    assert community.catalog_facts is None
    assert unreadable.catalog_facts is None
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
