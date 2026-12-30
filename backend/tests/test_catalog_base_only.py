"""The catalog holds the foundation publishers' models only (#560).

A community quant or fine-tune is found through the Hugging Face search, so the
build asks the Hub for none, the bundled snapshots carry none, and a database
seeded with some loses those suggestions at the next start, installed models
and what hangs off them untouched.
"""

import json
import types

import pytest

from src.core import config
from src.database.catalog_snapshot import load_catalog_snapshot, snapshot_path
from src.database.seed import Database_Seeder, Model_Seeder
from src.engines.cpu_engine import CPU_Engine
from src.entities.Conversation import Conversation
from src.entities.Llm import Llm

# A community repository an earlier catalog listed.
COMMUNITY = "Mungert/DeepSeek-R1-Distill-Llama-70B-GGUF"


@pytest.mark.unit
def test_the_build_only_lists_the_repositories_of_the_foundation_publishers(monkeypatch):
    asked = []

    def list_models(**kwargs):
        asked.append(kwargs)
        return []

    monkeypatch.setattr(config, "LLM_Engine", CPU_Engine)
    api = types.SimpleNamespace(list_models=list_models)
    Database_Seeder().build_fresh_catalog(Model_Seeder(db=None, hf_api=api))

    publishers = {org for org, _family in Database_Seeder.FOUNDATION_ORGS}
    assert asked
    assert {kwargs.get("author") for kwargs in asked} == publishers


@pytest.mark.unit
@pytest.mark.parametrize("tag", ["mlx", "gguf"])
def test_every_bundled_row_is_a_foundation_model(tag):
    # A foundation model's row carries the facts of its base repository; a
    # community row never did.
    rows = json.loads(snapshot_path(tag).read_text(encoding="utf-8"))
    assert rows
    assert [r["link"] for r in rows if not r.get("catalog_facts")] == []


@pytest.mark.integration
def test_a_start_removes_the_community_suggestions_and_nothing_of_the_users(
    test_db_session, monkeypatch
):
    monkeypatch.setattr(config, "LLM_Engine", CPU_Engine)
    db = test_db_session

    def llm(name, local, link, **columns):
        row = Llm(name=name, local=local, link=link, type="qwen", quantized=True, **columns)
        db.add(row)
        db.flush()
        return row

    llm("Suggestion", 0, COMMUNITY)
    installed = llm("Installed", 1, "/models/7", model_metadata=f"Model ID: {COMMUNITY}")
    assistant = llm("Assistant", 1, "/models/7", is_attached_to_kb=True)
    coming = llm("Coming", 2, "/models/8", model_metadata=f"Model ID: {COMMUNITY}")
    chats = [Conversation(llm_id=row.id, name=row.name) for row in (installed, assistant)]
    db.add_all(chats)
    db.commit()
    kept = {row.id: (row.name, row.local, row.link) for row in (installed, assistant, coming)}

    result = Database_Seeder().reconcile_catalog_from_snapshot(db)

    assert result["resynced"] is True
    remote = {row.link for row in db.query(Llm).filter(Llm.local == 0)}
    assert remote == {row["link"] for row in load_catalog_snapshot("gguf")}
    assert COMMUNITY not in remote
    mine = {row.id: (row.name, row.local, row.link) for row in db.query(Llm).filter(Llm.local != 0)}
    assert mine == kept
    assert [chat.llm_id for chat in db.query(Conversation).order_by(Conversation.id)] == [
        installed.id,
        assistant.id,
    ]
