"""The skills' routes, and the turns that carry them (#542), on the app."""

import os
import shutil
import zipfile

import pytest

from src.agents.kb_mode import plan_turn
from src.domains.conversations.services import ConversationService
from src.entities.SkillState import SkillState
from src.skills import library
from src.utils import trash

pytestmark = pytest.mark.integration

SKILL = "---\nname: monthly-report\ndescription: Write the monthly report.\n---\nDo it.\n"


@pytest.fixture(autouse=True)
def trashed(tmp_path):
    shutil.rmtree(library.skills_folder(), ignore_errors=True)
    bin_ = tmp_path / "trash"
    bin_.mkdir()
    trash.set_trash_override(lambda path: os.replace(path, bin_ / path.name))
    yield bin_
    trash.set_trash_override(None)
    shutil.rmtree(library.skills_folder(), ignore_errors=True)


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "from" / "monthly-report"
    (folder / "scripts").mkdir(parents=True)
    (folder / "SKILL.md").write_text(SKILL)
    (folder / "scripts" / "run.sh").write_text("echo hi")
    return folder


def _import(client, path, **kw):
    return client.post("/erudi/skills/import", json={"path": str(path), **kw})


def _list(client):
    return {item["name"]: item for item in client.get("/erudi/skills/").json()["items"]}


def test_a_first_list_has_the_built_in_skill(client):
    (item,) = client.get("/erudi/skills/").json()["items"]
    assert (item["name"], item["origin"], item["enabled"]) == ("skill-creator", "built_in", True)
    assert item["description"] and item["problem"] is None


def test_an_imported_folder_then_a_zip_that_replaces_it(client, source, tmp_path, trashed):
    made = _import(client, source)
    assert made.status_code == 201
    assert made.json() == {
        "name": "monthly-report",
        "description": "Write the monthly report.",
        "origin": "imported",
        "enabled": True,
        "problem": None,
        "files": 2,
        "scripts": 1,
    }
    assert _list(client)["monthly-report"] == made.json()

    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("x/SKILL.md", SKILL.replace("Do it", "Better"))
    clash = _import(client, tmp_path / "a.zip")
    assert clash.status_code == 409
    assert clash.json()["error"]["detail"] == {
        "reason": "already_installed",
        "name": "monthly-report",
    }
    assert _import(client, tmp_path / "a.zip", replace=True).status_code == 201
    assert "Better" in (library.skills_folder() / "monthly-report" / "SKILL.md").read_text()
    assert (trashed / "monthly-report").is_dir()


def test_an_import_asks_before_it_stands_for_the_built_in_skill(client, tmp_path):
    folder = tmp_path / "mine"
    folder.mkdir()
    (folder / "SKILL.md").write_text(SKILL.replace("monthly-report", "skill-creator"))
    asked = _import(client, folder)
    assert asked.status_code == 409
    assert asked.json()["error"]["detail"] == {"reason": "built_in", "name": "skill-creator"}
    assert _list(client)["skill-creator"]["origin"] == "built_in"
    assert _import(client, folder, replace=True).json()["origin"] == "imported"


def test_a_skill_past_the_cap_is_replaced_and_deleted(client, source, monkeypatch):
    _import(client, source)
    monkeypatch.setattr(library, "MAX_SKILLS", 0)
    assert "monthly-report" not in _list(client)
    assert _import(client, source, replace=True).status_code == 201
    off = client.patch("/erudi/skills/monthly-report", json={"enabled": False})
    assert off.json()["enabled"] is False


def test_a_refused_import_says_why_without_the_path(client, tmp_path):
    (tmp_path / "secret-name").mkdir()
    refused = _import(client, tmp_path / "secret-name")
    assert refused.status_code == 422
    assert refused.json()["error"]["detail"] == {"reason": "no_skill_md"}
    assert "secret-name" not in refused.text
    assert _import(client, "relative/path").json()["error"]["detail"] == {"reason": "unreadable"}


def test_switching_off_and_deleting(client, source, trashed, test_db_session):
    _import(client, source)
    off = client.patch("/erudi/skills/monthly-report", json={"enabled": False})
    assert off.json()["enabled"] is False and off.json()["origin"] == "imported"
    assert _list(client)["monthly-report"]["enabled"] is False
    # Imported again, it is wanted.
    _import(client, source, replace=True)
    assert _list(client)["monthly-report"]["enabled"] is True

    shutil.rmtree(trashed / "monthly-report")
    assert client.delete("/erudi/skills/monthly-report").status_code == 204
    assert list(_list(client)) == ["skill-creator"]
    assert (trashed / "monthly-report").is_dir()
    assert test_db_session.query(SkillState).count() == 0
    assert client.delete("/erudi/skills/monthly-report").status_code == 404
    assert client.patch("/erudi/skills/nope", json={"enabled": True}).status_code == 404


def test_the_built_in_skill_is_switched_off_never_deleted(client):
    assert client.delete("/erudi/skills/skill-creator").status_code == 404
    client.patch("/erudi/skills/skill-creator", json={"enabled": False})
    item = _list(client)["skill-creator"]
    assert (item["enabled"], item["origin"]) == (False, "built_in")


def test_a_folder_that_is_no_skill_is_listed_with_its_reason(client):
    (library.skills_folder() / "empty").mkdir(parents=True)
    assert _list(client)["empty"]["problem"] == "no_skill_md"
    assert client.delete("/erudi/skills/empty").status_code == 204


def test_the_folder_is_made_to_be_opened(client):
    path = client.post("/erudi/skills/folder").json()["path"]
    assert path == str(library.skills_folder()) and os.path.isdir(path)


# ------------------------------------------------------------ the turns


@pytest.fixture
def tool_llm(test_db_session, mock_llm):
    mock_llm.supports_tools = mock_llm.supports_tools_wire = True
    test_db_session.commit()
    return mock_llm


def _plan(test_db_session, client, llm, **body):
    created = client.post("/erudi/conversations/", json={"llm_id": llm.id, **body}).json()
    service = ConversationService(test_db_session, None)
    row = service.conversation_repo.get_conversation_by_id(created["id"])
    shell = service._shell_turn_of(row, llm, vision=False)
    plan = plan_turn(
        llm,
        question="q",
        retrieve=list,
        shell=shell,
        skills_section=service._skills_section_of(shell),
        memory_section=service._memory_section_of(row.id, shell),
    )
    return shell, plan.system_prompt


def test_every_conversation_has_the_skills_the_ephemeral_ones_too(
    client, test_db_session, tool_llm, source
):
    _import(client, source)
    for body in ({}, {"ephemeral": True}):
        shell, prompt = _plan(test_db_session, client, tool_llm, **body)
        assert "- monthly-report: Write the monthly report." in prompt
        assert [f.name for f in shell.skills.folders()] == [
            "skills/skill-creator",
            "skills/monthly-report",
        ]
        # The memory's section stays the last: it changes more often.
        if not body:
            assert prompt.index("- monthly-report") < prompt.index("Memory:")


def test_a_skill_that_is_off_is_nowhere(client, test_db_session, tool_llm, source):
    _import(client, source)
    client.patch("/erudi/skills/monthly-report", json={"enabled": False})
    shell, prompt = _plan(test_db_session, client, tool_llm)
    assert "monthly-report" not in prompt
    assert [f.name for f in shell.skills.folders()] == ["skills/skill-creator"]


def test_a_model_without_tools_reads_no_list(client, test_db_session, mock_llm, source):
    _import(client, source)
    assert "monthly-report" not in _plan(test_db_session, client, mock_llm)[1]
