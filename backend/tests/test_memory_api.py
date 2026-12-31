"""The memory's routes, switches and prompt section (#578), on the app."""

import os
import shutil

import pytest

from src.agents.kb_mode import plan_turn
from src.domains.conversations.services import ConversationService
from src.launcher.runtime_paths import home_dir
from src.memory import files
from src.memory.access import global_folder, notes_folder
from src.memory.shelf import MEMORY_CONVERSATION, MEMORY_GLOBAL
from src.utils import trash

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def trashed(tmp_path):
    shutil.rmtree(global_folder(), ignore_errors=True)
    bin_ = tmp_path / "trash"
    bin_.mkdir()
    trash.set_trash_override(lambda path: os.replace(path, bin_ / path.name))
    yield bin_
    trash.set_trash_override(None)
    shutil.rmtree(global_folder(), ignore_errors=True)


@pytest.fixture
def conversation(client, mock_llm):
    return client.post("/erudi/conversations/", json={"llm_id": mock_llm.id}).json()


@pytest.fixture
def tool_llm(test_db_session, mock_llm):
    mock_llm.supports_tools = mock_llm.supports_tools_wire = True
    test_db_session.commit()
    return mock_llm


def _row(test_db_session, conversation):
    return ConversationService(test_db_session, None).conversation_repo.get_conversation_by_id(
        conversation["id"]
    )


def _notes(test_db_session, conversation):
    return notes_folder(_row(test_db_session, conversation).workdir_id)


def test_the_list_is_paged_and_searched(client):
    for i in range(7):
        files.add(global_folder(), f"Memory {i}", "Éclair" if i == 3 else "x")

    first = client.get("/erudi/memory/").json()
    assert (first["total"], first["page"], len(first["items"])) == (7, 1, 5)
    assert set(first["items"][0]) == {"id", "title", "updated_at"}
    # A page past the last one (memories forgotten meanwhile) is the last one.
    last = client.get("/erudi/memory/", params={"page": 9}).json()
    assert (last["page"], len(last["items"])) == (2, 2)
    (found,) = client.get("/erudi/memory/", params={"search": "eclair"}).json()["items"]
    assert found["title"] == "Memory 3"
    # How many there are at all: what "Forget everything" would take.
    asked = client.get("/erudi/memory/", params={"search": "eclair"}).json()
    assert (asked["total"], asked["everything"]) == (1, 7)


def test_nothing_kept_is_an_empty_page_and_makes_no_folder(client, conversation):
    for params in ({}, {"conversation_id": conversation["id"]}):
        body = client.get("/erudi/memory/", params=params).json()
        assert body == {"items": [], "total": 0, "everything": 0, "page": 1, "page_size": 5}
    assert not global_folder().exists()


def test_a_conversations_notes_are_its_own(client, conversation, test_db_session):
    mine = files.add(_notes(test_db_session, conversation), "Mine", "d")
    files.add(global_folder(), "Global", "d")
    ask = {"conversation_id": conversation["id"]}

    assert [m["title"] for m in client.get("/erudi/memory/", params=ask).json()["items"]] == [
        "Mine"
    ]
    assert client.get(f"/erudi/memory/{mine}").status_code == 404
    assert client.get(f"/erudi/memory/{mine}", params=ask).json()["detail"] == "d"
    assert client.delete("/erudi/memory/", params=ask).json() == {"forgotten": 1, "left": 0}
    assert client.get("/erudi/memory/").json()["total"] == 1


def test_an_unknown_or_an_ephemeral_conversation_has_no_notes(client, mock_llm):
    assert client.get("/erudi/memory/", params={"conversation_id": 999999}).status_code == 404
    left = client.post(
        "/erudi/conversations/", json={"llm_id": mock_llm.id, "ephemeral": True}
    ).json()
    answer = client.get("/erudi/memory/", params={"conversation_id": left["id"]})
    assert answer.status_code == 409


def test_an_edit_is_saved_unless_the_file_changed_meanwhile(client):
    memory_id = files.add(global_folder(), "One", "first")
    seen = client.get(f"/erudi/memory/{memory_id}").json()
    edit = {"title": "Two", "detail": "second", "revision": seen["revision"]}

    saved = client.put(f"/erudi/memory/{memory_id}", json=edit)
    assert saved.status_code == 200 and saved.json()["title"] == "Two"

    # The same edit again starts from a version that is gone.
    stale = client.put(f"/erudi/memory/{memory_id}", json={**edit, "title": "Three"})
    assert stale.status_code == 409
    assert stale.json()["error"]["detail"]["reason"] == "changed"
    assert client.get(f"/erudi/memory/{memory_id}").json()["title"] == "Two"
    edit["revision"] = saved.json()["revision"]
    assert client.put(f"/erudi/memory/{memory_id}", json={**edit, "title": " "}).status_code == 422


@pytest.mark.parametrize("memory_id", ["%2e%2e%2fsecret", "..%5csecret", "nothere"])
def test_an_id_reaches_no_other_file(client, memory_id):
    (home_dir()).mkdir(exist_ok=True)
    secret = home_dir() / "secret.md"
    secret.write_text("SECRET")
    try:
        files.add(global_folder(), "One", "first")
        body = {"title": "x", "detail": "x", "revision": "x"}
        for answer in (
            client.get(f"/erudi/memory/{memory_id}"),
            client.put(f"/erudi/memory/{memory_id}", json=body),
            client.delete(f"/erudi/memory/{memory_id}"),
        ):
            assert answer.status_code in (404, 405), answer.text
            assert "SECRET" not in answer.text
        assert secret.read_text() == "SECRET"
    finally:
        secret.unlink()


def test_forgetting_goes_to_the_trash_and_says_when_it_cannot(client, trashed, monkeypatch):
    memory_id = files.add(global_folder(), "One", "first")
    trash.set_trash_override(lambda path: (_ for _ in ()).throw(OSError("in use")))
    refused = client.delete(f"/erudi/memory/{memory_id}")
    assert (refused.status_code, refused.json()["error"]["detail"]["reason"]) == (409, "in_use")
    trash.set_trash_override(lambda path: os.replace(path, trashed / path.name))
    assert client.delete(f"/erudi/memory/{memory_id}").status_code == 204
    assert (trashed / f"{memory_id}.md").exists()


@pytest.mark.parametrize(
    "data, shown",
    [(b"Big\n" + b"x" * files.MAX_FILE_BYTES, ""), (b"Caf\xe9\nd\xe9tail", "d\ufffdtail")],
    ids=["too-large", "not-utf-8"],
)
def test_a_file_the_app_cannot_write_back_is_read_only(client, data, shown):
    global_folder().mkdir(parents=True)
    path = global_folder() / "mine.md"
    path.write_bytes(data)
    seen = client.get("/erudi/memory/mine").json()
    assert (seen["editable"], seen["detail"]) == (False, shown)
    body = {"title": "x", "detail": "x", "revision": seen["revision"]}
    answer = client.put("/erudi/memory/mine", json=body)
    assert (answer.status_code, answer.json()["error"]["detail"]["reason"]) == (409, "not_editable")
    assert path.read_bytes() == data


def test_no_log_line_holds_a_title_a_detail_a_search_or_a_file_name(client, caplog):
    global_folder().mkdir(parents=True)
    (global_folder() / "Private name.md").write_text("Private title\nPrivate detail\n")
    seen = client.get("/erudi/memory/Private name").json()
    client.get("/erudi/memory/", params={"search": "Private"})
    edit = {"title": "Private 2", "detail": "Private 3", "revision": seen["revision"]}
    client.put("/erudi/memory/Private name", json=edit)
    client.put("/erudi/memory/Private name", json=edit)  # changed since
    trash.set_trash_override(lambda path: (_ for _ in ()).throw(OSError(f"in use: {path}")))
    client.delete("/erudi/memory/Private name")
    client.get("/erudi/memory/Private missing")
    client.delete("/erudi/memory/")
    text = "\n".join(caplog.handler.format(r) for r in caplog.records)
    assert "/erudi/memory/" in text
    assert "Private" not in text


def test_the_folder_is_made_when_the_user_opens_it(client):
    assert client.post("/erudi/memory/folder").json() == {"path": str(global_folder())}
    assert global_folder().is_dir()


def test_the_folder_of_the_notes_is_the_conversations(client, conversation, test_db_session):
    folder = _notes(test_db_session, conversation)
    ask = {"conversation_id": conversation["id"]}
    # Nothing noted: no work folder is made for a look.
    assert client.post("/erudi/memory/folder", params=ask).status_code == 404
    files.add(folder, "Note", "d")
    assert client.post("/erudi/memory/folder", params=ask).json() == {"path": str(folder)}
    shutil.rmtree(folder.parent)


# ------------------------------------------------------------ the switches and the prompt


def test_the_switches_are_on_and_can_be_turned_off(client, conversation):
    assert client.get("/erudi/user_settings/").json()["agent_memory_enabled"] is True
    body = client.put("/erudi/user_settings/", json={"agent_memory_enabled": False}).json()
    assert body["agent_memory_enabled"] is False
    assert conversation["global_memory_enabled"] is True
    path = f"/erudi/conversations/{conversation['id']}"
    assert client.patch(path, json={"global_memory_enabled": False}).status_code < 300
    assert client.get(path).json()["global_memory_enabled"] is False


def test_a_draft_may_start_without_the_global_memory(client, mock_llm):
    made = client.post(
        "/erudi/conversations/", json={"llm_id": mock_llm.id, "global_memory_enabled": False}
    ).json()
    assert made["global_memory_enabled"] is False


def _prompt(service, row, llm):
    shell = service._shell_turn_of(row, llm, vision=False, resumed=True)
    return plan_turn(
        llm,
        question="q",
        retrieve=list,
        custom_prompt="Be brief.",
        starred_messages=["star"],
        shell=shell,
        skills_section=service._skills_section_of(shell),
        memory_section=service._memory_section_of(row.id, shell),
    ).system_prompt


def test_what_each_conversation_reads(client, test_db_session, tool_llm, conversation):
    service = ConversationService(test_db_session, None)
    row = _row(test_db_session, conversation)
    files.add(global_folder(), "Global title", "d")
    files.add(_notes(test_db_session, conversation), "Note title", "d")

    prompt = _prompt(service, row, tool_llm)
    # Last: what stands before it stays read when a memory changes.
    assert prompt.index("Be brief.") < prompt.index("Global title") < prompt.index("Note title")
    assert prompt == _prompt(service, row, tool_llm)

    row.global_memory_enabled = False
    prompt = _prompt(service, row, tool_llm)
    assert "Global title" not in prompt and "Note title" in prompt

    client.put("/erudi/user_settings/", json={"agent_memory_enabled": False})
    assert "title" not in _prompt(service, row, tool_llm).lower()

    client.put("/erudi/user_settings/", json={"agent_memory_enabled": True})
    left = service.create_conversation(llm_id=tool_llm.id, ephemeral=True)
    assert "Global title" not in _prompt(service, left, tool_llm)

    row.global_memory_enabled = True
    tool_llm.supports_tools_wire = False
    assert "Global title" not in _prompt(service, row, tool_llm)


def test_a_refused_memory_is_not_offered(client, test_db_session, tool_llm, conversation):
    service = ConversationService(test_db_session, None)
    row = _row(test_db_session, conversation)
    client.put(
        "/erudi/permissions/", json={"rules": [{"tool_key": MEMORY_GLOBAL, "decision": "refuse"}]}
    )
    prompt = _prompt(service, row, tool_llm)
    assert "`remember" not in prompt and "`note" in prompt
    client.put(
        f"/erudi/conversations/{row.id}/permissions",
        json={"rules": [{"tool_key": MEMORY_CONVERSATION, "decision": "refuse"}]},
    )
    assert "`note" not in _prompt(service, row, tool_llm)


async def test_the_context_count_includes_the_titles(
    client, test_db_session, tool_llm, conversation, monkeypatch
):
    service = ConversationService(test_db_session, None)
    counted = []

    async def usage(**kwargs):
        counted.append(kwargs["system_prompt"])
        return {}

    monkeypatch.setattr(service.runner, "acontext_usage", usage)
    files.add(global_folder(), "Global title", "d")
    await service.context_usage(conversation["id"])
    assert "Global title" in counted[0]


async def test_the_notes_go_with_the_conversation(client, test_db_session, conversation, trashed):
    row = _row(test_db_session, conversation)
    from src.domains.conversations.workdirs import ensure_workdir

    folder = ensure_workdir(row.workdir_id, ephemeral=False)
    files.add(folder / "notes", "Note", "d")
    await ConversationService(test_db_session, None).delete_conversation(row.id)
    assert not folder.exists()
    assert (trashed / folder.name / "notes").is_dir()
