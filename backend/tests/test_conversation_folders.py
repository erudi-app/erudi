"""A conversation's folder through the API and the service (#541): checked by
the backend, fixed at creation, shown in the lists, never touched by a delete."""

from __future__ import annotations

import pytest

from src.core.exceptions import FolderRefusedException
from src.domains.conversations import workdirs
from src.domains.conversations.services import ConversationService, _shell_turn_for
from src.shell import folders


@pytest.fixture
def folder(tmp_path):
    real = folders.canonical(tmp_path) / "Rapport-Q4"
    real.mkdir()
    (real / "report.txt").write_text("the user's")
    return real


def test_a_conversation_starts_in_a_folder_and_says_so(client, mock_llm, folder):
    made = client.post(
        "/erudi/conversations/", json={"llm_id": mock_llm.id, "folder_path": str(folder)}
    )
    assert made.status_code == 201, made.text
    body = made.json()
    assert body["folder"]["path"] == str(folder) and body["folder"]["name"] == "Rapport-Q4"
    listed = client.get("/erudi/conversations/").json()
    assert [c["folder"]["name"] for c in listed if c["id"] == body["id"]] == ["Rapport-Q4"]
    found = client.get("/erudi/conversations/search", params={"q": body["name"]}).json()
    assert [c["folder"]["name"] for c in found if c["id"] == body["id"]] == ["Rapport-Q4"]

    where = client.get(f"/erudi/conversations/{body['id']}/workdir").json()
    assert where == {"path": str(folder), "exists": True, "chosen": True}
    folder.rename(folder.parent / "away")
    assert not client.get(f"/erudi/conversations/{body['id']}/workdir").json()["exists"]
    assert client.get(f"/erudi/conversations/{body['id']}").status_code == 200


def test_the_folder_never_changes(client, mock_llm, folder, tmp_path):
    body = client.post(
        "/erudi/conversations/", json={"llm_id": mock_llm.id, "folder_path": str(folder)}
    ).json()
    other = tmp_path / "other"
    other.mkdir()
    client.patch(
        f"/erudi/conversations/{body['id']}", json={"name": "x", "folder_path": str(other)}
    )
    assert client.get(f"/erudi/conversations/{body['id']}").json()["folder"]["path"] == str(folder)


def test_a_refused_folder_starts_no_conversation(client, mock_llm, test_db_session):
    from src.entities.Conversation import Conversation

    before = test_db_session.query(Conversation).count()
    home = str(workdirs.conversations_dir().parent)
    workdirs.conversations_dir().mkdir(parents=True, exist_ok=True)
    for route, payload in (
        ("/erudi/conversations/", {"llm_id": mock_llm.id, "folder_path": home}),
        ("/erudi/conversations/folders/check", {"path": home}),
    ):
        answer = client.post(route, json=payload)
        assert answer.status_code == 422
        assert answer.json()["error"]["type"] == "FOLDER_REFUSED"
        assert answer.json()["error"]["detail"] == {"reason": "erudi"}
    assert test_db_session.query(Conversation).count() == before


def test_the_check_answers_the_folders_one_path(client, folder):
    answer = client.post(
        "/erudi/conversations/folders/check", json={"path": f"{folder}/../Rapport-Q4"}
    )
    assert answer.status_code == 200
    assert answer.json()["path"] == str(folder)


def test_the_recent_folders_are_the_ones_there_most_recent_first(
    client, mock_llm, test_db_session, tmp_path
):
    base = folders.canonical(tmp_path)
    for name in ("first", "second", "gone", "secret"):
        (base / name).mkdir()
        client.post(
            "/erudi/conversations/",
            json={
                "llm_id": mock_llm.id,
                "folder_path": str(base / name),
                "ephemeral": name == "secret",
            },
        )
    (base / "gone").rmdir()
    names = [f["name"] for f in client.get("/erudi/conversations/folders/recent").json()]
    assert set(names) == {"first", "second"}


@pytest.mark.parametrize("ephemeral", [False, True])
async def test_deleting_the_conversation_leaves_the_users_folder(
    test_db_session, mock_llm, folder, fake_trash, ephemeral
):
    service = ConversationService(test_db_session, None)
    conversation = service.create_conversation(
        llm_id=mock_llm.id, folder_path=str(folder), ephemeral=ephemeral
    )
    await service.delete_conversation(conversation.id)
    assert (folder / "report.txt").read_text() == "the user's"
    assert fake_trash.items == []


def test_the_shell_is_offered_only_while_the_folder_is_there(test_db_session, mock_llm, folder):
    service = ConversationService(test_db_session, None)
    conversation = service.create_conversation(llm_id=mock_llm.id, folder_path=str(folder))
    assert _shell_turn_for(conversation).workdir == folder
    folder.rename(folder.parent / "away")
    assert _shell_turn_for(conversation) is None
    assert _shell_turn_for(conversation, resumed=True) is not None
    assert not folder.exists()
    (folder.parent / "away").rename(folder)
    assert _shell_turn_for(conversation).chosen is not None


def test_counting_the_context_asks_the_disk_nothing(
    client, test_db_session, mock_llm, folder, monkeypatch
):
    """``/context`` builds the shell on the event loop: a network folder whose
    server is gone would hold every stream and request."""
    import os

    service = ConversationService(test_db_session, None)
    conversation = service.create_conversation(llm_id=mock_llm.id, folder_path=str(folder))
    for name in ("stat", "lstat", "scandir", "listdir"):
        real = getattr(os, name)

        def asked(path=".", *a, _real=real, **k):
            assert not str(path).startswith(str(folder.parent)), f"asked the disk for {path}"
            return _real(path, *a, **k)

        monkeypatch.setattr(os, name, asked)
    shell = _shell_turn_for(conversation, resumed=True)
    assert shell.workdir == folder and shell.chosen is not None


def test_a_folder_refused_since_is_no_longer_offered(test_db_session, mock_llm):
    service = ConversationService(test_db_session, None)
    with pytest.raises(FolderRefusedException):
        service.create_conversation(llm_id=mock_llm.id, folder_path="relative")
