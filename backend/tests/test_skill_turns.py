"""The skills through a conversation's turns (#542): ``/name`` in what is sent,
stored and sent again, and a skill the agent writes and installs.

The conversation service on the real throwaway cluster, the real shell, a
scripted model, an in-memory checkpointer, a home of the test's own.
"""

import pytest
from langchain_core.messages import AIMessage

from src.domains.skills.repository import SkillStateRepository, all_skills
from src.skills import library, package
from tests.test_approval_cards import _answer, _engine, _paused  # noqa: F401
from tests.test_conversation_attachments import _ask, _service, llm  # noqa: F401
from tests.test_regenerate_turn import _regenerate, _spy_user_message
from tests.test_shell_conversations import _model
from tests.test_shell_turns import home  # noqa: F401
from tests.test_skill_shell import INSTALL, SKILL, WRITE
from tests.test_turn_lifecycle import TURN_1, TURN_2, _thread

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("home")]

ASKED = "/report for May"


def _install(text=SKILL, replace=False):
    library.install(package.checked({"SKILL.md": text.encode()}, "x"), replace=replace)


async def test_a_forced_skill_is_in_the_thread_and_the_row_keeps_what_was_typed(
    test_db_session,
    llm,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    _install()
    service, cid, _folder = _service(test_db_session, llm)
    captured = _spy_user_message(monkeypatch, service)
    (tmp_path / "may.txt").write_text("Sales went up.")
    _model(monkeypatch, [AIMessage("Done."), AIMessage("Again.")])
    await _ask(service, cid, ASKED, TURN_1, attachments=[str(tmp_path / "may.txt")])

    sent = captured["user_message"]
    assert sent.startswith("[Skill the user chose: report]\n")
    assert sent.index("Do it.") < sent.index("Sales went up.") < sent.index(ASKED)
    (question, _answer_row) = service.message_repo.get_messages_by_conversation(cid)
    assert question.content.startswith(ASKED) and "Do it." not in question.content
    assert question.attachments["question"] == ASKED

    # Sent again, it reads the skill as it is now.
    library_file = library.skills_folder() / "report" / "SKILL.md"
    library_file.write_text(SKILL.replace("Do it", "Do it better"))
    await _regenerate(service, cid, TURN_2)
    assert "Do it better." in captured["user_message"]
    thread = await _thread(service.checkpointer, cid)
    assert [m.type for m in thread] == ["human", "ai"]


async def test_a_skill_of_a_model_without_tools(test_db_session, mock_llm, monkeypatch):
    _install()
    service, cid, _folder = _service(test_db_session, mock_llm)
    captured = _spy_user_message(monkeypatch, service)
    _model(monkeypatch, [AIMessage("Done.")])
    await _ask(service, cid, ASKED, TURN_1)
    assert "Do it." in captured["user_message"] and "/erudi" not in captured["user_message"]


async def test_the_agent_writes_a_skill_and_the_user_installs_it(
    test_db_session,
    llm,  # noqa: F811
    monkeypatch,
    client,
):
    service, cid, _folder = _service(test_db_session, llm, ephemeral=True)
    call = {"name": "bash", "args": {"command": f"{WRITE} && {INSTALL}"}, "id": "c1"}
    _events, card = await _paused(
        service, cid, monkeypatch, [AIMessage("", tool_calls=[call]), AIMessage("Installed.")]
    )
    assert card["calls"][0]["explanation"]["skills"][0]["name"] == "report"
    # What a window opened again shows.
    again = client.get(f"/erudi/conversations/{cid}").json()["pending_approval"]
    shown = {k: v for k, v in again["calls"][0]["explanation"].items() if v is not None}
    assert shown == card["calls"][0]["explanation"]

    await _answer(service, cid, card["approval_id"], "allow_always")
    states = SkillStateRepository(test_db_session).states()
    assert states == {"report": library.State(True, library.CONVERSATION)}
    skill = library.find(all_skills(test_db_session), "report")
    assert skill.usable and skill.origin == library.CONVERSATION
