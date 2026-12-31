"""The attachments of a conversation, through its turns (#890).

The conversation service on the real throwaway cluster, the real shell and
extractors, a scripted model, an in-memory checkpointer, a home and a Trash of
the test's own. What each test pins: what is on the disk, what the message
names, and what the model reads.
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from PIL import Image

import src.agents.runner as agent_runner
import src.domains.conversations.services as conversation_services
from src.agents.runner import summary_cap
from src.agents.token_accounting import counter_text_tokens
from src.domains.conversations import attachments, workdirs
from src.domains.conversations.attachments import attachments_folder
from src.domains.conversations.queue import ConversationQueueService
from src.domains.conversations.schemas import ConversationQuery
from src.domains.conversations.services import ConversationService
from tests.test_approval_cards import _engine, _WindowEngine  # noqa: F401
from tests.test_regenerate_turn import TURN_4, _regenerate, _spy_user_message
from tests.test_shell_conversations import _call, _model
from tests.test_shell_turns import home  # noqa: F401
from tests.test_turn_lifecycle import TURN_1, TURN_2, TURN_3, _consume, _thread

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("home")]


@pytest.fixture(autouse=True)
def pasted(tmp_path, monkeypatch):
    folder = tmp_path / "app" / "pasted-images"
    folder.mkdir(parents=True)
    monkeypatch.setattr(conversation_services, "pasted_images_dir", lambda: folder)
    monkeypatch.setattr(conversation_services, "sees_images", lambda llm: True)
    return folder


@pytest.fixture
def llm(mock_llm, test_db_session):
    """A model whose tool calls are verified: its turns carry the shell."""
    mock_llm.supports_tools = True
    mock_llm.supports_tools_wire = True
    test_db_session.commit()
    return mock_llm


def _service(db, llm, **settings):
    service = ConversationService(db, InMemorySaver())
    conversation = service.create_conversation(llm_id=llm.id, **settings)
    return service, conversation.id, attachments_folder(conversation.workdir_id)


async def _ask(service, conversation_id, question, turn, **carried):
    events: list = []
    payload = ConversationQuery(question=question, client_turn_id=turn, **carried)
    task, _ = _consume(service, conversation_id, payload, events)
    await asyncio.wait_for(task, 15)
    assert not [e for e in events if e["t"] == "error"], events
    return events


def _record(service, conversation_id, index=0):
    rows = service.message_repo.get_messages_by_conversation(conversation_id)
    return [row for row in rows if row.sender == "user"][index].attachments


def _names(folder: Path):
    return sorted(os.listdir(folder)) if folder.is_dir() else []


def _long_text(tmp_path, lines=4000):
    path = tmp_path / "report.txt"
    path.write_text("\n".join(f"line {i}" for i in range(1, lines + 1)))
    return path


def _png(color="red"):
    out = io.BytesIO()
    Image.new("RGB", (40, 20), color).save(out, "PNG")
    data = out.getvalue()
    return data, "data:image/png;base64," + base64.b64encode(data).decode()


async def test_the_agent_reads_on_where_the_question_stopped(
    test_db_session, llm, monkeypatch, tmp_path
):
    service, cid, folder = _service(test_db_session, llm)
    captured = _spy_user_message(monkeypatch, service)
    original = _long_text(tmp_path)
    _model(monkeypatch, [AIMessage("A report.")])
    await _ask(service, cid, "What is it?", TURN_1, attachments=[str(original)])

    # The beginning, as ever, then the command that reads on.
    sent = captured["user_message"]
    assert sent.startswith("[Attached file: report.txt]\nline 1\n") and "line 500\n" in sent
    command = sent.split("Read on with bash: ", 1)[1].split("]\n", 1)[0]
    assert command.startswith('doc "/erudi/attachments/report.txt" ')

    # Read as it was sent, the original gone.
    original.unlink()
    _model(monkeypatch, [AIMessage("", tool_calls=[_call(command, "c1")]), AIMessage("More.")])
    await _ask(service, cid, "And then?", TURN_2)
    (result,) = [m for m in await _thread(service.checkpointer, cid) if m.type == "tool"]
    first = command.rsplit(" ", 1)[1].rstrip("-")
    assert result.content.startswith(f"line {first}\n")
    assert _record(service, cid)["attachments"] == [str(folder / "report.txt")]


async def test_a_model_without_the_shell_reads_what_it_always_did(
    test_db_session, mock_llm, monkeypatch, tmp_path
):
    service, cid, folder = _service(test_db_session, mock_llm)
    captured = _spy_user_message(monkeypatch, service)
    _model(monkeypatch, [AIMessage("A report.")])
    await _ask(service, cid, "What is it?", TURN_1, attachments=[str(_long_text(tmp_path))])
    assert "/erudi" not in captured["user_message"]
    assert "[truncated: file too large to include fully]\n[End" in captured["user_message"]
    # Copied all the same: another model may read it later.
    assert _names(folder) == ["report.txt"]


async def test_a_regenerate_reads_the_copy(test_db_session, llm, monkeypatch, tmp_path):
    service, cid, folder = _service(test_db_session, llm)
    captured = _spy_user_message(monkeypatch, service)
    original = tmp_path / "note.txt"
    original.write_text("the first version")
    _model(monkeypatch, [AIMessage("a"), AIMessage("b")])
    await _ask(service, cid, "What is it?", TURN_1, attachments=[str(original)])
    original.write_text("another one")

    await _regenerate(service, cid, TURN_2)

    assert "the first version" in captured["user_message"]
    assert _names(folder) == ["note.txt"]


async def test_nothing_is_written_in_the_folder_the_user_chose(
    test_db_session, llm, monkeypatch, tmp_path
):
    chosen = tmp_path / "Project"
    chosen.mkdir()
    (chosen / "mine.txt").write_text("mine")
    service, cid, folder = _service(test_db_session, llm, folder_path=str(chosen))
    look = "ls; cat /erudi/attachments/report.txt | head -1"
    _model(monkeypatch, [AIMessage("", tool_calls=[_call(look, "c1")]), AIMessage("Read.")])
    await _ask(service, cid, "Compare", TURN_1, attachments=[str(_long_text(tmp_path))])

    (result,) = [m for m in await _thread(service.checkpointer, cid) if m.type == "tool"]
    assert result.content.splitlines()[:2] == ["mine.txt", "line 1"]
    assert _names(chosen) == ["mine.txt"] and _names(folder) == ["report.txt"]


async def test_a_pasted_image_is_one_file_and_the_agent_looks_at_it_again(
    test_db_session, llm, monkeypatch, pasted
):
    service, cid, folder = _service(test_db_session, llm)
    data, url = _png()
    image = pasted / "paste-1-ab.png"
    image.write_bytes(data)
    _model(monkeypatch, [AIMessage("Red.")])
    await _ask(service, cid, "Colour?", TURN_1, images=[url], image_paths=[str(image)])

    copy = folder / "pasted-image.png"
    assert copy.read_bytes() == data and not image.exists()
    assert _record(service, cid)["image_paths"] == [str(copy)]

    command = "look /erudi/attachments/pasted-image.png"
    _model(monkeypatch, [AIMessage("", tool_calls=[_call(command, "c1")]), AIMessage("Red.")])
    await _ask(service, cid, "Sure?", TURN_2)
    (result,) = [m for m in await _thread(service.checkpointer, cid) if m.type == "tool"]
    assert result.content[1]["type"] == "image_url"


async def test_a_pasted_image_a_queued_message_names_stays(
    test_db_session, llm, monkeypatch, pasted
):
    service, cid, folder = _service(test_db_session, llm)
    _other, other_id, _ = _service(test_db_session, llm)
    data, url = _png()
    image = pasted / "paste-1-ab.png"
    image.write_bytes(data)
    ConversationQueueService(test_db_session).add(other_id, TURN_3, "x", [str(image)], None)
    _model(monkeypatch, [AIMessage("Red.")])
    await _ask(service, cid, "Colour?", TURN_1, images=[url], image_paths=[str(image)])
    assert image.exists() and _names(folder) == ["pasted-image.png"]


async def test_a_message_taken_back_gives_its_file_back_then_the_agent_loses_it(
    test_db_session, llm, monkeypatch, tmp_path
):
    service, cid, folder = _service(test_db_session, llm)
    original = tmp_path / "secret.txt"
    original.write_text("sent by mistake")
    _model(monkeypatch, [AIMessage("ok")])
    await _ask(service, cid, "Read", TURN_1, attachments=[str(original)])
    copy = _record(service, cid)["attachments"][0]
    original.unlink()
    await service.retract_turn(cid, TURN_1)

    # Sent again from the composer, which holds the path the message had.
    _model(monkeypatch, [AIMessage("ok")])
    captured = _spy_user_message(monkeypatch, service)
    await _ask(service, cid, "Read", TURN_2, attachments=[copy])
    assert "sent by mistake" in captured["user_message"] and _names(folder) == ["secret.txt"]

    await service.retract_turn(cid, TURN_2)
    _model(
        monkeypatch,
        [AIMessage("", tool_calls=[_call("ls /erudi/attachments", "c1")]), AIMessage("None.")],
    )
    await _ask(service, cid, "What do you have?", TURN_3)
    (result,) = [m for m in await _thread(service.checkpointer, cid) if m.type == "tool"]
    assert "secret" not in result.content and _names(folder) == []


async def test_past_a_bound_the_question_goes_and_the_answer_says_it(
    test_db_session, llm, monkeypatch, tmp_path
):
    monkeypatch.setattr(attachments, "MAX_FILE_BYTES", 5)
    service, cid, folder = _service(test_db_session, llm)
    captured = _spy_user_message(monkeypatch, service)
    original = tmp_path / "big.txt"
    original.write_text("the whole text")
    _model(monkeypatch, [AIMessage("ok")])
    events = await _ask(service, cid, "Read", TURN_1, attachments=[str(original)])

    assert "the whole text" in captured["user_message"]
    notices = [e["notice"] for e in events if e.get("notice")]
    assert notices == [
        {
            "kind": "attachments_not_kept",
            "params": {"files": [{"name": "big.txt", "reason": "too_large"}]},
        }
    ]
    assert _record(service, cid)["attachments"] == [str(original)] and _names(folder) == []


@pytest.mark.parametrize("ephemeral", [False, True])
async def test_the_copies_go_with_their_conversation(
    test_db_session, llm, monkeypatch, tmp_path, fake_trash, ephemeral
):
    service, cid, folder = _service(test_db_session, llm, ephemeral=ephemeral)
    original = tmp_path / "a.txt"
    original.write_text("a")
    _model(monkeypatch, [AIMessage("ok")])
    await _ask(service, cid, "Read", TURN_1, attachments=[str(original)])
    assert workdirs.read_marker(folder.parent).ephemeral is ephemeral

    await service.delete_conversation(cid)

    assert not folder.parent.exists() and original.exists()
    assert fake_trash.originals == ([] if ephemeral else [folder.parent])


@pytest.mark.parametrize("gesture", ["regenerate", "edit", "queued"])
async def test_what_the_composer_holds_survives_every_other_turn(
    test_db_session, llm, monkeypatch, tmp_path, gesture
):
    service, cid, folder = _service(test_db_session, llm)
    original = tmp_path / "contract.txt"
    original.write_text("the only copy")
    _model(monkeypatch, [AIMessage(str(n)) for n in range(4)])
    await _ask(service, cid, "First", TURN_1)
    await _ask(service, cid, "Read", TURN_2, attachments=[str(original)])
    held = _record(service, cid, 1)["attachments"]
    original.unlink()
    await service.retract_turn(cid, TURN_2)

    first = service.message_repo.get_messages_by_conversation(cid)[0].id
    if gesture == "regenerate":
        await _regenerate(service, cid, TURN_3, question_id=first)
    elif gesture == "edit":
        await _ask(service, cid, "First, again", TURN_3, edit_of_message_id=first)
    else:
        ConversationQueueService(test_db_session).add(cid, TURN_3, "waiting", None, None)
        await _ask(service, cid, "waiting", TURN_3, queue_id=TURN_3)
    assert _names(folder) == ["contract.txt"]

    captured = _spy_user_message(monkeypatch, service)
    await _ask(service, cid, "Read", TURN_4, attachments=held)
    assert "the only copy" in captured["user_message"]


async def test_a_summary_names_only_what_the_messages_carry(
    test_db_session, llm, monkeypatch, tmp_path
):
    service, cid, _folder = _service(test_db_session, llm)
    _model(monkeypatch, [AIMessage("a"), AIMessage("b")])
    for name, turn in (("kept.txt", TURN_1), ("taken.txt", TURN_2)):
        (tmp_path / name).write_text(name)
        await _ask(service, cid, "Read", turn, attachments=[str(tmp_path / name)])
    await service.retract_turn(cid, TURN_2)
    seen: dict = {}

    async def compact(**kwargs):
        seen.update(kwargs)
        return {"summarized": 0}

    monkeypatch.setattr(service.runner, "acompact", compact)
    await service._compact(cid)
    assert "\n- doc /erudi/attachments/kept.txt]" in seen["attachments"]
    assert "taken.txt" not in seen["attachments"]
    # A model without the shell is given no command.
    llm.supports_tools_wire = False
    await service._compact(cid)
    assert '\n- "kept.txt"]' in seen["attachments"]


# ------------------------------------------------------------ the window of the loaded model


def _loads_in(monkeypatch, window, replies):
    """The window known only once the model is loaded, as after a brake."""
    _model(monkeypatch, replies)
    build = agent_runner.build_chat_model

    def load(llm, **kwargs):
        _WindowEngine.window = window
        return build(llm, **kwargs)

    monkeypatch.setattr(agent_runner, "build_chat_model", load)


async def _sent(service, conversation_id):
    (question,) = [
        m for m in await _thread(service.checkpointer, conversation_id) if m.type == "human"
    ]
    return question.content


@pytest.mark.parametrize("window", [4_096, 6_730, 8_192])
async def test_a_long_file_is_shortened_to_the_window_the_brake_left(
    test_db_session, llm, monkeypatch, tmp_path, window
):
    service, cid, _folder = _service(test_db_session, llm)
    _loads_in(monkeypatch, window, [AIMessage("A report.")])
    events = await _ask(
        service, cid, "Translate it", TURN_1, attachments=[str(_long_text(tmp_path))]
    )

    assert not [e for e in events if e.get("curated_error")]
    sent = await _sent(service, cid)
    assert sent.startswith("[Attached file: report.txt]\nline 1\n") and "line 40\n" in sent
    # It goes on where the text really stops, and one part fits beside it.
    shown = [line for line in sent.splitlines() if line.startswith("line ")]
    start = int(sent.split('report.txt" ', 1)[1].split("-]", 1)[0])
    assert start in (len(shown), len(shown) + 1)
    assert counter_text_tokens(sent) < window * 0.55
    # The shortening was said once, before the model was loaded.
    assert [e["notice"]["kind"] for e in events if e.get("notice")] == ["attachments_truncated"]


async def test_the_last_answer_and_a_summary_keep_their_place_beside_a_file(
    test_db_session, llm, monkeypatch, tmp_path
):
    """The first file is in the thread alone: the message rows do not hold it."""
    service, cid, _folder = _service(test_db_session, llm)
    before = "The house is near the river and the old mill was closed. " * 50
    _loads_in(monkeypatch, 32_768, [AIMessage(before)])
    await _ask(service, cid, "Tell me", TURN_1, attachments=[str(_long_text(tmp_path))])

    rooms = []
    room = conversation_services.attachments_room
    monkeypatch.setattr(
        conversation_services,
        "attachments_room",
        lambda window, used, **kw: rooms.append(used) or room(window, used, **kw),
    )
    _loads_in(monkeypatch, 8_192, [AIMessage("A report.")] * 3)
    await _ask(service, cid, "Translate it", TURN_2, attachments=[str(_long_text(tmp_path))])
    kept = counter_text_tokens(before) + summary_cap(8_192)
    assert len(rooms) == 1 and rooms[0] > kept


def test_a_resumed_turn_keeps_the_tool_its_step_waits_on():
    bash, look_up, other = (SimpleNamespace(name=n) for n in ("bash", "look_up", "other"))
    step = AIMessage("", tool_calls=[{"name": "look_up", "args": {}, "id": "1"}])
    kept = conversation_services._with_paused_tools([bash], [bash, look_up, other], [step])
    assert kept == [bash, look_up]
    assert conversation_services._with_paused_tools(None, None, []) == []


async def test_a_file_that_was_whole_until_the_window_is_known_is_said_shortened(
    test_db_session, llm, monkeypatch, tmp_path
):
    service, cid, _folder = _service(test_db_session, llm)
    _loads_in(monkeypatch, 4_096, [AIMessage("A report.")])
    path = _long_text(tmp_path, lines=800)
    events = await _ask(service, cid, "What is it?", TURN_1, attachments=[str(path)])

    (notice,) = [e["notice"] for e in events if e.get("notice")]
    assert (notice["kind"], notice["params"]["files"]) == ("attachments_truncated", ["report.txt"])
    assert "[truncated: file too large" in await _sent(service, cid)
    answer = service.message_repo.get_last_message(cid)
    assert [e["kind"] for e in answer.trace if e["t"] == "notice"] == ["attachments_truncated"]
    assert answer.content.endswith("A report.")


async def test_a_file_that_fits_the_window_is_sent_whole(
    test_db_session, llm, monkeypatch, tmp_path
):
    service, cid, _folder = _service(test_db_session, llm)
    captured = _spy_user_message(monkeypatch, service)
    _loads_in(monkeypatch, 11_080, [AIMessage("A report.")])
    await _ask(service, cid, "What is it?", TURN_1, attachments=[str(_long_text(tmp_path))])
    assert await _sent(service, cid) == captured["user_message"]


async def test_the_images_and_the_words_of_the_question_stay(
    test_db_session, llm, monkeypatch, tmp_path
):
    service, cid, _folder = _service(test_db_session, llm)
    _loads_in(monkeypatch, 6_730, [AIMessage("Both.")])
    await _ask(
        service,
        cid,
        "Compare them",
        TURN_1,
        attachments=[str(_long_text(tmp_path))],
        images=[_png()[1]],
    )
    text, image = await _sent(service, cid)
    assert text["text"].endswith("\n\nCompare them") and image["type"] == "image_url"


async def test_a_cold_turn_is_planned_again_in_the_window_of_the_loaded_model(
    test_db_session, llm, monkeypatch
):
    service, cid, _folder = _service(test_db_session, llm)
    windows = []
    plan_turn = conversation_services.plan_turn

    def plan(*args, **kwargs):
        windows.append(kwargs["window"])
        return plan_turn(*args, **kwargs)

    monkeypatch.setattr(conversation_services, "plan_turn", plan)
    monkeypatch.setattr(conversation_services, "_known_window_of", lambda llm: 262_144)
    _loads_in(monkeypatch, 6_730, [AIMessage("a"), AIMessage("b")])
    await _ask(service, cid, "Hello", TURN_1)
    assert windows == [262_144, 6_730]

    # Loaded, it is planned once.
    monkeypatch.setattr(conversation_services, "_known_window_of", lambda llm: 6_730)
    await _ask(service, cid, "Again", TURN_2)
    assert windows == [262_144, 6_730, 6_730]
