"""Turns that run shell commands on a conversation's work folder (#541).

The runner's real graph and checkpointer, a scripted model, the real
bashkit and copy-on-write, the permission store in memory, a home and a
Trash of the test's own. What each test pins:

* a command runs on a mirror and only its measured effects reach the
  folder, which is created at the first write; a read creates nothing;
* the default rules: creating runs without a card, deleting asks; the card
  carries the command, its sentences and the keys that asked; nothing is
  applied while it waits; an approval applies it (the deleted file in the
  Trash), a refusal keeps the folder and the model reads the reason;
* a command whose effects changed since its approval is not applied;
* Auto runs a delete of what the agent created in this conversation, never
  one of the user's file; "Never ask" runs it; a refuse rule refuses it;
* Stop while a command runs returns at once and NOTHING the command did is
  applied, and its mirror goes once the command returns;
* a second command of a step that would need a card is not run, after the
  first one changed the folder;
* a command that creates a name Erudi reserves is refused whole.
"""

from __future__ import annotations

import asyncio
import time
import uuid

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agents import runner as runner_module
from src.agents.permissions import (
    MODE_ASK,
    MODE_AUTO,
    MODE_NEVER_ASK,
    PermissionSettings,
    StepRow,
)
from src.agents.runner import AgentRunner, GenParams, TurnPermissions
from src.agents.tools import TurnToolContext
from src.core import config
from src.domains.conversations import workdirs
from src.engines.base_engine import BaseEngine
from src.launcher import runtime_paths as rp
from src.shell import mirrors
from src.shell.tool import NEEDS_OWN_STEP, NOT_APPLIED_CHANGED, ShellTurn, bash
from tests._helpers import ToolableFakeChatModel

pytestmark = pytest.mark.unit

_PARAMS = GenParams(temperature=0.5, top_p=0.9, max_tokens=64)


class _Engine(BaseEngine):
    pass


class _Llm:
    id = 7
    link = "/fake/path"
    name = "Test 7B"
    param_size = 7.0


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setattr(config, "LLM_Engine", _Engine)
    yield
    _Engine._last_used = None


@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / "home"
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(
        rp,
        "_RUNTIME_PATHS",
        rp.RuntimePaths(
            mode="dev",
            backend_root=tmp_path,
            data_dir=tmp_path / "data",
            log_dir=tmp_path / "logs",
            home_dir=folder,
        ),
    )
    monkeypatch.setattr(workdirs, "_instance_id", None)
    return folder


class _Store:
    """The permission store in memory, the shell's part included."""

    def __init__(self, mode=MODE_ASK, rules=None):
        self.mode = mode
        self.rules = dict(rules or {})
        self.rows: dict = {}  # (message_id, call_id) -> [StepRow, effects]
        self.created: set = set()

    async def settings(self, conversation_id):
        return PermissionSettings(self.mode, {}, dict(self.rules))

    async def step_rows(self, conversation_id, message_id):
        return [row for (m, _c), (row, _e) in self.rows.items() if m == message_id]

    async def record_step(self, conversation_id, message_id, calls):
        approval_id = f"card-{len(self.rows) + 1}"
        for c in calls:
            self.rows[(message_id, c.tool_call_id)] = [
                StepRow(approval_id, c.tool_call_id, c.status, None),
                c.effects,
            ]
        return approval_id

    async def call_row(self, conversation_id, message_id, call_id):
        found = self.rows.get((message_id, call_id))
        return tuple(found) if found else None

    async def record_call(self, conversation_id, message_id, call):
        return await self.record_step(conversation_id, message_id, [call])

    async def created_paths(self, conversation_id):
        return frozenset(self.created)

    async def update_created_paths(self, conversation_id, add, remove, moves):
        self.created -= {p for p in self.created for r in remove if p == r or p.startswith(r + "/")}
        self.created |= set(add)

    def answer(self, approval_id, status, reason=None):
        for key, (row, effects) in self.rows.items():
            if row.approval_id == approval_id and row.status == "pending":
                self.rows[key][0] = StepRow(row.approval_id, row.tool_call_id, status, reason)

    def card_effects(self, approval_id):
        return next(e for row, e in self.rows.values() if row.approval_id == approval_id)


class Shell:
    """A conversation's shell in the test's home."""

    def __init__(self, home, store):
        self.workdir_id = str(uuid.uuid4())
        self.store = store
        self.turn = ShellTurn(
            5,
            workdirs.workdir_path(self.workdir_id),
            ensure_workdir=lambda: workdirs.ensure_workdir(self.workdir_id, ephemeral=False),
            home=home,
            store=store,
        )

    @property
    def folder(self):
        return workdirs.workdir_path(self.workdir_id)

    def user_file(self, name, text="the user's"):
        folder = workdirs.ensure_workdir(self.workdir_id, ephemeral=False)
        (folder / name).write_text(text)
        return folder / name


def _model(monkeypatch, *messages):
    model = ToolableFakeChatModel(messages=iter(list(messages)))
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: model)


def _bash(command, call_id):
    return {"name": "bash", "args": {"command": command}, "id": call_id}


async def _turn(runner, shell, *, resume=None):
    events = []
    try:
        async for e in runner.astream_text(
            llm=_Llm(),
            user_message="go",
            system_prompt="s",
            params=_PARAMS,
            thread_id="5",
            summarize=False,
            tools=[bash],
            context=TurnToolContext(shell=shell.turn),
            permissions=TurnPermissions(5, shell.store),
            resume=resume,
        ):
            events.append(e)
    finally:
        shell.turn.end_run()
    return events


async def _tool_results(checkpointer):
    tup = await checkpointer.aget_tuple({"configurable": {"thread_id": "5"}})
    return [m for m in tup.checkpoint["channel_values"]["messages"] if m.type == "tool"]


async def test_a_read_runs_and_creates_no_folder(monkeypatch, home):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("ls; pwd", "c1")]),
        AIMessage(content="Empty."),
    )
    checkpointer = InMemorySaver()
    shell = Shell(home, _Store())

    events = await _turn(AgentRunner(checkpointer=checkpointer), shell)

    assert [e["t"] for e in events if e["t"] in ("tool_call", "approval_request")] == ["tool_call"]
    (result,) = await _tool_results(checkpointer)
    assert "/workspace" in result.content and "[exit code 0]" in result.content
    assert not shell.folder.exists()


async def test_a_new_file_is_written_without_a_card_into_a_folder_made_then(monkeypatch, home):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("mkdir out && echo hi > out/a.txt", "c1")]),
        AIMessage(content="Done."),
    )
    shell = Shell(home, _Store())

    await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert (shell.folder / "out" / "a.txt").read_text() == "hi\n"
    assert workdirs.read_marker(shell.folder) is not None
    assert shell.store.created == {"out", "out/a.txt"}


async def test_a_delete_asks_and_nothing_happens_while_the_card_waits(monkeypatch, home):
    _model(monkeypatch, AIMessage(content="", tool_calls=[_bash("rm notes.md", "c1")]))
    shell = Shell(home, _Store())
    notes = shell.user_file("notes.md")

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    card = events[-1]
    assert card["t"] == "approval_request"
    (call,) = card["calls"]
    assert call["tool"] == "bash" and call["kind"] == "command"
    assert call["tool_key"] == "files.delete"
    assert call["args"] == {"command": "rm notes.md"}
    assert call["explanation"] == {
        "key": "shell",
        "params": {"where": "conversation"},
        "sentences": [{"key": "deleted_file", "params": {"name": "notes.md"}}],
    }
    assert notes.read_text() == "the user's"
    assert shell.store.card_effects(card["approval_id"])["asked_keys"] == ["files.delete"]


async def test_an_approved_delete_is_applied_to_the_trash_when_the_turn_resumes(
    monkeypatch, home, fake_trash
):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("rm notes.md", "c1")]),
        AIMessage(content="Deleted."),
    )
    runner = AgentRunner(checkpointer=InMemorySaver())
    shell = Shell(home, _Store())
    notes = shell.user_file("notes.md")
    card = (await _turn(runner, shell))[-1]

    shell.store.answer(card["approval_id"], "approved")
    events = await _turn(runner, shell, resume={"approval_id": card["approval_id"]})

    assert not notes.exists()
    assert fake_trash.originals == [notes]
    assert "".join(e["text"] for e in events if e["t"] == "answer") == "Deleted."


async def test_a_refused_delete_keeps_the_file_and_the_model_reads_why(monkeypatch, home):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("rm notes.md", "c1")]),
        AIMessage(content="Kept."),
    )
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    shell = Shell(home, _Store())
    notes = shell.user_file("notes.md")
    card = (await _turn(runner, shell))[-1]

    shell.store.answer(card["approval_id"], "refused", "I need it")
    await _turn(runner, shell, resume={"approval_id": card["approval_id"]})

    assert notes.read_text() == "the user's"
    (result,) = await _tool_results(checkpointer)
    assert result.content == "Refused by the user: I need it"


async def test_what_changed_since_the_approval_is_not_applied(monkeypatch, home, fake_trash):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("rm *.md", "c1")]),
        AIMessage(content="Hm."),
    )
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    shell = Shell(home, _Store())
    shell.user_file("a.md")
    card = (await _turn(runner, shell))[-1]
    # The user adds a file the approved command would now delete too.
    later = shell.user_file("b.md")

    shell.store.answer(card["approval_id"], "approved")
    await _turn(runner, shell, resume={"approval_id": card["approval_id"]})

    assert (shell.folder / "a.md").exists() and later.exists()
    assert fake_trash.items == []
    (result,) = await _tool_results(checkpointer)
    assert result.content == NOT_APPLIED_CHANGED


async def test_auto_deletes_what_the_agent_created_without_a_card(monkeypatch, home):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("echo x > draft.txt", "c1")]),
        AIMessage(content="", tool_calls=[_bash("rm draft.txt", "c2")]),
        AIMessage(content="Cleaned."),
    )
    shell = Shell(home, _Store(mode=MODE_AUTO))

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert "approval_request" not in [e["t"] for e in events]
    assert [e.get("permission") for e in events if e["t"] == "tool_call"] == [None, "auto"]
    assert not (shell.folder / "draft.txt").exists()


async def test_auto_still_asks_before_deleting_a_users_file(monkeypatch, home):
    _model(monkeypatch, AIMessage(content="", tool_calls=[_bash("rm mine.txt", "c1")]))
    shell = Shell(home, _Store(mode=MODE_AUTO))
    shell.user_file("mine.txt")

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert events[-1]["t"] == "approval_request"
    assert (shell.folder / "mine.txt").exists()


async def test_never_ask_deletes_without_a_card(monkeypatch, home, fake_trash):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("rm mine.txt", "c1")]),
        AIMessage(content="Done."),
    )
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    mine = shell.user_file("mine.txt")

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert [e.get("permission") for e in events if e["t"] == "tool_call"] == ["never_ask"]
    assert fake_trash.originals == [mine]


async def test_a_refuse_rule_refuses_in_every_mode(monkeypatch, home):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("rm mine.txt", "c1")]),
        AIMessage(content="Refused."),
    )
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK, rules={"files.delete": "refuse"}))
    shell.user_file("mine.txt")

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert [e.get("permission") for e in events if e["t"] == "tool_call"] == ["refused_by_rule"]
    assert (shell.folder / "mine.txt").exists()


async def test_a_later_command_of_a_step_that_would_ask_is_not_run(monkeypatch, home):
    _model(
        monkeypatch,
        AIMessage(
            content="",
            tool_calls=[_bash("echo x > new.txt", "c1"), _bash("rm mine.txt", "c2")],
        ),
        AIMessage(content="Partly."),
    )
    checkpointer = InMemorySaver()
    shell = Shell(home, _Store())
    shell.user_file("mine.txt")

    events = await _turn(AgentRunner(checkpointer=checkpointer), shell)

    assert "approval_request" not in [e["t"] for e in events]
    assert (shell.folder / "new.txt").exists() and (shell.folder / "mine.txt").exists()
    results = {m.tool_call_id: m.content for m in await _tool_results(checkpointer)}
    assert results["c2"] == NEEDS_OWN_STEP


async def test_a_reserved_name_at_the_top_is_refused_whole(monkeypatch, home):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("echo x > a.txt && mkdir .erudi-apply-x", "c1")]),
        AIMessage(content="No."),
    )
    checkpointer = InMemorySaver()
    shell = Shell(home, _Store())

    await _turn(AgentRunner(checkpointer=checkpointer), shell)

    assert not shell.folder.exists()
    (result,) = await _tool_results(checkpointer)
    assert "reserved" in result.content


async def test_stop_during_a_command_returns_at_once_and_applies_nothing(monkeypatch, home):
    # The command destroys first, then blocks: Stop arrives during the
    # sleep, which bash.cancel() cannot interrupt.
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("rm keep.txt; echo x > new.txt; sleep 3", "c1")]),
    )
    shell = Shell(home, _Store())
    keep = shell.user_file("keep.txt")
    runner = AgentRunner(checkpointer=InMemorySaver())
    task = asyncio.ensure_future(_turn(runner, shell))
    await asyncio.sleep(1.0)
    assert not task.done()

    started = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert time.perf_counter() - started < 1.0

    assert keep.read_text() == "the user's"
    assert not (shell.folder / "new.txt").exists()
    # The mirror goes once the detached command returns.
    await mirrors.drain(timeout=10)
    assert list(mirrors.mirrors_root().iterdir()) == []
    assert keep.read_text() == "the user's"
