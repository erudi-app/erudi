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
import os
import stat
import time
import uuid
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from src.agents import runner as runner_module
from src.agents.permissions import (
    KIND_COMMAND,
    MODE_ASK,
    MODE_AUTO,
    MODE_NEVER_ASK,
    PERMISSION_TOOLS,
    PermissionSettings,
    StepRow,
)
from src.agents.permission_middleware import NOT_AUTHORIZED, REFUSED_SHARED_ID
from src.agents.runner import AgentRunner, GenParams, TurnPermissions
from src.agents.tools import TurnToolContext
from src.core import config
from src.domains.conversations import workdirs
from src.engines.base_engine import BaseEngine
from src.launcher import runtime_paths as rp
from src.shell import mirrors
from src.shell.effects import IN_THE_TRASH, apply_created_changes
from src.shell.tool import NEEDS_OWN_STEP, NOT_APPLIED_CHANGED, ShellTurn, bash, refused_by_rule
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
        self.created: dict = {}  # path -> the identity of the agent's version
        self.texts: list = ["go"]  # what the user typed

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
        return dict(self.created)

    async def update_created_paths(self, conversation_id, add, remove, moves):
        self.created = apply_created_changes(self.created, add, remove, moves)

    async def user_texts(self, conversation_id):
        return list(self.texts)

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
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(text.encode())
        return folder / name


def _model(monkeypatch, *messages):
    model = ToolableFakeChatModel(messages=iter(list(messages)))
    monkeypatch.setattr(runner_module, "build_chat_model", lambda llm, **kw: model)


def _bash(command, call_id):
    return {"name": "bash", "args": {"command": command}, "id": call_id}


async def _turn(runner, shell, *, resume=None, question="go", tools=(bash,)):
    events = []
    try:
        async for e in runner.astream_text(
            llm=_Llm(),
            user_message=question,
            system_prompt="s",
            params=_PARAMS,
            thread_id="5",
            tools=list(tools),
            context=TurnToolContext(shell=shell.turn),
            permissions=TurnPermissions(5, shell.store),
            resume=resume,
            compaction_threshold=80,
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
    assert set(shell.store.created) == {"out", "out/a.txt"}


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


# ------------------------------------------------------------ review findings


def _fallback(monkeypatch):
    from src.shell import session as session_module

    monkeypatch.setattr(session_module, "probe_mode", lambda *a: session_module.MODE_FALLBACK)


async def test_the_fallback_reads_without_creating_the_folder(monkeypatch, home):
    # S8: the folder is made at the first write, in the fallback mode too.
    _fallback(monkeypatch)
    _model(monkeypatch, AIMessage(content="", tool_calls=[_bash("ls", "c1")]), AIMessage("ok"))
    shell = Shell(home, _Store())

    await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert not shell.folder.exists()


async def test_the_fallback_follows_a_cd_of_an_earlier_call(monkeypatch, home):
    # B3: after `cd dirA`, `echo x > a1.txt` overwrites dirA/a1.txt: it asks.
    _fallback(monkeypatch)
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("cd dirA", "c1")]),
        AIMessage(content="", tool_calls=[_bash("echo x > a1.txt", "c2")]),
    )
    shell = Shell(home, _Store())
    shell.user_file("dirA/a1.txt", "the user's")

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert events[-1]["t"] == "approval_request"
    assert (shell.folder / "dirA" / "a1.txt").read_text() == "the user's"


async def test_the_fallback_never_lets_a_command_write_a_name_erudi_reserves(
    monkeypatch, home, fake_trash
):
    # B2: no forged journal in the fallback mode, literal or computed.
    _fallback(monkeypatch)
    _model(
        monkeypatch,
        AIMessage(
            content="",
            tool_calls=[_bash("mkdir .erudi-apply-0123456789ab && echo '{}' > x", "c1")],
        ),
        AIMessage(content="", tool_calls=[_bash("d=.erudi-; mkdir ${d}apply-0123456789ab", "c2")]),
        AIMessage("done"),
    )
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    shell.user_file("keep.txt")
    checkpointer = InMemorySaver()

    await _turn(AgentRunner(checkpointer=checkpointer), shell)

    assert not [p for p in shell.folder.iterdir() if p.name.startswith(".erudi-apply-")]
    results = {m.tool_call_id: m.content for m in await _tool_results(checkpointer)}
    assert "reserved" in results["c1"] and "reserved" in results["c2"]


async def test_a_resumed_command_runs_where_the_shell_stood(monkeypatch, home, fake_trash):
    # S4: the resume keeps the run's `cd`, and deletes dirA/notes.txt.
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("cd dirA", "c1")]),
        AIMessage(content="", tool_calls=[_bash("rm notes.txt", "c2")]),
        AIMessage("Deleted."),
    )
    runner = AgentRunner(checkpointer=InMemorySaver())
    shell = Shell(home, _Store())
    notes = shell.user_file("dirA/notes.txt")
    card = (await _turn(runner, shell))[-1]
    assert card["calls"][0]["explanation"]["sentences"][0]["params"] == {"name": "dirA/notes.txt"}

    shell.store.answer(card["approval_id"], "approved")
    await _turn(runner, shell, resume={"approval_id": card["approval_id"]})

    assert not notes.exists()
    assert fake_trash.originals == [notes]


async def test_stop_during_the_apply_waits_for_it_to_finish_whole(monkeypatch, home):
    # S3: the apply is never cut, and the mirror is emptied only after it.
    import threading

    from src.shell import cow, session as session_module

    started, release = threading.Event(), threading.Event()
    real_apply = cow.apply
    order = []

    def slow_apply(*a, **kw):
        started.set()
        release.wait(5)
        out = real_apply(*a, **kw)
        order.append("applied")
        return out

    monkeypatch.setattr(session_module.cow, "apply", slow_apply)
    real_release = session_module.ShellSession._release_now

    async def recorded_release(self):
        order.append("released")
        await real_release(self)

    monkeypatch.setattr(session_module.ShellSession, "_release_now", recorded_release)
    _model(monkeypatch, AIMessage(content="", tool_calls=[_bash("echo hi > a.txt", "c1")]))
    shell = Shell(home, _Store())
    task = asyncio.ensure_future(_turn(AgentRunner(checkpointer=InMemorySaver()), shell))
    while not started.is_set():
        await asyncio.sleep(0.01)

    task.cancel()
    await asyncio.sleep(0.1)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert order[:2] == ["applied", "released"]
    assert (shell.folder / "a.txt").read_text() == "hi\n"
    assert set(shell.store.created) == {"a.txt"}
    assert not [p for p in shell.folder.iterdir() if p.name.startswith(".erudi-apply-")]


async def test_the_loop_stays_responsive_while_a_large_delete_is_measured(monkeypatch, home):
    # B4: the scan, the diff and the effects are off the event loop, and
    # linear. Thousands of deleted roots (one per file): the effects computed
    # on the loop, per path and per root, stalled it for seconds.
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("find . -name '*.txt' -delete", "c1")]),
        AIMessage("asked"),
    )
    shell = Shell(home, _Store())
    folder = workdirs.ensure_workdir(shell.workdir_id, ephemeral=False)
    for d in range(40):
        (folder / "big" / f"d{d}").mkdir(parents=True)
        for f in range(100):
            (folder / "big" / f"d{d}" / f"f{f}.txt").write_text("x")
    # The loop thread's own CPU time between two ticks, not the wall clock: a
    # loaded machine that gives the process no time is not a busy loop.
    gaps = []

    async def ticker():
        last = time.thread_time()
        while True:
            await asyncio.sleep(0.005)
            now = time.thread_time()
            gaps.append(now - last)
            last = now

    tick = asyncio.ensure_future(ticker())
    try:
        events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)
    finally:
        tick.cancel()
    assert events[-1]["t"] == "approval_request"
    assert len(events[-1]["calls"][0]["explanation"]["sentences"]) >= 1
    assert max(gaps) < 0.5, max(gaps)


def _with_known_metadata(path):
    """``path`` with a mode and an old date of its own; its ``stat``. A
    command's ``touch`` changes the date on every system, its ``chmod`` the
    mode where files have one (bashkit's does nothing on Windows)."""
    os.chmod(path, 0o644)
    os.utime(path, ns=(10**18, 10**18))
    return os.stat(path)


def _metadata(st):
    return st.st_mode, st.st_mtime_ns


async def test_a_refused_chmod_leaves_the_real_file_as_it_was(monkeypatch, home):
    # Nit: on a hard-link mirror a chmod reaches the shared inode at once;
    # a command not applied gives the file its mode and date back.
    from src.shell import session as session_module

    monkeypatch.setattr(session_module, "probe_mode", lambda *a: session_module.MODE_HARDLINKS)
    _model(
        monkeypatch, AIMessage(content="", tool_calls=[_bash("touch a.txt; chmod 600 a.txt", "c1")])
    )
    shell = Shell(home, _Store(rules={"files.create": "ask"}))
    path = shell.user_file("a.txt")
    before = _with_known_metadata(path)

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert events[-1]["t"] == "approval_request"
    assert _metadata(os.stat(path)) == _metadata(before)


async def test_a_settled_shell_card_never_runs_its_command(monkeypatch, home):
    # S6 (the reviewer's probe): Stop flips the row and closes the step; the
    # next turn does not run the bash call again and the file stays.
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("rm notes.md", "c1")]),
        AIMessage(content="Hello again."),
    )
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    store = _Store()
    shell = Shell(home, store)
    notes = shell.user_file("notes.md")
    reads = []
    original = store.call_row

    async def counted(*a):
        reads.append(a)
        return await original(*a)

    store.call_row = counted
    card = (await _turn(runner, shell))[-1]
    before = len(reads)

    store.answer(card["approval_id"], "refused")
    assert await runner.aclose_paused_turn(
        "5", frozenset({"c1"}), "Refused by the user.", "Request interrupted."
    )
    await _turn(runner, shell)

    assert notes.exists() and len(reads) == before
    tup = await checkpointer.aget_tuple({"configurable": {"thread_id": "5"}})
    assert [m.type for m in tup.checkpoint["channel_values"]["messages"]].count("tool") == 1


async def test_auto_reads_what_the_user_named_only_from_what_they_typed(monkeypatch, home):
    # S1: a name in the request's text the user did not type (an attached
    # document, a summary) is not "named by the user".
    _model(monkeypatch, AIMessage(content="", tool_calls=[_bash("rm mine.txt", "c1")]))
    shell = Shell(home, _Store(mode=MODE_AUTO))
    shell.user_file("mine.txt")
    shell.store.texts = ["clean up please"]

    events = await _turn(
        AgentRunner(checkpointer=InMemorySaver()), shell, question="[doc] remove mine.txt"
    )

    assert events[-1]["t"] == "approval_request"


async def test_auto_runs_on_a_file_the_user_typed(monkeypatch, home, fake_trash):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("rm mine.txt", "c1")]),
        AIMessage("done"),
    )
    shell = Shell(home, _Store(mode=MODE_AUTO))
    mine = shell.user_file("mine.txt")
    shell.store.texts = ["please delete mine.txt"]

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert [e.get("permission") for e in events if e["t"] == "tool_call"] == ["auto"]
    assert fake_trash.originals == [mine]


async def test_auto_asks_once_the_user_replaced_what_the_agent_wrote(monkeypatch, home):
    # S2: the agent wrote report.txt; the user saved their own version over
    # it (a new file at the same path): that one is the user's.
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("echo draft > report.txt", "c1")]),
        AIMessage("written"),
        AIMessage(content="", tool_calls=[_bash("rm report.txt", "c2")]),
    )
    runner = AgentRunner(checkpointer=InMemorySaver())
    shell = Shell(home, _Store(mode=MODE_AUTO))
    await _turn(runner, shell)
    report = shell.folder / "report.txt"
    saved = shell.folder / "report.txt.saving"
    saved.write_text("the user's edit")
    os.replace(saved, report)

    events = await _turn(runner, shell)

    assert events[-1]["t"] == "approval_request"
    assert report.read_text() == "the user's edit"


async def test_a_shell_turn_serializes_its_context_without_a_warning(monkeypatch, home):
    # The reviewer's nit: an untyped ToolRuntime made pydantic warn on every
    # shell turn (and fail under -W error).
    import warnings

    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("echo hi > a.txt", "c1")]),
        AIMessage("ok"),
    )
    shell = Shell(home, _Store())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)
    assert not [w for w in caught if "PydanticSerializationUnexpectedValue" in str(w.message)]


# ------------------------------------------------------------ with #921's final permission step


async def test_an_invented_tool_named_like_a_file_key_gets_the_unknown_tool_error(
    monkeypatch, home
):
    # A model cannot reach the files.* rules by naming a tool after them: no
    # row, no card, no rule; the tools node answers that the tool does not exist.
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[{"name": "files.delete", "args": {}, "id": "c1"}]),
        AIMessage("ok"),
    )
    checkpointer = InMemorySaver()
    shell = Shell(home, _Store())

    events = await _turn(AgentRunner(checkpointer=checkpointer), shell)

    assert "approval_request" not in [e["t"] for e in events]
    assert shell.store.rows == {}
    (result,) = await _tool_results(checkpointer)
    assert result.status == "error" and "files.delete" in result.content


async def test_a_refuse_rule_set_while_a_shell_card_waits_wins_at_the_resume(monkeypatch, home):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("rm notes.md", "c1")]),
        AIMessage("Refused."),
    )
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    shell = Shell(home, _Store())
    notes = shell.user_file("notes.md")
    card = (await _turn(runner, shell))[-1]

    shell.store.rules["files.delete"] = "refuse"
    shell.store.answer(card["approval_id"], "approved")
    events = await _turn(runner, shell, resume={"approval_id": card["approval_id"]})

    # The rules are read again at the resume: the delete the user allowed
    # once is refused by the rule set meanwhile, and the file stays.
    assert notes.read_text() == "the user's"
    (result,) = await _tool_results(checkpointer)
    # The action is named, not the shell, which stays usable.
    assert result.content == (
        "Refused: the user's permission settings do not allow deleting files here. "
        "Do not try it another way: tell the user."
    )
    assert "approval_request" not in [e["t"] for e in events]


async def test_calls_sharing_an_id_with_a_shell_call_are_all_refused(monkeypatch, home):
    # The shell may ask, and a card shows one call per id: every call under
    # an id a shell call shares is refused, nothing runs.
    _model(
        monkeypatch,
        AIMessage(
            content="",
            tool_calls=[_bash("rm notes.md", "dup"), _bash("echo x > new.txt", "dup")],
        ),
        AIMessage("Refused."),
    )
    checkpointer = InMemorySaver()
    shell = Shell(home, _Store())
    notes = shell.user_file("notes.md")

    events = await _turn(AgentRunner(checkpointer=checkpointer), shell)

    assert "approval_request" not in [e["t"] for e in events]
    assert notes.exists() and not (shell.folder / "new.txt").exists()
    results = await _tool_results(checkpointer)
    assert [r.content for r in results] == [REFUSED_SHARED_ID, REFUSED_SHARED_ID]


async def test_a_shell_call_where_the_shell_is_not_offered_never_runs(monkeypatch, home):
    # The shell decides its own calls only where it is offered: elsewhere a
    # call named bash is an unknown tool, with no row, no card and no command.
    from langchain_core.tools import tool

    @tool
    def echo(text: str) -> str:
        """Echo the text."""
        return text

    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("rm notes.md", "c1")]),
        AIMessage("ok"),
    )
    checkpointer = InMemorySaver()
    shell = Shell(home, _Store())
    notes = shell.user_file("notes.md")

    events = await _turn(AgentRunner(checkpointer=checkpointer), shell, tools=(echo,))

    assert "approval_request" not in [e["t"] for e in events]
    assert notes.exists() and shell.store.rows == {}
    (result,) = await _tool_results(checkpointer)
    assert result.status == "error" and "bash" in result.content


# ------------------------------------------------------------ Auto's scope: only new content


_LAUNDERING_CHAINS = {
    # A folder the agent made, the user's folder moved into it, then the folder deleted.
    "moved_into_a_created_folder": (
        {"photos/p1.jpg": "holiday"},
        ["mkdir box && mv photos box/", "rm -r box"],
        "holiday",
    ),
    # The user's file renamed onto a path of the agent's, then that path deleted.
    "renamed_onto_an_agent_path": (
        {"thesis.docx": "months of work"},
        ["echo x > agent.txt", "mv thesis.docx agent.txt", "rm agent.txt"],
        "months of work",
    ),
    # A folder of the agent's replaced by the user's, then deleted.
    "moved_onto_an_agent_folder": (
        {"photos/p1.jpg": "holiday"},
        ["mkdir backup && echo x > backup/a", "rm -r backup && mv photos backup", "rm -r backup"],
        "holiday",
    ),
}


def _texts_under(folder):
    return {p.read_text() for p in folder.rglob("*") if p.is_file()}


@pytest.mark.parametrize("mode", [MODE_AUTO, MODE_ASK])
@pytest.mark.parametrize("chain", sorted(_LAUNDERING_CHAINS))
async def test_nothing_of_the_user_s_goes_to_the_trash_without_a_card(
    monkeypatch, home, fake_trash, chain, mode
):
    # B1 (round 2): only new content joins what the agent created. An object
    # of the user's moved into a created folder, renamed onto an agent path or
    # put in place of an agent folder stays the user's: a card comes before it
    # goes to the Trash, in Auto as in Ask.
    files, commands, precious = _LAUNDERING_CHAINS[chain]
    _model(
        monkeypatch,
        *[AIMessage(content="", tool_calls=[_bash(c, f"c{i}")]) for i, c in enumerate(commands)],
        AIMessage("Done."),
    )
    # The moves themselves allowed, so that the card is the deletion's.
    store = _Store(mode=mode, rules={"files.move": "allow"})
    shell = Shell(home, store)
    for name, text in files.items():
        shell.user_file(name, text)

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert events[-1]["t"] == "approval_request"
    assert precious in _texts_under(shell.folder)
    assert not any(
        precious in Path(t).read_text() for _o, t in fake_trash.items if Path(t).is_file()
    )


@pytest.mark.parametrize("mode", [MODE_AUTO, MODE_ASK])
async def test_moving_the_users_file_asks_and_the_agents_own_does_not(
    monkeypatch, home, fake_trash, mode
):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("echo x > made.txt", "c0")]),
        AIMessage(content="", tool_calls=[_bash("mkdir d && mv made.txt d/ && mv d e", "c1")]),
        AIMessage(content="", tool_calls=[_bash("mv thesis.txt e/", "c2")]),
        AIMessage("Done."),
    )
    shell = Shell(home, _Store(mode=mode))
    thesis = shell.user_file("thesis.txt", "months of work")
    runner = AgentRunner(checkpointer=InMemorySaver())

    card = (await _turn(runner, shell))[-1]

    assert card["t"] == "approval_request"
    assert (shell.folder / "e" / "made.txt").exists() and thesis.exists()
    call = card["calls"][0]
    assert call["args"]["command"] == "mv thesis.txt e/" and call["tool_key"] == "files.move"
    assert call["explanation"]["sentences"] == [
        {"key": "moved_one", "params": {"name": "thesis.txt", "to": "e/thesis.txt"}}
    ]

    shell.store.answer(card["approval_id"], "approved")
    await _turn(runner, shell, resume={"approval_id": card["approval_id"]})
    assert (shell.folder / "e" / "thesis.txt").read_text() == "months of work"
    assert "e/thesis.txt" not in shell.store.created  # it stays the user's


async def test_a_folder_the_agent_made_asks_once_it_holds_the_users_file(monkeypatch, home):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("mkdir box && echo x > box/a", "c0")]),
        AIMessage("Done."),
    )
    shell = Shell(home, _Store())
    runner = AgentRunner(checkpointer=InMemorySaver())
    await _turn(runner, shell)
    (shell.folder / "box" / "thesis.txt").write_text("the user's")
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("mv box kept", "c1")]),
        AIMessage("Done."),
    )
    card = (await _turn(runner, shell))[-1]
    assert card["t"] == "approval_request"
    assert card["calls"][0]["explanation"]["sentences"] == [
        {"key": "moved_folder", "params": {"name": "box", "to": "kept", "count": 2}}
    ]


async def test_auto_moves_what_the_user_named_without_a_card(monkeypatch, home):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("mkdir old && mv photos old/", "c1")]),
        AIMessage("Done."),
    )
    store = _Store(mode=MODE_AUTO)
    store.texts = ['Range le dossier "photos" dans old']
    shell = Shell(home, store)
    shell.user_file("photos/p1.jpg", "p1")
    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)
    assert "approval_request" not in [e["t"] for e in events]
    assert (shell.folder / "old" / "photos" / "p1.jpg").read_text() == "p1"


async def test_a_move_approved_is_that_move_and_no_other(monkeypatch, home):
    """The same two files, the same two places, crossed: not what the card said."""
    command = "if [ -f flag ]; then mv a.txt y; mv b.txt x; else mv a.txt x; mv b.txt y; fi"
    _model(
        monkeypatch, AIMessage(content="", tool_calls=[_bash(command, "c1")]), AIMessage("Done.")
    )
    runner = AgentRunner(checkpointer=InMemorySaver())
    shell = Shell(home, _Store())
    a, b = shell.user_file("a.txt", "A"), shell.user_file("b.txt", "B")
    card = (await _turn(runner, shell))[-1]
    shell.user_file("flag", "1")
    shell.store.answer(card["approval_id"], "approved")
    await _turn(runner, shell, resume={"approval_id": card["approval_id"]})
    assert a.read_text() == "A" and b.read_text() == "B"


async def test_a_refused_chmod_then_delete_gives_the_real_file_its_mode_back(monkeypatch, home):
    # S2 (round 2): on a hard-link mirror a chmod reaches the shared inode;
    # a command not applied gives back the mode of every original it touched,
    # one it also deleted included.
    from src.shell import session as session_module

    monkeypatch.setattr(session_module, "probe_mode", lambda *a: session_module.MODE_HARDLINKS)
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("touch a.txt; chmod 000 a.txt && rm a.txt", "c1")]),
    )
    shell = Shell(home, _Store())
    path = shell.user_file("a.txt")
    before = _with_known_metadata(path)

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert events[-1]["t"] == "approval_request"
    assert _metadata(os.stat(path)) == _metadata(before)


async def test_a_chmod_then_move_not_applied_gives_the_real_file_its_mode_back(monkeypatch, home):
    from src.shell import session as session_module

    monkeypatch.setattr(session_module, "probe_mode", lambda *a: session_module.MODE_HARDLINKS)
    _model(
        monkeypatch,
        AIMessage(
            content="",
            tool_calls=[_bash("touch a.txt; chmod 600 a.txt && mv a.txt b.txt && rm c.txt", "c1")],
        ),
    )
    shell = Shell(home, _Store())
    path = shell.user_file("a.txt")
    shell.user_file("c.txt")
    before = _with_known_metadata(path)

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert events[-1]["t"] == "approval_request"
    assert _metadata(os.stat(path)) == _metadata(before)


async def test_a_trash_failure_after_the_renames_reports_what_was_applied(monkeypatch, home):
    # S3 (round 2): the creations are in the folder when the Trash fails; the
    # model is told what was applied and what waits, and the created set
    # follows what was applied.
    from src.utils import trash as trash_mod

    def refusing(path):
        raise OSError(5, "the Trash refused (simulated)")

    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("echo n > new.txt && rm old.txt", "c1")]),
        AIMessage("Done."),
    )
    checkpointer = InMemorySaver()
    store = _Store(mode=MODE_NEVER_ASK)
    shell = Shell(home, store)
    shell.user_file("old.txt")
    trash_mod.set_trash_override(refusing)

    await _turn(AgentRunner(checkpointer=checkpointer), shell)

    (result,) = await _tool_results(checkpointer)
    assert "Applied, except that 1 item(s)" in result.content and "old.txt" in result.content
    assert "Nothing that was there is lost" not in result.content
    assert (shell.folder / "new.txt").read_text() == "n\n"
    assert set(store.created) == {"new.txt"}


async def test_a_stop_gives_the_real_file_its_mode_back_once_the_command_returns(monkeypatch, home):
    # S2 (round 2): a stopped command is never applied; on a hard-link mirror
    # the chmod it made reached the real file, which gets its mode back.
    from src.shell import session as session_module

    monkeypatch.setattr(session_module, "probe_mode", lambda *a: session_module.MODE_HARDLINKS)
    _model(
        monkeypatch,
        AIMessage(
            content="",
            tool_calls=[_bash("touch a.txt; chmod 000 a.txt; sleep 2; chmod 000 a.txt", "c1")],
        ),
    )
    shell = Shell(home, _Store())
    path = shell.user_file("a.txt")
    before = _with_known_metadata(path)
    task = asyncio.ensure_future(_turn(AgentRunner(checkpointer=InMemorySaver()), shell))
    await asyncio.sleep(1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await mirrors.drain(timeout=10)
    assert _metadata(os.stat(path)) == _metadata(before)


# ------------------------------------------------------------ the fallback's allowlist


@pytest.mark.parametrize(
    "commands",
    [
        ["pwd() { echo /workspace; }; cd dirA", "echo x > a1.txt"],
        ["cd dir* && echo x > a1.txt"],
        ["CDPATH=/workspace/dirA; cd sub && echo x > s.txt"],
        ["sort -uo dirA/a1.txt /dev/null"],
        ["uniq - dirA/a1.txt < /dev/null"],
        ["echo x >&dirA/a1.txt"],
        ["cd dirA", "echo x > a1.txt"],
        ["echo x > new.txt"],
    ],
)
async def test_the_fallback_writes_nothing_without_a_card(monkeypatch, home, commands):
    # B2 (round 2): in the fallback mode only a proven read runs without
    # the rules; every write, a new file included, asks with the defaults.
    _fallback(monkeypatch)
    msgs = [AIMessage(content="", tool_calls=[_bash(c, f"c{i}")]) for i, c in enumerate(commands)]
    _model(monkeypatch, *msgs, AIMessage(content="Done."))
    shell = Shell(home, _Store())
    a1 = shell.user_file("dirA/a1.txt", "orig")
    s = shell.user_file("dirA/sub/s.txt", "orig")

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert events[-1]["t"] == "approval_request"
    assert (a1.read_text(), s.read_text()) == ("orig", "orig")
    assert not (shell.folder / "new.txt").exists()


async def test_after_an_approved_unproven_command_no_read_is_proven(monkeypatch, home):
    # B2 (round 2): an approved command may define a function that shadows
    # a command of the list: the instance proves nothing any more (bashkit's
    # analysis also reports the call of a defined function as dynamic).
    _fallback(monkeypatch)
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("cat() { echo x > dirA/a1.txt; }", "c1")]),
        AIMessage(content="", tool_calls=[_bash("cat dirA/a1.txt", "c2")]),
        AIMessage("Done."),
    )
    runner = AgentRunner(checkpointer=InMemorySaver())
    store = _Store()
    shell = Shell(home, store)
    a1 = shell.user_file("dirA/a1.txt", "orig")
    card = (await _turn(runner, shell))[-1]
    store.answer(card["approval_id"], "approved")

    events = await _turn(runner, shell, resume={"approval_id": card["approval_id"]})

    assert events[-1]["t"] == "approval_request"
    assert a1.read_text() == "orig"


async def test_the_fallback_reads_where_bashkit_stands_not_what_pwd_prints(monkeypatch, home):
    # B2 (round 2): the session reads the shell's own state.
    _fallback(monkeypatch)
    shell = Shell(home, _Store())
    shell.user_file("dirA/a1.txt", "orig")
    shell.turn.begin_run({})
    session = shell.turn.session
    measured = await session.measure("pwd() { echo /workspace; }; cd dirA")
    assert measured.effects.unknown
    await session.run_on_folder(measured, lambda path: None)
    assert session.pwd == "/workspace/dirA"


async def test_a_resume_whose_folder_is_gone_stands_where_the_shell_really_is(monkeypatch, home):
    # N3 (round 2): a cd back to a folder removed while the card waited
    # fails; the fallback mode then classifies from where the shell really
    # is, /workspace.
    _fallback(monkeypatch)
    shell = Shell(home, _Store())
    shell.user_file("keep.txt")
    shell.turn.begin_run({})
    session = shell.turn.session
    session.restore_pwd("/workspace/gone")
    await session.measure("ls")
    assert session.pwd == "/workspace"


@pytest.mark.parametrize(
    "command", ["find . {-delete,-print}", "find dirA {-exec,} rm {} +", "find . -dele?e"]
)
async def test_the_fallback_never_proves_what_a_brace_or_a_glob_expands(monkeypatch, home, command):
    # B1 (round 3): expansion happens after the check; with a file named
    # -delete in the folder, a glob becomes the option.
    _fallback(monkeypatch)
    _model(
        monkeypatch, AIMessage(content="", tool_calls=[_bash(command, "c1")]), AIMessage("Done.")
    )
    shell = Shell(home, _Store())
    a1 = shell.user_file("dirA/a1.txt", "months of work")
    shell.user_file("-delete", "x")

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert events[-1]["t"] == "approval_request"
    assert a1.read_text() == "months of work"


@pytest.mark.parametrize(
    "edit",
    [
        "sed -i 's/work/play/' thesis.txt",
        "echo more >> thesis.txt",
        "cp thesis.txt t && echo more >> t && mv t thesis.txt",
    ],
)
async def test_a_file_of_the_user_s_an_approved_edit_rewrote_stays_theirs(monkeypatch, home, edit):
    # S1 (round 3): a rewrite of the user's path is new content, but never
    # the agent's: the later delete still asks in Auto.
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash(edit, "c1")]),
        AIMessage("edited"),
        AIMessage(content="", tool_calls=[_bash("rm thesis.txt", "c2")]),
        AIMessage("Done."),
    )
    runner = AgentRunner(checkpointer=InMemorySaver())
    store = _Store(mode=MODE_AUTO)
    shell = Shell(home, store)
    thesis = shell.user_file("thesis.txt", "months of work")
    card = (await _turn(runner, shell))[-1]
    assert card["t"] == "approval_request"
    store.answer(card["approval_id"], "approved")
    await _turn(runner, shell, resume={"approval_id": card["approval_id"]})
    assert "thesis.txt" not in store.created

    events = await _turn(runner, shell)

    assert events[-1]["t"] == "approval_request"
    assert thesis.exists()


async def test_a_file_the_agent_created_and_rewrote_stays_the_agent_s(monkeypatch, home):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("echo a > notes.txt", "c1")]),
        AIMessage(content="", tool_calls=[_bash("echo b >> notes.txt", "c2")]),
        AIMessage("Done."),
    )
    store = _Store(mode=MODE_AUTO)
    shell = Shell(home, store)

    events = await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)

    assert "approval_request" not in [e["t"] for e in events]
    assert "notes.txt" in store.created


async def test_a_trash_failure_says_where_a_replaced_file_s_previous_version_waits(
    monkeypatch, home
):
    # N1 (round 3): what waits for a replaced file is its previous version,
    # in the apply folder; a deleted one waits at its place or there.
    from src.utils import trash as trash_mod

    def refusing(path):
        raise OSError(5, "the Trash refused (simulated)")

    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("rm -r photos && echo y > a.txt", "c1")]),
        AIMessage("Done."),
    )
    checkpointer = InMemorySaver()
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    shell.user_file("photos/p1.jpg", "holiday")
    shell.user_file("a.txt", "old a")
    trash_mod.set_trash_override(refusing)

    await _turn(AgentRunner(checkpointer=checkpointer), shell)

    (result,) = await _tool_results(checkpointer)
    assert "the previous version of a.txt" in result.content
    assert "photos" in result.content and "at its place or in .erudi-apply-" in result.content


async def test_a_shell_no_run_has_begun_on_refuses_its_calls(home):
    # N5 (round 3): fail closed, like the permission step: a path that offers
    # the shell without beginning a run executes nothing.
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    assert await shell.turn.call("touch a.txt", "c1", {}) == NOT_AUTHORIZED
    assert not (shell.folder / "a.txt").exists()
    shell.turn.end_run()


async def _stop_a_chmod(monkeypatch, shell, *, mode="000"):
    _model(
        monkeypatch,
        AIMessage(
            content="", tool_calls=[_bash(f"touch a.txt; chmod {mode} a.txt; sleep 2", "c1")]
        ),
    )
    task = asyncio.ensure_future(_turn(AgentRunner(checkpointer=InMemorySaver()), shell))
    await asyncio.sleep(1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_a_stopped_command_s_restore_never_undoes_a_later_applied_change(monkeypatch, home):
    # N2 (round 3): the restore runs when the stopped command returns; a
    # change a later answer applied meanwhile stays.
    from src.shell import session as session_module

    monkeypatch.setattr(session_module, "probe_mode", lambda *a: session_module.MODE_HARDLINKS)
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    path = shell.user_file("a.txt")
    before = _with_known_metadata(path)
    await _stop_a_chmod(monkeypatch, shell, mode="444")

    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("chmod 600 a.txt; touch a.txt", "c2")]),
        AIMessage("Done."),
    )
    await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)
    applied = os.stat(path)
    assert applied.st_mtime_ns != before.st_mtime_ns
    if os.name != "nt":
        assert stat.S_IMODE(applied.st_mode) == 0o600

    await mirrors.drain(timeout=10)
    assert _metadata(os.stat(path)) == _metadata(applied)


async def test_a_quit_restores_a_stopped_command_s_metadata_at_once(monkeypatch, home):
    # N2 (round 3): the shutdown's drain restores before the command returns.
    from src.shell import session as session_module

    monkeypatch.setattr(session_module, "probe_mode", lambda *a: session_module.MODE_HARDLINKS)
    shell = Shell(home, _Store())
    path = shell.user_file("a.txt")
    before = _with_known_metadata(path)
    await _stop_a_chmod(monkeypatch, shell)
    assert os.stat(path).st_mtime_ns != before.st_mtime_ns  # the touch reached it

    await mirrors.drain(timeout=0.1)

    assert _metadata(os.stat(path)) == _metadata(before)
    await mirrors.drain(timeout=10)


@pytest.mark.parametrize("mode", ["clone", "hardlinks"])
async def test_a_finished_answer_leaves_no_mirror(monkeypatch, home, mode):
    # bashkit keeps the folder it mounts open; Windows then refuses to delete
    # it: the run lets its instance go before its mirror.
    from src.shell import cow
    from src.shell import session as session_module

    if mode == "clone" and not cow.clone_supported():
        mode = "hardlinks"
    monkeypatch.setattr(session_module, "probe_mode", lambda *a: mode)
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("ls", "c1")]),
        AIMessage(content="", tool_calls=[_bash("mkdir d && echo x > d/n.txt", "c2")]),
        AIMessage("Done."),
    )
    shell = Shell(home, _Store())
    # A read-only file of the user's: Windows refuses to unlink any name of it.
    kept = shell.user_file("sub/read-only.txt", "mine")
    os.chmod(kept, 0o444)
    before = os.stat(kept)

    await _turn(AgentRunner(checkpointer=InMemorySaver()), shell)
    await mirrors.drain(timeout=10)

    assert list(mirrors.mirrors_root().iterdir()) == []
    assert (shell.folder / "d" / "n.txt").read_text() == "x\n"
    # The mirror's name of the file went, never the file nor its attributes.
    after = os.stat(kept)
    assert kept.read_text() == "mine" and _metadata(after) == _metadata(before)
    assert after.st_nlink == 1


async def test_the_start_sweep_deletes_a_mirror_that_holds_a_read_only_file(home):
    left = mirrors.new_mirror_dir()
    (left / "d").mkdir()
    (left / "d" / "f.txt").write_text("x")
    os.chmod(left / "d" / "f.txt", 0o444)

    assert mirrors.sweep_at_start() == 1

    assert not left.exists()


@pytest.mark.parametrize(
    "command",
    [
        "ln a.txt b.txt",
        "ln -s a.txt b.txt",
        "command ln a.txt b.txt",
        "ls; ln -sf a.txt b.txt || echo failed",
    ],
)
async def test_ln_fails_clearly_where_it_would_make_an_empty_file(monkeypatch, home, command):
    # On Windows bashkit's ln answers 0 and makes an empty file: the model
    # would believe in a link. Simulated on the other systems.
    from src.shell import session as session_module

    monkeypatch.setattr(session_module, "LINKS_WORK", False)
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash(command, "c1")]),
        AIMessage("Done."),
    )
    checkpointer = InMemorySaver()
    shell = Shell(home, _Store())
    shell.user_file("a.txt", "mine")

    await _turn(AgentRunner(checkpointer=checkpointer), shell)

    (result,) = await _tool_results(checkpointer)
    assert "ln: this shell makes no links on Windows" in result.content
    assert "failed" in result.content or not result.content.endswith("[exit code 0]")
    assert not os.path.lexists(shell.folder / "b.txt")


async def test_ln_makes_a_link_or_fails_never_an_empty_file(monkeypatch, home):
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("ln -s a.txt b.txt", "c1")]),
        AIMessage("Done."),
    )
    checkpointer = InMemorySaver()
    shell = Shell(home, _Store())
    shell.user_file("a.txt", "mine")

    await _turn(AgentRunner(checkpointer=checkpointer), shell)

    (result,) = await _tool_results(checkpointer)
    made = shell.folder / "b.txt"
    if result.content.endswith("[exit code 0]"):
        assert made.read_text() == "mine"
    else:
        assert not os.path.lexists(made)


@pytest.mark.parametrize("saved", ["longer than before", "the same!!"])
async def test_a_stop_never_puts_back_the_date_of_a_file_the_user_saved(monkeypatch, home, saved):
    # N2 (round 4): the user saves the file in place while the stopped
    # command still runs. Its new date stays; its mode, the command's doing,
    # goes back; a date the command itself set goes back too.
    from src.shell import session as session_module

    monkeypatch.setattr(session_module, "probe_mode", lambda *a: session_module.MODE_HARDLINKS)
    shell = Shell(home, _Store())
    path, other = shell.user_file("a.txt"), shell.user_file("other.txt")
    before = _with_known_metadata(path)
    other_before = _with_known_metadata(other)
    _model(
        monkeypatch,
        AIMessage(
            content="",
            tool_calls=[_bash("touch a.txt other.txt; chmod 640 a.txt other.txt; sleep 2", "c1")],
        ),
    )
    task = asyncio.ensure_future(_turn(AgentRunner(checkpointer=InMemorySaver()), shell))
    await asyncio.sleep(1.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.1)
    with open(path, "r+") as f:
        f.write(saved)
    mine = os.stat(path)

    await mirrors.drain(timeout=10)

    after = os.stat(path)
    assert after.st_mtime_ns == mine.st_mtime_ns != before.st_mtime_ns
    assert after.st_mode == before.st_mode
    assert _metadata(os.stat(other)) == _metadata(other_before)


# ------------------------------------------------------------ what is said of the effects


async def _results_of(monkeypatch, shell, *commands, answer=None):
    """The model's reads of ``commands``, one per step; ``answer``: what the
    user does on each card."""
    _model(
        monkeypatch,
        *[AIMessage(content="", tool_calls=[_bash(c, f"c{i}")]) for i, c in enumerate(commands)],
        AIMessage("Done."),
    )
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    events = await _turn(runner, shell)
    cards = []
    while events[-1]["t"] == "approval_request":
        cards.append(events[-1])
        shell.store.answer(events[-1]["approval_id"], answer)
        events = await _turn(runner, shell, resume={"approval_id": events[-1]["approval_id"]})
    return [m.content for m in await _tool_results(checkpointer)], cards


async def test_the_model_reads_which_files_a_command_changed(monkeypatch, home, fake_trash):
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    shell.user_file("notes.md", "a\n")
    shell.user_file("old/x.txt")
    results, _ = await _results_of(
        monkeypatch,
        shell,
        "ls",
        "mkdir out && echo hi > out/a.txt",
        "mv notes.md out/ && sed -i 's/hi/ho/' out/a.txt",
        "rm -r old",
        "sed -i 's/nothing/like it/' out/a.txt",
        "cat out/a.txt; ls gone",
    )
    for result, said in zip(
        results,
        [
            "none",
            "created out/ (1 file)",
            "changed out/a.txt; moved notes.md -> out/notes.md",
            "deleted old/ (1 file)",
            "none",
            "none",
        ],
        strict=True,
    ):
        assert f"[changed in /workspace: {said}]" in result.splitlines()
    # What was deleted, or replaced, can come back: by the user's hand alone.
    assert IN_THE_TRASH in results[2] and IN_THE_TRASH in results[3]
    assert not any(IN_THE_TRASH in results[i] for i in (0, 1, 4, 5))
    # The exit code stays the last line.
    assert all(r.splitlines()[-1].startswith("[exit code ") for r in results)


async def test_nothing_is_said_changed_that_was_not_applied(monkeypatch, home, fake_trash):
    from src.shell import cow

    shell = Shell(home, _Store())
    shell.user_file("notes.md")
    (refused,), _ = await _results_of(monkeypatch, shell, "rm notes.md", answer="refused")
    assert "[changed" not in refused

    def conflict(*args, **kwargs):
        raise cow.Conflict("saved meanwhile")

    monkeypatch.setattr(cow, "apply", conflict)
    shell = Shell(home, _Store())
    (failed,), _ = await _results_of(monkeypatch, shell, "echo x > n.txt")
    assert "Nothing was changed" in failed and "[changed" not in failed


async def test_a_command_without_a_copy_claims_no_changes(monkeypatch, home):
    from src.shell import session as session_module

    monkeypatch.setattr(session_module, "probe_mode", lambda *a: "fallback")
    shell = Shell(home, _Store(mode=MODE_NEVER_ASK))
    results, _ = await _results_of(monkeypatch, shell, "ls", "echo x > n.txt")
    assert "[changed in /workspace: none]" in results[0]
    assert "[changed" not in results[1]


async def test_the_card_of_a_folder_names_the_users_files_in_it(monkeypatch, home, fake_trash):
    """The undo that lost a file: the agent's own folder, holding the file
    the user asked it to put there."""
    shell = Shell(home, _Store(rules={"files.move": "allow"}))
    shell.user_file("report.txt")
    results, cards = await _results_of(
        monkeypatch,
        shell,
        "mkdir archive && echo x > archive/index.txt && mv report.txt archive/",
        "rm -rf archive",
        answer="approved",
    )
    (card,) = cards
    assert card["calls"][0]["explanation"]["sentences"] == [
        {"key": "deleted_folder", "params": {"name": "archive", "count": 2}},
        {"key": "users_files", "params": {"names": "archive/report.txt"}},
    ]
    assert IN_THE_TRASH in results[1]


@pytest.mark.parametrize(
    "since, applied",
    [("b.txt", False), (".env", False), (".DS_Store", True), ("in/Thumbs.db", True)],
)
async def test_a_file_put_in_the_folder_since_its_card_is_not_deleted_with_it(
    monkeypatch, home, fake_trash, since, applied
):
    """Theirs is not; what the system writes when they open it to look is no
    file of theirs, and does not undo their approval."""
    shell = Shell(home, _Store())
    shell.user_file("archive/a.txt")
    (shell.folder / "archive" / "in").mkdir()
    _model(
        monkeypatch,
        AIMessage(content="", tool_calls=[_bash("rm -r archive", "c1")]),
        AIMessage("Done."),
    )
    checkpointer = InMemorySaver()
    runner = AgentRunner(checkpointer=checkpointer)
    card = (await _turn(runner, shell))[-1]
    since = shell.user_file(f"archive/{since}")

    shell.store.answer(card["approval_id"], "approved")
    await _turn(runner, shell, resume={"approval_id": card["approval_id"]})

    (result,) = await _tool_results(checkpointer)
    assert (result.content == NOT_APPLIED_CHANGED) is not applied
    assert since.exists() is not applied and (fake_trash.items == []) is not applied


async def test_at_the_limit_of_steps_the_answer_says_what_was_done_stays(monkeypatch, home):
    """Each step moved a file: the line must not say nothing came of it, and
    the model reads the same when it is asked to go on."""
    steps = [
        AIMessage(content="", tool_calls=[_bash(f"echo {i} > {i}.txt", f"c{i}")])
        for i in range(runner_module.MAX_TOOL_HOPS + 1)
    ]
    _model(monkeypatch, *steps)
    checkpointer = InMemorySaver()
    shell = Shell(home, _Store())

    events = await _turn(AgentRunner(checkpointer=checkpointer), shell)

    assert events[-1]["curated_error"]["kind"] == "loop_limit"
    assert "kept" in events[-1]["text"]
    made = sorted(int(p.stem) for p in shell.folder.glob("*.txt"))
    assert made == list(range(runner_module.MAX_TOOL_HOPS))
    state = await checkpointer.aget({"configurable": {"thread_id": "5"}})
    assert state["channel_values"]["messages"][-1].text == events[-1]["text"]


def test_every_rule_of_the_shell_names_the_action_it_refuses():
    keys = [tool.key for tool in PERMISSION_TOOLS if tool.kind == KIND_COMMAND]
    assert len(keys) > 5
    for key in keys:
        assert "do not allow" in refused_by_rule([key])
