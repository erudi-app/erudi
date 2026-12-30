"""The conversations' work folders in the agent's home
(``src.domains.conversations.workdirs``).

A work folder is created at the first file the agent writes, marked with the
instance that created it, disposed of with its conversation (to the Trash;
permanently for an ephemeral one), and swept at start when its conversation
is gone. Nothing ever touches a folder another instance created, or one
without a readable marker. Every test runs in a home of its own and the
suite's fake Trash (``fake_trash``): the real ``~/.erudi`` and the real
Trash are never reached.
"""

import json
import os
import uuid

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.domains.conversations import workdirs
from src.domains.conversations.ephemeral import sweep_at_start
from src.domains.conversations.services import ConversationService
from src.launcher import runtime_paths as rp


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home of the test's own, and a data folder for the instance id."""
    folder = tmp_path / "agent-home"
    paths = rp.RuntimePaths(
        mode="dev",
        backend_root=tmp_path,
        data_dir=tmp_path / "data",
        log_dir=tmp_path / "logs",
        home_dir=folder,
    )
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(rp, "_RUNTIME_PATHS", paths)
    monkeypatch.setattr(workdirs, "_instance_id", None)
    return folder


def _foreign(folder, *, ephemeral=False):
    """A work folder another instance created."""
    folder.mkdir(parents=True)
    (folder / workdirs.MARKER_NAME).write_text(
        json.dumps(
            {"instance": str(uuid.uuid4()), "workdir_id": folder.name, "ephemeral": ephemeral}
        )
    )
    (folder / "theirs.txt").write_text("not ours")


class TestCreation:
    def test_nothing_exists_until_the_first_write(self, home):
        workdir_id = str(uuid.uuid4())
        assert workdirs.workdir_path(workdir_id) == home / "conversations" / workdir_id
        assert not home.exists()

    def test_the_folder_is_created_marked_in_a_home_marked_as_erudis(self, home):
        workdir_id = str(uuid.uuid4())

        folder = workdirs.ensure_workdir(workdir_id, ephemeral=False)

        assert folder.is_dir()
        assert (home / rp.OWNERSHIP_SENTINEL).is_file()
        marker = workdirs.read_marker(folder)
        assert marker == workdirs.WorkdirMarker(workdirs.instance_id(), workdir_id, False)
        # Created once: a second call keeps what is inside.
        (folder / "notes.txt").write_text("kept")
        assert workdirs.ensure_workdir(workdir_id, ephemeral=False) == folder
        assert (folder / "notes.txt").read_text() == "kept"

    def test_the_instance_id_is_written_once_in_the_data_folder(self, home, monkeypatch):
        first = workdirs.instance_id()
        monkeypatch.setattr(workdirs, "_instance_id", None)
        assert workdirs.instance_id() == first
        assert (home.parent / "data" / workdirs.INSTANCE_ID_FILE).read_text().strip() == first

    @pytest.mark.parametrize("bad", ["../escape", "a/b", "", "..", "not-a-uuid"])
    def test_an_id_that_is_not_a_uuid_names_no_folder(self, home, bad):
        with pytest.raises(ValueError):
            workdirs.workdir_path(bad)


class TestDispose:
    def test_a_deleted_conversations_folder_goes_to_the_trash(self, home, fake_trash):
        workdir_id = str(uuid.uuid4())
        folder = workdirs.ensure_workdir(workdir_id, ephemeral=False)
        (folder / "report.md").write_text("the agent's work")

        assert workdirs.dispose_workdir(workdir_id, ephemeral=False) == workdirs.DISPOSED_TRASHED

        assert not folder.exists()
        assert fake_trash.originals == [folder]
        trashed = fake_trash.items[0][1]
        assert (trashed / "report.md").read_text() == "the agent's work"

    def test_an_ephemeral_conversations_folder_is_gone_for_good(self, home, fake_trash):
        workdir_id = str(uuid.uuid4())
        folder = workdirs.ensure_workdir(workdir_id, ephemeral=True)
        (folder / "draft.txt").write_text("x")

        assert workdirs.dispose_workdir(workdir_id, ephemeral=True) == workdirs.DISPOSED_DELETED

        assert not folder.exists()
        assert fake_trash.items == []

    def test_a_symlink_inside_an_ephemeral_folder_is_removed_not_followed(
        self, home, tmp_path, fake_trash
    ):
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "precious.txt").write_text("the user's")
        workdir_id = str(uuid.uuid4())
        folder = workdirs.ensure_workdir(workdir_id, ephemeral=True)
        (folder / "link").symlink_to(outside, target_is_directory=True)

        workdirs.dispose_workdir(workdir_id, ephemeral=True)

        assert (outside / "precious.txt").read_text() == "the user's"

    def test_a_folder_never_written_is_nothing_to_do(self, home):
        assert (
            workdirs.dispose_workdir(str(uuid.uuid4()), ephemeral=False) == workdirs.DISPOSED_ABSENT
        )

    def test_another_instances_folder_is_left_in_place(self, home, fake_trash):
        workdir_id = str(uuid.uuid4())
        folder = home / "conversations" / workdir_id
        _foreign(folder)

        assert workdirs.dispose_workdir(workdir_id, ephemeral=True) == workdirs.DISPOSED_SKIPPED

        assert (folder / "theirs.txt").read_text() == "not ours"
        assert fake_trash.items == []

    def test_a_folder_without_its_marker_is_left_in_place(self, home):
        workdir_id = str(uuid.uuid4())
        folder = home / "conversations" / workdir_id
        folder.mkdir(parents=True)
        (folder / "x.txt").write_text("x")

        assert workdirs.dispose_workdir(workdir_id, ephemeral=True) == workdirs.DISPOSED_SKIPPED
        assert (folder / "x.txt").exists()


class TestSweep:
    def test_only_this_instances_orphans_are_disposed_of(self, home, fake_trash):
        kept = workdirs.ensure_workdir(str(uuid.uuid4()), ephemeral=False)
        orphan = workdirs.ensure_workdir(str(uuid.uuid4()), ephemeral=False)
        orphan_ephemeral = workdirs.ensure_workdir(str(uuid.uuid4()), ephemeral=True)
        foreign = home / "conversations" / str(uuid.uuid4())
        _foreign(foreign, ephemeral=True)
        unmarked = home / "conversations" / str(uuid.uuid4())
        unmarked.mkdir()
        stray = home / "conversations" / "not-a-workdir"
        stray.mkdir()

        counts = workdirs.sweep_orphans([kept.name])

        assert counts == {"trashed": 1, "deleted": 1, "failed": 0}
        assert kept.is_dir()
        assert fake_trash.originals == [orphan]
        assert not orphan_ephemeral.exists()
        assert (foreign / "theirs.txt").exists()
        assert unmarked.is_dir()
        assert stray.is_dir()

    def test_a_folder_the_trash_refuses_stays_for_the_next_start(self, home, monkeypatch):
        orphan = workdirs.ensure_workdir(str(uuid.uuid4()), ephemeral=False)

        def refuse(path):
            raise PermissionError("in use")

        monkeypatch.setattr(workdirs, "send_to_trash", refuse)

        assert workdirs.sweep_orphans([]) == {"trashed": 0, "deleted": 0, "failed": 1}
        assert orphan.is_dir()

    def test_no_home_is_nothing_to_sweep(self, home):
        assert workdirs.sweep_orphans([]) == {"trashed": 0, "deleted": 0, "failed": 0}
        assert not home.exists()


@pytest.mark.integration
class TestWithConversations:
    def test_every_conversation_gets_its_own_workdir_id(self, test_db_session, mock_llm):
        service = ConversationService(test_db_session, None)
        first = service.create_conversation(llm_id=mock_llm.id)
        second = service.create_conversation(llm_id=mock_llm.id)

        assert uuid.UUID(first.workdir_id) and uuid.UUID(second.workdir_id)
        assert first.workdir_id != second.workdir_id

    async def test_deleting_a_conversation_sends_its_folder_to_the_trash(
        self, home, test_db_session, mock_llm, fake_trash
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        folder = workdirs.ensure_workdir(conversation.workdir_id, ephemeral=False)

        await service.delete_conversation(conversation.id)

        assert fake_trash.originals == [folder]

    async def test_deleting_an_ephemeral_conversation_deletes_its_folder(
        self, home, test_db_session, mock_llm, fake_trash
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id, ephemeral=True)
        folder = workdirs.ensure_workdir(conversation.workdir_id, ephemeral=True)

        await service.delete_conversation(conversation.id)

        assert not folder.exists()
        assert fake_trash.items == []

    async def test_a_trash_failure_never_fails_the_delete(
        self, home, test_db_session, mock_llm, monkeypatch
    ):
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        folder = workdirs.ensure_workdir(conversation.workdir_id, ephemeral=False)

        def refuse(path):
            raise PermissionError("in use")

        monkeypatch.setattr(workdirs, "send_to_trash", refuse)

        await service.delete_conversation(conversation.id)

        # Left for the next start's sweep, which finds it orphaned.
        assert folder.is_dir()

    async def test_the_start_sweep_disposes_of_the_folders_left_without_a_conversation(
        self, home, test_db_session, mock_llm, fake_trash, monkeypatch
    ):
        import src.domains.conversations.ephemeral as ephemeral

        monkeypatch.setattr(ephemeral, "SessionLocal", lambda: _Unclosed(test_db_session))

        async def no_threads(db, checkpointer):
            return 0

        monkeypatch.setattr(ephemeral, "purge_orphan_threads", no_threads)
        service = ConversationService(test_db_session, InMemorySaver())
        conversation = service.create_conversation(llm_id=mock_llm.id)
        kept = workdirs.ensure_workdir(conversation.workdir_id, ephemeral=False)
        orphan = workdirs.ensure_workdir(str(uuid.uuid4()), ephemeral=False)

        await sweep_at_start(InMemorySaver())

        assert kept.is_dir()
        assert fake_trash.originals == [orphan]


class _Unclosed:
    """The test's session, which the sweep must not close."""

    def __init__(self, session):
        self._session = session

    def __getattr__(self, name):
        return getattr(self._session, name)

    def close(self):
        pass


class TestShellStartup:
    def test_recovery_goes_past_a_failing_folder_and_always_sweeps_the_mirrors(
        self, home, monkeypatch, caplog
    ):
        # S5: one WARNING per folder that fails; the others and the mirror
        # sweep still run.
        from src.shell import cow, mirrors, startup

        first = workdirs.ensure_workdir(str(uuid.uuid4()), ephemeral=False)
        second = workdirs.ensure_workdir(str(uuid.uuid4()), ephemeral=False)
        seen = []

        def recover(folder, trash):
            seen.append(folder)
            if len(seen) == 1:
                raise OSError("in use")
            return []

        monkeypatch.setattr(cow, "recover", recover)
        swept = []
        monkeypatch.setattr(mirrors, "sweep_at_start", lambda: swept.append(True) or 0)

        with caplog.at_level("WARNING"):
            startup.recover_at_start()

        assert sorted(seen) == sorted([first, second])
        assert swept == [True]
        assert len([r for r in caplog.records if r.levelname == "WARNING"]) == 1


class TestAtomicCreation:
    def test_a_folder_is_never_visible_without_its_marker(self, home, monkeypatch):
        # A crash between the folder and its marker leaves no unmarked folder
        # that would be reused forever and never disposed of.
        workdir_id = str(uuid.uuid4())

        def crash(*a, **k):
            raise OSError("disk full")

        monkeypatch.setattr(workdirs.os, "replace", crash)
        with pytest.raises(OSError):
            workdirs.ensure_workdir(workdir_id, ephemeral=False)
        assert not workdirs.workdir_path(workdir_id).exists()

    def test_two_creations_of_one_folder_never_share_a_draft(self, home, monkeypatch):
        # N4 (round 2): another creation of the same id finishing first leaves
        # this one's draft alone; the loser discards its own and returns.
        workdir_id = str(uuid.uuid4())
        real_replace = os.replace
        raced = []

        def racing(src, dst):
            if not raced:
                raced.append(True)
                workdirs.ensure_workdir(workdir_id, ephemeral=False)
            return real_replace(src, dst)

        monkeypatch.setattr(workdirs.os, "replace", racing)
        folder = workdirs.ensure_workdir(workdir_id, ephemeral=False)
        assert workdirs.read_marker(folder).workdir_id == workdir_id
        assert [p.name for p in (home / "conversations").iterdir()] == [workdir_id]

    def test_the_sweep_removes_a_creation_a_crash_left(self, home):
        workdir_id = str(uuid.uuid4())
        left = home / "conversations" / f".creating-{workdir_id}"
        left.mkdir(parents=True)
        (left / workdirs.MARKER_NAME).write_text(
            json.dumps(
                {"instance": workdirs.instance_id(), "workdir_id": workdir_id, "ephemeral": False}
            )
        )

        workdirs.sweep_orphans([])

        assert not left.exists()


def test_an_ephemeral_folder_with_read_only_entries_is_deleted_for_good(home):
    # Windows refuses to unlink a read-only file; macOS and Linux, a file of
    # a folder that cannot be written.
    workdir_id = str(uuid.uuid4())
    folder = workdirs.ensure_workdir(workdir_id, ephemeral=True)
    (folder / "d").mkdir()
    (folder / "d" / "f.txt").write_text("x")
    (folder / "read-only.txt").write_text("x")
    os.chmod(folder / "read-only.txt", 0o444)
    os.chmod(folder / "d", 0o555)

    assert workdirs.dispose_workdir(workdir_id, ephemeral=True) == workdirs.DISPOSED_DELETED
    assert not folder.exists()
