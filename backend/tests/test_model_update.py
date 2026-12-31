"""Updating an installed model to its newer release (#560,
``src.domains.llms.model_update``): the preview, the start, the move, the old
model's deletion, and what each interruption leaves."""

import asyncio
import contextlib
import errno
import logging
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from src.core import config
from src.core.exceptions import EngineException
from src.database.seed import Job_Cleanup_Service
from src.domains.conversations.turns import conversation_turns
from src.domains.llms import endpoints as llm_endpoints
from src.domains.llms import model_update, update_runner, update_steps
from src.domains.llms import repository as llm_repository
from src.domains.llms import services as llm_services
from src.domains.llms.repository import Download_Job_Repository, Llm_Repository
from src.engines.base_engine import ModelRef
from src.entities.Conversation import Conversation
from src.entities.DownloadJob import DownloadJobModel
from src.entities.HardwareProfile import HardwareProfile
from src.entities.KnowledgeBase import KnowledgeBase
from src.entities.Llm import Llm
from src.entities.Message import Message
from src.entities.ModelDefaults import ModelDefaults
from src.entities.ToolApproval import ToolApproval

OLD_REPO, NEW_REPO = "Qwen/Qwen3-4B", "Qwen/Qwen3.5-4B"
GB = 1024**3
LONG_AGO = datetime(2026, 1, 2, 3, 4, 5)


class _Engine:
    """The engine an update meets: one generation lock, one loaded child, and
    capabilities read from marker files of the model's folder."""

    __name__ = "Fake_Engine"

    def __init__(self):
        self._model_id = None
        self.serving = None  # the weights folder the child runs on
        self.lock = asyncio.Lock()
        self.cleaned_with_weights = None
        self.tools = True  # what the installed model's tool capability reads
        self.incomplete = None  # why its files would not load
        self.guards = []

    def assert_complete_artifact(self, _path):
        if self.incomplete:
            raise EngineException(message=self.incomplete)

    def serves_other_weights(self, link):
        return self.serving is not None and Path(self.serving) != Path(link)

    def validate_local_artifact(self, path):
        if not (Path(path) / "model.gguf").exists():
            raise ValueError("no weights file")

    def compute_supports_tools(self, _path):
        return self.tools

    def compute_wire_tools(self, _path):
        return self.tools

    def model_supports_vision(self, path):
        return (Path(path) / "vision").exists()

    @contextlib.asynccontextmanager
    async def generation_guard(self, holder=None, **kwargs):
        async with self.lock:
            self.guards.append((holder.kind, kwargs))
            yield

    def serves_artifact_under(self, link):
        return self.serving is not None and Path(self.serving) == Path(link)

    def adopt_loaded_model(self, llm_id, link):
        if self._model_id == llm_id or not self.serves_artifact_under(link):
            return False
        self._model_id = llm_id
        return True

    def cleanup(self):
        self.cleaned_with_weights = Path(self.serving, "model.gguf").exists()
        self._model_id = self.serving = None


class _World:
    def __init__(self, db, root, monkeypatch):
        self.db, self.root = db, root
        self.engine = _Engine()
        self.files = ["model.gguf"]  # what the download brings
        self.during_download = None
        self.downloads = 0
        monkeypatch.setattr(config, "LLM_DIR", root)
        monkeypatch.setattr(config, "LLM_Engine", self.engine)
        # The sessions the background steps open, on the test's transaction.
        self.sessions = sessionmaker(
            bind=db.connection(), autoflush=False, join_transaction_mode="create_savepoint"
        )
        monkeypatch.setattr(llm_endpoints, "SessionLocal", self.sessions)
        monkeypatch.setattr(update_runner, "SessionLocal", self.sessions)
        monkeypatch.setattr(update_runner, "RETRY_DELAYS_S", (0.0, 0.0), raising=False)
        monkeypatch.setattr(llm_endpoints, "download_llm", self._download)
        monkeypatch.setattr(model_update, "_free_disk_bytes", lambda: 100 * GB)
        db.add(
            HardwareProfile(
                backend_type="cpu",
                cpu_model="Test CPU",
                total_memory_gb=32.0,
                available_memory_gb=16.0,
                disk_total_gb=512.0,
                disk_available_gb=256.0,
                global_inference_score=40.0,
                global_inference_label="Medium",
                cpu_score=50.0,
                memory_score=60.0,
                architecture="x86_64",
                system_platform="Linux",
            )
        )
        self.new_row = self.catalog(NEW_REPO, 3 * GB, temperature=0.6)
        self.old = self.installed(OLD_REPO, 2 * GB, temperature=0.7)
        db.commit()
        self.old_id, self.old_dir = self.old.id, Path(self.old.link)

    async def _download(self, *, final_save_dir, job_id, **_kwargs):
        self.downloads += 1
        if self.during_download is not None:
            self.during_download(job_id)
        self.write(Path(final_save_dir))

    def write(self, folder, files=None):
        folder.mkdir(parents=True, exist_ok=True)
        for name in files or self.files:
            (folder / name).write_bytes(b"weights")

    def _row(self, repo, size, temperature, **extra):
        row = Llm(
            name=repo.split("/")[1],
            type="qwen",
            param_size=4.0,
            quantized=True,
            artifact_size_bytes=size,
            model_metadata=f"Model ID: {repo}",
            generation_hints={
                "generation_config": {"temperature": temperature},
                "source_stage": "base_generation_config",
            },
            catalog_facts={
                "base_repo": repo,
                "moe": False,
                "params_total_b": 4.0,
                "release_date": "2026-02-01T00:00:00+00:00",
            },
            **extra,
        )
        self.db.add(row)
        self.db.flush()
        return row

    def catalog(self, repo, size, temperature=0.6):
        link = f"q/{repo.split('/')[1]}-GGUF"
        return self._row(repo, size, temperature, local=0, link=link)

    def installed(self, repo, size, temperature=0.7, files=("model.gguf",)):
        row = self._row(repo, size, temperature, local=1, supports_tools=False)
        self.write(self.root / str(row.id), files)
        row.link = str(self.root / str(row.id))
        return row

    def assistant(self, base):
        kb = KnowledgeBase()
        self.db.add(kb)
        self.db.flush()
        row = Llm(
            name="Reports",
            description="mine",
            local=1,
            type="qwen",
            link=base.link,
            is_attached_to_kb=True,
            kb_id=kb.id,
        )
        self.db.add(row)
        self.db.commit()
        return row

    def conversation(self, llm, **values):
        values = {"temperature": 0.7, "top_p": 0.95, **values}
        row = Conversation(llm_id=llm.id, name="c", updated_at=LONG_AGO, **values)
        self.db.add(row)
        self.db.commit()
        return row

    def job(self, status, update_state, *, keep_old=False, weights=True):
        """An update job as a stopped app leaves it, its new model on disk."""
        new = self._row(NEW_REPO, 3 * GB, 0.6, local=1 if status == "completed" else 2)
        new.link = str(self.root / str(new.id))
        if weights:
            self.write(Path(new.link))
        job = DownloadJobModel(
            remote_model_id="1",
            remote_model_link="q/new",
            local_model_id=new.id,
            final_local_model_link=new.link,
            status=status,
            update_of_llm_id=self.old_id,
            update_keep_old=keep_old,
            update_state=update_state,
        )
        self.db.add(job)
        self.db.commit()
        return job

    def new_model(self):
        return self.db.query(Llm).filter(Llm.local != 0, Llm.name == NEW_REPO.split("/")[1]).one()

    def state(self, job_id):
        self.db.expire_all()
        return self.db.get(DownloadJobModel, job_id).update_state

    def card(self, conversation_id):
        message = Message(conversation_id=conversation_id, sender="llm", content="x")
        self.db.add(message)
        self.db.flush()
        self.db.add(
            ToolApproval(
                id="a" * 36,
                approval_id="b" * 36,
                conversation_id=conversation_id,
                assistant_message_id=message.id,
                message_id="m",
                tool_call_id="t",
                tool_name="shell",
                tool_key="shell.run",
                status="pending",
            )
        )
        self.db.commit()

    def old_is_untouched(self, conversation):
        self.db.expire_all()
        assert self.db.get(Llm, self.old_id) is not None
        assert (self.old_dir / "model.gguf").exists()
        assert conversation.llm_id == self.old_id
        assert conversation.temperature == 0.7
        return True


@pytest.fixture
def world(test_db_session, tmp_path, monkeypatch):
    # A turn a failed test left open would be waited for by the next ones.
    monkeypatch.setattr(conversation_turns, "_open", {})
    return _World(test_db_session, tmp_path, monkeypatch)


@pytest.fixture
async def waiting(monkeypatch):
    """Set once the update waits for the turns open at that moment: the ones
    registered later are not among them."""
    begun, wait_current = asyncio.Event(), conversation_turns.wait_current

    async def wait():
        begun.set()
        await wait_current()

    monkeypatch.setattr(conversation_turns, "wait_current", wait)
    return begun


@pytest.fixture
def settled(monkeypatch):
    """The cards the update has refused, the thread's own closure left out."""
    from src.domains.conversations.services import ConversationService

    done = []

    async def settle(self, conversation_id, cause):
        self.db.query(ToolApproval).filter(ToolApproval.conversation_id == conversation_id).update(
            {"status": "refused"}
        )
        self.db.commit()
        done.append((conversation_id, cause))

    monkeypatch.setattr(ConversationService, "settle_approval_for", settle)
    return done


def _start(client, world, **body):
    return client.post(
        f"/erudi/llms/{world.old_id}/update", json={"target_base_repo": NEW_REPO, **body}
    )


def _reason(response):
    assert response.status_code == 409, response.text
    return response.json()["error"]["detail"]["reason"]


def _status(client, response):
    assert response.status_code == 200, response.text
    return client.get(f"/erudi/llms/downloads/{response.json()['id']}/status").json()


# ============ Preview ============


def test_the_preview_says_what_the_update_does(client, world):
    assistant = world.assistant(world.old)
    world.conversation(world.old)
    world.conversation(world.old)
    world.conversation(world.old, ephemeral=True)
    world.conversation(assistant)

    response = client.get(f"/erudi/llms/{world.old_id}/update")

    assert response.status_code == 200
    assert response.json() == {
        "llm_id": world.old_id,
        "name": "Qwen3-4B",
        "target": {
            "llm_id": world.new_row.id,
            "name": "Qwen3.5-4B",
            "base_repo": NEW_REPO,
            "release_date": "2026-02-01T00:00:00+00:00",
            "artifact_size_bytes": 3 * GB,
        },
        "to_download": True,
        "size_difference_bytes": GB,
        "conversation_count": 2,
        "assistant_count": 1,
        "assistant_conversation_count": 1,
        "disk_free_bytes": 100 * GB,
        "disk_required_bytes": 4 * GB,
        "enough_disk": True,
    }


def test_there_is_nothing_to_preview_without_a_release_to_download(client, world):
    assistant = world.assistant(world.old)
    assert client.get("/erudi/llms/999999/update").status_code == 404
    assert _reason(client.get(f"/erudi/llms/{assistant.id}/update")) == "no_update"
    assert _reason(client.get(f"/erudi/llms/{world.new_row.id}/update")) == "no_update"
    installed = world.installed(NEW_REPO, 3 * GB)
    world.db.commit()
    assert _reason(client.get(f"/erudi/llms/{installed.id}/update")) == "no_update"
    # The newer release is already there: nothing to download for the old one.
    assert _reason(client.get(f"/erudi/llms/{world.old_id}/update")) == "no_update"


# ============ Refused starts ============


def test_a_start_that_no_longer_matches_the_confirmation_is_refused(client, world):
    newer = world.catalog("Qwen/Qwen3.6-4B", 3 * GB)
    world.db.commit()

    response = _start(client, world)

    assert _reason(response) == "target_changed"
    preview = response.json()["error"]["detail"]["preview"]
    assert preview["target"]["llm_id"] == newer.id
    assert world.downloads == 0
    assert world.db.query(DownloadJobModel).count() == 0


def test_a_second_start_is_refused_while_a_download_runs(client, world, monkeypatch):
    monkeypatch.setattr(llm_endpoints, "_run_download_task", lambda *args: None)

    other = world.installed("google/gemma-3-4b-it", 2 * GB)
    world.catalog("google/gemma-4-4b-it", 3 * GB)
    world.db.commit()

    assert _start(client, world).status_code == 200
    assert _reason(_start(client, world)) == "updating"
    response = client.post(
        f"/erudi/llms/{other.id}/update", json={"target_base_repo": "google/gemma-4-4b-it"}
    )
    assert _reason(response) == "download_running"
    assert world.db.query(DownloadJobModel).count() == 1


def test_a_start_without_room_on_the_disk_is_refused(client, world, monkeypatch):
    monkeypatch.setattr(model_update, "_free_disk_bytes", lambda: 4 * GB - 1)

    response = _start(client, world)

    assert _reason(response) == "disk_full"
    assert response.json()["error"]["detail"]["disk_required_bytes"] == 4 * GB
    assert world.db.query(DownloadJobModel).count() == 0


# ============ The whole update ============


def test_an_update_moves_everything_then_deletes_the_old_model(client, world):
    assistant = world.assistant(world.old)
    plain = world.conversation(world.old, reasoning_effort="high")
    tuned = world.conversation(world.old, temperature=0.33)
    kb_chat = world.conversation(assistant)
    world.db.add(
        ModelDefaults(llm_id=world.old_id, temperature=0.1, custom_prompt="Be brief", top_p=0.5)
    )
    world.db.commit()
    seen = {}

    def during(_job_id):
        seen["untouched"] = world.old_is_untouched(plain)

    world.during_download = during

    job = _status(client, _start(client, world))

    assert seen["untouched"]
    assert job["status"] == "completed"
    assert job["update"] == {
        "old_llm_id": None,
        "keep_old": False,
        "state": "done",
        "error_code": None,
    }
    world.db.expire_all()
    new = world.new_model()
    assert plain.llm_id == tuned.llm_id == new.id
    # The recommended sampling follows the model, the user's own stays.
    assert (plain.temperature, tuned.temperature, kb_chat.temperature) == (0.6, 0.33, 0.6)
    assert plain.reasoning_effort == "high"
    # An update is no activity: the history keeps its order.
    assert plain.updated_at == tuned.updated_at == kb_chat.updated_at == LONG_AGO
    assert kb_chat.llm_id == assistant.id
    assert (assistant.name, assistant.description, assistant.link) == ("Reports", "mine", new.link)
    assert assistant.supports_tools is True
    defaults = world.db.get(ModelDefaults, new.id)
    assert (defaults.custom_prompt, defaults.temperature, defaults.top_p) == (
        "Be brief",
        None,
        None,
    )
    assert world.db.get(Llm, world.old_id) is None
    assert not world.old_dir.exists()
    assert (Path(new.link) / "model.gguf").exists()


def test_the_old_model_is_kept_on_request(client, world):
    world.db.add(ModelDefaults(llm_id=world.old_id, custom_prompt="Be brief"))
    conversation = world.conversation(world.old)

    job = _status(client, _start(client, world, keep_old=True))

    assert job["update"] == {
        "old_llm_id": world.old_id,
        "keep_old": True,
        "state": "done",
        "error_code": None,
    }
    world.db.expire_all()
    assert conversation.llm_id == world.new_model().id
    assert (world.old_dir / "model.gguf").exists()
    assert world.db.get(ModelDefaults, world.old_id).custom_prompt == "Be brief"


def test_the_loaded_old_model_is_unloaded_before_its_files_go(client, world):
    world.engine._model_id, world.engine.serving = world.old_id, str(world.old_dir)

    _status(client, _start(client, world))

    assert world.engine.cleaned_with_weights is True
    assert not world.old_dir.exists()


def test_a_child_loaded_for_an_assistant_stops_answering_for_it(client, world):
    """The child is keyed by id: kept under the assistant's, it would answer
    its next turn with the old weights."""
    assistant = world.assistant(world.old)
    world.engine._model_id, world.engine.serving = assistant.id, str(world.old_dir)

    _status(client, _start(client, world, keep_old=True))

    assert world.engine._model_id == world.old_id


def test_a_card_asked_under_the_old_model_is_refused(client, world, settled):
    conversation = world.conversation(world.old)
    world.card(conversation.id)
    _status(client, _start(client, world))

    assert settled == [(conversation.id, "model_change")]


def test_an_update_never_takes_image_input_away(client, world, caplog):
    """The catalog says nothing of the old model's images; its files do."""
    (world.old_dir / "vision").write_bytes(b"")
    assert _reason(client.get(f"/erudi/llms/{world.old_id}/update")) == "no_update"

    # The base release reads images, the quant that was downloaded does not.
    world.new_row.catalog_facts = {**world.new_row.catalog_facts, "multimodal": True}
    conversation = world.conversation(world.old)

    job = _status(client, _start(client, world))

    assert job["status"] == "completed"
    assert job["update"]["state"] == "not_applied"
    assert job["update"]["error_code"] == "loses_images"
    assert world.old_is_untouched(conversation)
    assert "not applied (code=loses_images)" in caplog.text


# ============ Interruptions ============


def test_a_cancelled_download_leaves_the_old_model_as_it_was(client, world, monkeypatch):
    monkeypatch.setattr(llm_services, "CANCEL_STOP_WAIT_SECONDS", 0.01)
    conversation = world.conversation(world.old)

    def cancel(job_id):
        with world.sessions() as db:
            llm_services.cancel_download_job(
                job_id, Download_Job_Repository(db), Llm_Repository(db), db
            )
        raise llm_services.DownloadCancelled()

    world.during_download = cancel

    job = _status(client, _start(client, world))

    assert job["status"] == "cancelled"
    assert job["update"]["state"] == "not_applied"
    assert world.old_is_untouched(conversation)
    assert world.db.query(Llm).filter(Llm.local != 0).count() == 1


def test_a_failed_download_leaves_the_old_model_as_it_was(client, world):
    conversation = world.conversation(world.old)

    def full(_job_id):
        raise OSError(errno.ENOSPC, "No space left on device")

    world.during_download = full

    job = _status(client, _start(client, world))

    assert (job["status"], job["error_code"]) == ("failed", "disk_full")
    assert job["update"]["state"] == "not_applied"
    assert world.old_is_untouched(conversation)
    # It can be tried again.
    world.during_download = None
    assert _status(client, _start(client, world))["update"]["state"] == "done"


@pytest.mark.parametrize("status", ["running", "completed"])
def test_a_stop_before_the_move_is_finished_at_the_next_start(world, status):
    """The files are whole; the job may not have been marked completed."""
    assistant = world.assistant(world.old)
    conversation = world.conversation(world.old)
    job = world.job(status, "pending")
    new_id = job.local_model_id

    Job_Cleanup_Service(world.db).cleanup_all_unfinished_jobs()
    assert update_steps.finish_updates_at_start(world.db) == 1

    world.db.expire_all()
    assert (job.status, job.update_state) == ("completed", "done")
    assert conversation.llm_id == new_id
    assert assistant.link == world.db.get(Llm, new_id).link
    assert world.db.get(Llm, world.old_id) is None
    assert not world.old_dir.exists()
    assert update_steps.finish_updates_at_start(world.db) == 0


def test_a_stop_during_the_download_drops_the_update_at_the_next_start(world):
    conversation = world.conversation(world.old)
    job = world.job("running", "pending", weights=False)

    Job_Cleanup_Service(world.db).cleanup_all_unfinished_jobs()
    assert update_steps.finish_updates_at_start(world.db) == 0

    assert world.old_is_untouched(conversation)
    assert (job.status, job.error_code) == ("failed", "interrupted")
    assert job.update["state"] == "not_applied"


def test_a_stop_before_the_deletion_is_finished_at_the_next_start(world):
    job = world.job("completed", "moved")
    # Opened on the old model while it was still listed.
    late = world.conversation(world.old)

    assert update_steps.finish_updates_at_start(world.db) == 1

    world.db.expire_all()
    assert late.llm_id == job.local_model_id
    assert job.update_state == "done"
    assert not world.old_dir.exists()


def test_the_old_model_is_kept_when_the_new_one_is_gone(world):
    conversation = world.conversation(world.old)
    job = world.job("completed", "moved")
    world.db.delete(world.db.get(Llm, job.local_model_id))
    world.db.commit()

    update_steps.finish_updates_at_start(world.db)

    assert world.old_is_untouched(conversation)
    assert (job.update_state, job.update_error_code) == ("not_applied", "new_model_missing")


class _FailingMove:
    """``_move_dependents`` that fails after its writes, ``times`` times."""

    def __init__(self, monkeypatch, times):
        self.real, self.left, self.calls = update_steps._move_dependents, times, 0
        monkeypatch.setattr(update_steps, "_move_dependents", self)

    def __call__(self, *args, **kwargs):
        self.calls += 1
        result = self.real(*args, **kwargs)
        if self.left > 0:
            self.left -= 1
            raise RuntimeError("database gone")
        return result


def test_a_move_that_fails_at_the_start_changes_nothing_and_says_so(world, monkeypatch, caplog):
    conversation = world.conversation(world.old)
    job = world.job("completed", "pending")
    _FailingMove(monkeypatch, 1)

    assert update_steps.finish_updates_at_start(world.db) == 0

    assert world.old_is_untouched(conversation)
    assert (job.update_state, job.update_error_code) == ("not_applied", "move_failed")
    assert [r.levelno for r in caplog.records if "not finished" in r.message] == [logging.ERROR]


def test_a_move_that_fails_once_is_tried_again_at_once(client, world, monkeypatch, caplog):
    conversation = world.conversation(world.old)
    _FailingMove(monkeypatch, 1)

    assert _status(client, _start(client, world))["update"]["state"] == "done"

    world.db.expire_all()
    assert conversation.llm_id == world.new_model().id
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_a_move_that_keeps_failing_can_be_finished_without_a_download(client, world, monkeypatch):
    conversation = world.conversation(world.old)
    move = _FailingMove(monkeypatch, 3)

    job = _status(client, _start(client, world, keep_old=True))

    assert move.calls == 3
    assert (job["status"], job["update"]["state"]) == ("completed", "not_applied")
    assert job["update"]["error_code"] == "move_failed"
    assert world.old_is_untouched(conversation)
    new = world.new_model()
    # The page offers it again, on the model already installed.
    rows = {row["id"]: row for row in client.get("/erudi/llms/local").json()}
    assert rows[world.old_id]["update"]["state"] == "available"
    assert rows[world.old_id]["update"]["target"]["llm_id"] == new.id
    preview = client.get(f"/erudi/llms/{world.old_id}/update").json()
    assert preview["to_download"] is False
    assert (preview["target"]["base_repo"], preview["enough_disk"]) == (NEW_REPO, True)
    assert preview["disk_required_bytes"] is None
    assert _reason(_start(client, world, target_base_repo="q/other")) == "target_changed"

    again = _start(client, world)

    assert again.json()["id"] == job["id"]
    assert _status(client, again)["update"]["state"] == "done"
    assert world.downloads == 1
    world.db.expire_all()
    assert conversation.llm_id == new.id
    assert world.db.get(Llm, world.old_id) is None  # keep_old is the last answer


def test_an_old_model_whose_move_failed_can_be_deleted(client, world, monkeypatch):
    _FailingMove(monkeypatch, 3)
    _status(client, _start(client, world))

    assert client.delete(f"/erudi/llms/{world.old_id}").status_code == 200


def test_a_deletion_that_keeps_failing_is_left_to_the_user_or_the_next_start(
    client, world, monkeypatch
):
    real = update_steps.delete_model

    def refused(*_args):
        raise OSError("in use")

    monkeypatch.setattr(update_steps, "delete_model", refused)

    job = _status(client, _start(client, world))

    assert (job["update"]["state"], job["update"]["error_code"]) == ("moved", "delete_failed")
    monkeypatch.setattr(update_steps, "delete_model", real)
    assert update_steps.finish_updates_at_start(world.db) == 1
    world.db.expire_all()
    row = world.db.get(DownloadJobModel, job["id"])
    assert (row.update_state, row.update_error_code) == ("done", None)
    assert not world.old_dir.exists()


def test_a_capability_read_that_hangs_does_not_hold_the_download(client, world, monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(llm_repository, "CAPABILITY_READ_TIMEOUT_S", 0.1, raising=False)
    monkeypatch.setattr(world.engine, "compute_wire_tools", lambda _path: release.wait(20))
    try:
        started = time.monotonic()
        job = _status(client, _start(client, world))
        assert time.monotonic() - started < 10
    finally:
        release.set()
    assert job["update"]["state"] == "done"  # the old model called no tool


# ============ An old model still in use ============


async def _settles(condition):
    for _ in range(200):
        if condition():
            return True
        await asyncio.sleep(0.01)
    return False


async def test_an_old_model_that_answers_is_waited_for(world):
    job_id = world.job("completed", "pending").id
    conversation_id = world.conversation(world.old).id
    # A turn that read its conversation before the move, and an answer.
    turn = conversation_turns.begin(conversation_id)
    await world.engine.lock.acquire()

    finishing = asyncio.create_task(update_runner.finish_update(job_id, None))
    await asyncio.sleep(0.1)
    world.db.expire_all()
    assert world.db.get(DownloadJobModel, job_id).update_state == "pending"

    world.engine.lock.release()

    def state():
        world.db.expire_all()
        return world.db.get(DownloadJobModel, job_id).update_state

    assert await _settles(lambda: state() == "moved")
    await asyncio.sleep(0.05)
    assert (world.old_dir / "model.gguf").exists()  # the turn may still load it

    conversation_turns.end(conversation_id, turn)
    await asyncio.wait_for(finishing, 5)
    assert state() == "done"
    assert not world.old_dir.exists()


async def test_a_backend_that_stops_leaves_the_deletion_to_the_next_start(world, monkeypatch):
    job_id = world.job("completed", "pending").id
    monkeypatch.setattr(conversation_turns, "is_stopping", lambda: True)

    await update_runner.finish_update(job_id, None)

    world.db.expire_all()
    assert world.db.get(DownloadJobModel, job_id).update_state == "moved"
    assert (world.old_dir / "model.gguf").exists()


async def test_a_turn_begun_on_the_old_model_during_the_wait_keeps_its_weights(world, waiting):
    """A chat opened on the old model, still listed, whose message reads a
    document while the deletion waits for an earlier turn."""
    job_id = world.job("completed", "pending").id
    first_id = world.conversation(world.old).id
    first = conversation_turns.begin(first_id)
    finishing = asyncio.create_task(update_runner.finish_update(job_id, None))
    await asyncio.wait_for(waiting.wait(), 5)
    late_id = world.conversation(world.db.get(Llm, world.old_id)).id
    late = conversation_turns.begin(late_id)

    conversation_turns.end(first_id, first)
    assert await _settles(
        lambda: world.db.get(Conversation, late_id, populate_existing=True).llm_id != world.old_id
    )
    assert (world.old_dir / "model.gguf").exists()

    conversation_turns.end(late_id, late)
    await asyncio.wait_for(finishing, 5)
    assert world.state(job_id) == "done"
    assert not world.old_dir.exists()


@pytest.mark.parametrize("keep_old", [False, True])
async def test_a_card_asked_by_a_turn_that_queued_behind_the_move_is_refused(
    world, settled, waiting, keep_old
):
    conversation_id = world.conversation(world.old).id
    job_id = world.job("completed", "pending", keep_old=keep_old).id
    turn = conversation_turns.begin(conversation_id)  # read the old model already

    finishing = asyncio.create_task(update_runner.finish_update(job_id, None))
    await asyncio.wait_for(waiting.wait(), 5)
    assert world.state(job_id) == ("done" if keep_old else "moved")
    assert settled == []
    world.card(conversation_id)
    conversation_turns.end(conversation_id, turn)

    await asyncio.wait_for(finishing, 5)
    assert settled == [(conversation_id, "model_change")]


async def test_a_stop_that_begins_while_the_deletion_queues_deletes_nothing(world, monkeypatch):
    job_id = world.job("completed", "moved").id
    await world.engine.lock.acquire()
    finishing = asyncio.create_task(update_runner.finish_update(job_id, None))
    await asyncio.sleep(0.1)

    monkeypatch.setattr(conversation_turns, "is_stopping", lambda: True)
    world.engine.lock.release()
    await asyncio.wait_for(finishing, 5)

    assert world.state(job_id) == "moved"
    assert (world.old_dir / "model.gguf").exists()


async def test_the_deletion_holds_the_lock_and_stops_a_load_of_the_old_model(world):
    job_id = world.job("completed", "moved").id
    old_link = str(world.old_dir)
    await world.engine.lock.acquire()
    finishing = asyncio.create_task(update_runner.finish_update(job_id, None))
    await asyncio.sleep(0.1)
    assert world.old_dir.exists()

    world.engine.lock.release()
    await asyncio.wait_for(finishing, 5)

    kind, policy = world.engine.guards[-1]
    assert kind == "unload"
    assert policy == {"model": ModelRef(world.old_id, old_link), "stop_load": True}


async def test_a_cancelled_step_keeps_the_lock_until_its_thread_ends(world, monkeypatch):
    job_id = world.job("completed", "moved").id
    entered, leave = threading.Event(), threading.Event()
    real = update_steps.delete_model

    def slow(*args):
        entered.set()
        leave.wait(5)
        real(*args)

    monkeypatch.setattr(update_steps, "delete_model", slow)
    finishing = asyncio.create_task(update_runner.finish_update(job_id, None))
    assert await _settles(entered.is_set)

    finishing.cancel()
    await asyncio.sleep(0.05)
    assert world.engine.lock.locked()

    leave.set()
    with pytest.raises(asyncio.CancelledError):
        await finishing
    assert not world.engine.lock.locked()
    assert not world.old_dir.exists()


def test_the_old_model_s_row_is_locked_while_it_is_deleted(real_update, monkeypatch):
    """A conversation opened on it meanwhile waits, then finds no model: it
    never lands on a row whose weights are gone."""
    sessions, old_id, job_id = real_update
    started = threading.Event()
    real = update_steps.delete_model

    def slow(*args):
        started.set()
        time.sleep(0.5)
        real(*args)

    monkeypatch.setattr(update_steps, "delete_model", slow)

    def delete():
        with sessions() as db:
            update_steps.delete_updated_model(db, db.get(DownloadJobModel, job_id))

    deleting = threading.Thread(target=delete)
    deleting.start()
    assert started.wait(5)
    with sessions() as db:
        db.add(Conversation(llm_id=old_id, name="late"))
        with pytest.raises(IntegrityError):
            db.commit()
    deleting.join(5)
    with sessions() as db:
        assert db.get(Llm, old_id) is None


@pytest.fixture
def real_update(test_db_engine, tmp_path, monkeypatch):
    """A ``moved`` update committed for real: two sessions see its locks."""
    monkeypatch.setattr(config, "LLM_DIR", tmp_path)
    sessions = sessionmaker(bind=test_db_engine, autoflush=False)
    with sessions() as db:
        rows = [Llm(name=name, type="qwen", local=1) for name in ("old", "new")]
        db.add_all(rows)
        db.flush()
        for row in rows:
            row.link = str(tmp_path / str(row.id))
            Path(row.link).mkdir()
        job = DownloadJobModel(
            remote_model_id="1",
            remote_model_link="q",
            status="completed",
            local_model_id=rows[1].id,
            update_of_llm_id=rows[0].id,
            update_state="moved",
        )
        db.add(job)
        db.commit()
        ids = [row.id for row in rows]
        job_id = job.id
    yield sessions, ids[0], job_id
    with sessions() as db:
        db.query(Conversation).filter(Conversation.name == "late").delete()
        db.query(DownloadJobModel).filter(DownloadJobModel.id == job_id).delete()
        db.query(Llm).filter(Llm.id.in_(ids)).delete()
        db.commit()


# ============ A new model that may not replace the old one ============


def test_a_new_model_that_could_not_load_replaces_nothing(client, world, caplog):
    conversation = world.conversation(world.old)
    world.engine.incomplete = "only 1 of 2 parts of the weights are there"

    job = _status(client, _start(client, world))

    assert (job["update"]["state"], job["update"]["error_code"]) == (
        "not_applied",
        "new_model_unusable",
    )
    assert world.old_is_untouched(conversation)
    assert "only 1 of 2 parts" in caplog.text


@pytest.mark.parametrize(
    "new_tools, state, error",
    [
        (True, "done", None),
        (False, "not_applied", "loses_tools"),
        (None, "not_applied", "move_failed"),
    ],
)
def test_an_update_never_takes_tool_calling_away(client, world, new_tools, state, error):
    """A capability nobody could read is no reason to refuse for good: the
    user can start again, and it is read again."""
    world.old.supports_tools = world.old.supports_tools_wire = True
    conversation = world.conversation(world.old)
    world.engine.tools = new_tools

    job = _status(client, _start(client, world))

    assert (job["update"]["state"], job["update"]["error_code"]) == (state, error)
    if state != "done":
        assert world.old_is_untouched(conversation)
    if new_tools is None:
        world.engine.tools = True
        assert _status(client, _start(client, world))["update"]["state"] == "done"


def test_an_old_model_that_never_called_tools_is_replaced_by_one_that_cannot(client, world):
    world.old.supports_tools, world.old.supports_tools_wire = True, False
    world.db.commit()
    world.engine.tools = False

    assert _status(client, _start(client, world))["update"]["state"] == "done"


def test_images_nobody_could_read_keep_the_old_model(client, world, monkeypatch):
    (world.old_dir / "vision").write_bytes(b"")
    world.new_row.catalog_facts = {**world.new_row.catalog_facts, "multimodal": True}
    world.db.commit()
    monkeypatch.setattr(
        world.engine,
        "model_supports_vision",
        lambda path: True if Path(path) == world.old_dir else None,
    )

    job = _status(client, _start(client, world))

    assert (job["update"]["state"], job["update"]["error_code"]) == ("not_applied", "move_failed")
    assert (world.old_dir / "model.gguf").exists()


# ============ Beside other gestures ============


def test_an_open_comparison_stays_on_the_model_that_is_kept(client, world):
    """An Arena panel names its model; what it runs must stay that one."""
    panel = world.conversation(world.old, ephemeral=True)

    _status(client, _start(client, world, keep_old=True))

    world.db.expire_all()
    assert (panel.llm_id, panel.temperature) == (world.old_id, 0.7)


@pytest.mark.parametrize(
    "status, state", [("running", "pending"), ("completed", "pending"), ("completed", "moved")]
)
def test_a_model_an_update_still_needs_is_neither_deleted_nor_updated(client, world, status, state):
    world.catalog("Qwen/Qwen3.6-4B", 3 * GB)
    job = world.job(status, state)
    ids = [world.old_id] + ([job.local_model_id] if status == "completed" else [])

    for llm_id in ids:
        response = client.delete(f"/erudi/llms/{llm_id}")
        assert _reason(response) == "updating"
        assert response.json()["error"]["detail"]["downloading"] is (status == "running")
        assert ("cancel" in response.json()["error"]["message"]) is (status == "running")
        response = client.post(
            f"/erudi/llms/{llm_id}/update", json={"target_base_repo": "Qwen/Qwen3.6-4B"}
        )
        assert _reason(response) == "updating"
    assert (world.old_dir / "model.gguf").exists()

    job.status, job.update_state = "cancelled", "pending"
    world.db.commit()
    assert client.delete(f"/erudi/llms/{world.old_id}").status_code == 200


def test_no_assistant_is_bound_to_a_model_about_to_go(client, world):
    assistant = world.assistant(world.new_row)
    job = world.job("completed", "moved")

    response = client.post(
        f"/erudi/llms/{assistant.id}/rebind", json={"new_base_llm_id": world.old_id}
    )

    assert _reason(response) == "updating"
    job.update_state = "done"
    world.db.commit()
    response = client.post(
        f"/erudi/llms/{assistant.id}/rebind", json={"new_base_llm_id": world.old_id}
    )
    assert response.status_code == 200


def test_a_successor_that_is_updated_in_turn_still_has_its_predecessor_deleted(world):
    """The deletion of A failed; its successor B is itself replaced and
    deleted: A must not stay for ever."""
    first = world.job("completed", "moved")
    first.update_error_code = "delete_failed"
    b_id = first.local_model_id
    second = world.job("completed", "moved")
    second.update_of_llm_id = b_id
    world.db.commit()
    c_id = second.local_model_id

    while update_steps.delete_updated_model(world.db, second):
        pass
    assert update_steps.finish_updates_at_start(world.db) == 1

    world.db.expire_all()
    assert (first.update_state, first.update_error_code) == ("done", None)
    assert {row.id for row in world.db.query(Llm).filter(Llm.local == 1)} == {c_id}


def test_the_job_of_a_new_model_that_is_gone_can_still_be_read(client, world):
    job = world.job("completed", "not_applied")
    job.update_error_code = "new_model_missing"
    world.db.delete(world.db.get(Llm, job.local_model_id))
    world.db.commit()

    response = client.get(f"/erudi/llms/downloads/{job.id}/status")

    assert response.status_code == 200
    assert response.json()["update"]["error_code"] == "new_model_missing"


async def test_the_start_of_the_app_finishes_an_update_whose_job_never_ended(world, monkeypatch):
    """The whole boot step: the cleanup completes the download first."""
    from src.database.seed import Database_Seeder

    monkeypatch.setattr(Database_Seeder, "reconcile_catalog_from_snapshot", lambda *_a: {})
    conversation = world.conversation(world.old)
    job = world.job("running", "pending")

    await Database_Seeder().populate_startup_data(db=world.db)

    world.db.expire_all()
    assert (job.status, job.update_state) == ("completed", "done")
    assert conversation.llm_id == job.local_model_id
    assert not world.old_dir.exists()


def test_an_ordinary_download_carries_no_update(client, world):
    response = client.post(f"/erudi/llms/{world.new_row.id}/download")

    assert _status(client, response)["update"] is None
    assert world.db.get(Llm, world.old_id) is not None
