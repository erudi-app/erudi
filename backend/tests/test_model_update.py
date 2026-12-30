"""Updating an installed model to its newer release (#560,
``src.domains.llms.model_update``): the preview, the start, the move, the old
model's deletion, and what each interruption leaves."""

import asyncio
import contextlib
import errno
import logging
from datetime import datetime
from pathlib import Path

import pytest
from sqlalchemy.orm import sessionmaker

from src.core import config
from src.database.seed import Job_Cleanup_Service
from src.domains.conversations.turns import conversation_turns
from src.domains.llms import endpoints as llm_endpoints
from src.domains.llms import model_update, update_runner, update_steps
from src.domains.llms import services as llm_services
from src.domains.llms.repository import Download_Job_Repository, Llm_Repository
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

    def validate_local_artifact(self, path):
        if not (Path(path) / "model.gguf").exists():
            raise ValueError("no weights file")

    def compute_supports_tools(self, _path):
        return True

    def compute_wire_tools(self, _path):
        return True

    def model_supports_vision(self, path):
        return (Path(path) / "vision").exists()

    @contextlib.asynccontextmanager
    async def generation_guard(self, _holder=None, **_kwargs):
        async with self.lock:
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
        return self._row(repo, size, temperature, local=0, is_base=True, link=f"q/{repo[5:]}-GGUF")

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

    def old_is_untouched(self, conversation):
        self.db.expire_all()
        assert self.db.get(Llm, self.old_id) is not None
        assert (self.old_dir / "model.gguf").exists()
        assert conversation.llm_id == self.old_id
        assert conversation.temperature == 0.7
        return True


@pytest.fixture
def world(test_db_session, tmp_path, monkeypatch):
    return _World(test_db_session, tmp_path, monkeypatch)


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

    assert _start(client, world).status_code == 200
    assert _reason(_start(client, world)) == "download_running"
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


def test_a_card_asked_under_the_old_model_is_refused(client, world, monkeypatch):
    from src.domains.conversations.services import ConversationService

    conversation = world.conversation(world.old)
    message = Message(conversation_id=conversation.id, sender="llm", content="x")
    world.db.add(message)
    world.db.flush()
    world.db.add(
        ToolApproval(
            id="a" * 36,
            approval_id="b" * 36,
            conversation_id=conversation.id,
            assistant_message_id=message.id,
            message_id="m",
            tool_call_id="t",
            tool_name="shell",
            tool_key="shell.run",
            status="pending",
        )
    )
    world.db.commit()
    settled = []

    async def settle(self, conversation_id, cause):
        settled.append((conversation_id, cause))

    monkeypatch.setattr(ConversationService, "settle_approval_for", settle)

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


def test_a_move_that_fails_changes_nothing_and_is_tried_again(world, monkeypatch, caplog):
    conversation = world.conversation(world.old)
    job = world.job("completed", "pending")
    deleted = update_steps._move_dependents

    def half_way(db, old, new):
        deleted(db, old, new)
        raise RuntimeError("database gone")

    monkeypatch.setattr(update_steps, "_move_dependents", half_way)
    assert update_steps.finish_updates_at_start(world.db) == 0

    assert world.old_is_untouched(conversation)
    assert job.update_state == "pending"
    assert [r.levelno for r in caplog.records if "not finished" in r.message] == [logging.ERROR]
    monkeypatch.setattr(update_steps, "_move_dependents", deleted)
    assert update_steps.finish_updates_at_start(world.db) == 1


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


def test_a_model_being_updated_cannot_be_deleted(client, world):
    job = world.job("running", "pending")

    assert _reason(client.delete(f"/erudi/llms/{world.old_id}")) == "updating"
    assert (world.old_dir / "model.gguf").exists()

    job.status = "cancelled"
    world.db.commit()
    assert client.delete(f"/erudi/llms/{world.old_id}").status_code == 200


def test_an_ordinary_download_carries_no_update(client, world):
    response = client.post(f"/erudi/llms/{world.new_row.id}/download")

    assert _status(client, response)["update"] is None
    assert world.db.get(Llm, world.old_id) is not None
