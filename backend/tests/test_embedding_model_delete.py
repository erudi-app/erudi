"""Seeing and deleting the KB embedding model from the Settings (#929).

The details route reports presence, the size on disk and how many knowledge
bases use the model; the delete route removes the snapshot alone, after the
embedding child is stopped, and refuses while documents are indexed, while the
model is downloading and where the model ships with the app.
"""

import logging
import os
import shutil
import threading
from pathlib import Path

import pytest

from src.core import config
from src.entities.KBJob import KBJobModel
from src.entities.KnowledgeBase import KnowledgeBase
from src.entities.KnowledgeDocument import KnowledgeDocument
from src.entities.Llm import Llm
from src.ingestion import embedder_child, embedding_model
from tests.test_embedder_child import FakeProc, make_adapter

URL = "/erudi/knowledge_base/embedding-model"
REPO = "models--intfloat--multilingual-e5-small"
REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


@pytest.fixture(autouse=True)
def _reset():
    embedding_model._reset_state_for_tests()
    yield
    embedding_model._reset_state_for_tests()
    embedder_child._handle = None
    embedder_child._leases = 0


@pytest.fixture
def cache(monkeypatch, tmp_path):
    root = tmp_path / "models_cache"
    root.mkdir()
    monkeypatch.setattr(config, "CACHE_DIR", root)
    return root


@pytest.fixture
def adapter(monkeypatch, tmp_path):
    """A macOS-like adapter (downloadable) over the real snapshot presence."""
    fake = make_adapter(tmp_path)
    fake.artifact_available = embedding_model.embedding_model_available
    fake.artifact_size_bytes = embedding_model.snapshot_size_bytes
    monkeypatch.setattr(embedder_child, "_adapter_override", fake)
    return fake


def put_snapshot(cache: Path) -> Path:
    """The hub layout of a complete download: blobs, snapshot links, refs."""
    repo = cache / REPO
    (repo / "blobs").mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(REV, encoding="utf-8")
    snapshot = repo / "snapshots" / REV
    for index, name in enumerate(embedding_model.REQUIRED_FILES):
        blob = repo / "blobs" / f"blob{index}"
        blob.write_bytes(b"x" * 1000)
        link = snapshot / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(blob)
    return repo


def add_knowledge_base(session, *, job_status=None):
    kb = KnowledgeBase()
    session.add(kb)
    session.flush()
    llm = Llm(
        name=f"kb-{kb.id}", local=1, link="/x", type="llama", kb_id=kb.id, is_attached_to_kb=1
    )
    session.add(llm)
    session.add(
        KnowledgeDocument(
            kb_id=kb.id, name="a.txt", content_hash_sha256="0" * 64, status="active", size_bytes=1
        )
    )
    if job_status:
        session.add(KBJobModel(kb_id=kb.id, status=job_status))
    session.commit()
    return kb


class TestDetails:
    def test_present_model_reports_size_and_knowledge_bases(
        self, client, test_db_session, cache, adapter
    ):
        put_snapshot(cache)
        add_knowledge_base(test_db_session)
        add_knowledge_base(test_db_session)

        body = client.get(URL).json()

        # The blobs once: the snapshot links are not counted again.
        size = 1000 * len(embedding_model.REQUIRED_FILES) + len(REV)
        assert body == {
            "available": True,
            "downloading": False,
            "bundled": False,
            "size_bytes": size,
            "knowledge_bases": 2,
        }

    def test_absent_model(self, client, cache, adapter):
        body = client.get(URL).json()
        assert body["available"] is False
        assert body["size_bytes"] == 0

    def test_bundled_model_reports_the_shipped_file(self, client, adapter):
        adapter.artifact_downloadable = False
        adapter.artifact_available = lambda: True
        adapter.artifact_size_bytes = lambda: 132_000_000

        body = client.get(URL).json()

        assert body["bundled"] is True
        assert body["available"] is True
        assert body["size_bytes"] == 132_000_000


class TestDelete:
    def test_deletes_the_snapshot_and_nothing_else(self, client, test_db_session, cache, adapter):
        repo = put_snapshot(cache)
        locks = cache / ".locks" / REPO
        locks.mkdir(parents=True)
        other = cache / "models--someone--other-model" / "blobs"
        other.mkdir(parents=True)
        (other / "weights").write_bytes(b"w")
        kb = add_knowledge_base(test_db_session)

        response = client.delete(URL)

        assert response.status_code == 200
        assert response.json()["available"] is False
        assert response.json()["size_bytes"] == 0
        assert not repo.exists()
        assert not locks.exists()
        assert (other / "weights").read_bytes() == b"w"
        assert test_db_session.query(KnowledgeBase).filter_by(id=kb.id).count() == 1
        assert test_db_session.query(KnowledgeDocument).filter_by(kb_id=kb.id).count() == 1
        assert client.get("/erudi/knowledge_base/embedding-model/status").json() == {
            "available": False,
            "downloading": False,
            "error": None,
        }

    def test_stops_the_child_before_deleting(self, client, cache, adapter, monkeypatch):
        put_snapshot(cache)
        proc = FakeProc()
        embedder_child._handle = {"proc": proc, "pid": 1, "port": 27400, "_adapter": adapter}
        alive_at_delete = []
        real = embedding_model.delete_snapshot
        monkeypatch.setattr(
            embedding_model,
            "delete_snapshot",
            lambda: alive_at_delete.append(proc.alive) or real(),
        )

        assert client.delete(URL).status_code == 200

        assert alive_at_delete == [False]
        assert embedder_child._handle is None

    def test_waits_for_the_search_in_flight(self, client, cache, adapter):
        repo = put_snapshot(cache)
        embedder_child._request_lock.acquire()
        responses = []
        thread = threading.Thread(target=lambda: responses.append(client.delete(URL)))
        try:
            thread.start()
            thread.join(timeout=0.5)
            assert thread.is_alive() and repo.exists()
        finally:
            embedder_child._request_lock.release()
        thread.join(timeout=10)

        assert responses[0].status_code == 200
        assert not repo.exists()

    def test_a_link_is_removed_not_its_target(self, client, cache, adapter, tmp_path):
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        repo = put_snapshot(elsewhere)
        (cache / REPO).symlink_to(repo, target_is_directory=True)

        assert client.delete(URL).status_code == 200

        assert not (cache / REPO).is_symlink()
        assert (repo / "snapshots" / REV / "config.json").exists()
        assert len(list((repo / "blobs").iterdir())) == len(embedding_model.REQUIRED_FILES)

    def test_a_linked_blob_keeps_its_target(self, client, cache, adapter, tmp_path):
        repo = put_snapshot(cache)
        outside = tmp_path / "outside.bin"
        outside.write_bytes(b"keep")
        (repo / "blobs" / "linked").symlink_to(outside)

        assert client.delete(URL).status_code == 200

        assert outside.read_bytes() == b"keep"

    def test_nothing_to_delete_is_fine(self, client, cache, adapter):
        assert client.delete(URL).status_code == 200


class TestRefusals:
    def _refused(self, response, code, repo):
        assert response.status_code == 409
        assert response.json()["error"]["type"] == code
        assert repo.exists()

    def test_bundled(self, client, cache, adapter):
        repo = put_snapshot(cache)
        adapter.artifact_downloadable = False
        self._refused(client.delete(URL), "EMBEDDING_MODEL_BUNDLED", repo)

    def test_while_downloading(self, client, cache, adapter):
        repo = put_snapshot(cache)
        embedding_model._reset_state_for_tests(downloading=True)
        self._refused(client.delete(URL), "EMBEDDING_MODEL_DOWNLOADING", repo)

    @pytest.mark.parametrize("job_status", ["pending", "running"])
    def test_while_a_job_indexes(self, client, test_db_session, cache, adapter, job_status):
        repo = put_snapshot(cache)
        add_knowledge_base(test_db_session, job_status=job_status)
        self._refused(client.delete(URL), "EMBEDDING_MODEL_INDEXING", repo)

    def test_while_the_ingestion_lease_is_held(self, client, cache, adapter):
        repo = put_snapshot(cache)
        with embedder_child.ingestion_lease():
            self._refused(client.delete(URL), "EMBEDDING_MODEL_INDEXING", repo)


class TestHalfDoneDeletion:
    def test_reads_as_missing_and_says_so(self, client, cache, adapter, monkeypatch, caplog):
        """The blobs refuse to leave: the snapshot links go first, so the
        model is missing, and the request reports the failure."""
        repo = put_snapshot(cache)
        real = shutil.rmtree

        def stubborn(path, *args, **kwargs):
            if Path(path).name != "snapshots":
                return None
            return real(path, *args, **kwargs)

        monkeypatch.setattr(shutil, "rmtree", stubborn)
        with caplog.at_level(logging.ERROR, logger="erudi"):
            response = client.delete(URL)

        assert response.status_code == 500
        assert response.json()["error"]["type"] == "EMBEDDING_MODEL_DELETE_FAILED"
        assert repo.exists()
        assert client.get(URL).json()["available"] is False

    def test_an_os_error_is_the_same_failure(self, client, cache, adapter, monkeypatch):
        put_snapshot(cache)

        def refuse():
            raise PermissionError(13, "Access is denied")

        monkeypatch.setattr(embedding_model, "delete_snapshot", refuse)

        response = client.delete(URL)

        assert response.status_code == 500
        assert response.json()["error"]["type"] == "EMBEDDING_MODEL_DELETE_FAILED"


def test_a_job_checks_the_model_under_its_lease(test_db_session, monkeypatch):
    """A job that starts while the model is deleted must see it gone: the
    presence check happens with the lease held, which the deletion excludes."""
    from src.domains.knowledge_base import services

    kb = add_knowledge_base(test_db_session)
    job = KBJobModel(kb_id=kb.id, status="pending")
    test_db_session.add(job)
    test_db_session.commit()
    leases = []
    monkeypatch.setattr(
        services,
        "embedding_artifact_missing",
        lambda: leases.append(embedder_child._leases) or True,
    )

    with pytest.raises(Exception):
        services.KB_Service().process_and_index_documents(test_db_session, job.id, [])

    assert leases == [1]


def _takeable_elsewhere() -> list:
    """The locks a thread other than the caller's can take right now."""
    taken = []

    def probe():
        if embedder_child._request_lock.try_acquire():
            embedder_child._request_lock.release()
            taken.append("request")
        for name, lock in (
            ("spawn", embedder_child._spawn_lock),
            ("state", embedder_child._state_lock),
            ("download", embedding_model._lock),
        ):
            if lock.acquire(blocking=False):
                lock.release()
                taken.append(name)

    thread = threading.Thread(target=probe)
    thread.start()
    thread.join(timeout=5)
    return taken


class TestLocksAroundTheDeletion:
    def test_every_lock_is_held_while_the_files_go(self, client, cache, adapter, monkeypatch):
        put_snapshot(cache)
        real = embedding_model.delete_snapshot
        free = []
        monkeypatch.setattr(
            embedding_model,
            "delete_snapshot",
            lambda: free.append(_takeable_elsewhere()) or real(),
        )

        assert client.delete(URL).status_code == 200

        assert free == [[]]
        assert sorted(_takeable_elsewhere()) == ["download", "request", "spawn", "state"]

    def test_waits_for_the_child_start_in_progress(self, client, cache, adapter):
        repo = put_snapshot(cache)
        embedder_child._spawn_lock.acquire()
        responses = []
        thread = threading.Thread(target=lambda: responses.append(client.delete(URL)))
        try:
            thread.start()
            thread.join(timeout=0.5)
            assert thread.is_alive() and repo.exists()
        finally:
            embedder_child._spawn_lock.release()
        thread.join(timeout=10)

        assert responses[0].status_code == 200
        assert not repo.exists()

    def test_clears_the_error_of_a_past_download(self, client, cache, adapter):
        put_snapshot(cache)
        embedding_model._reset_state_for_tests(error="no internet connection")

        assert client.delete(URL).status_code == 200

        status = client.get("/erudi/knowledge_base/embedding-model/status").json()
        assert status["error"] is None


def test_a_file_that_vanishes_during_the_size_walk_is_not_counted(
    client, cache, adapter, monkeypatch
):
    """A download renames files and a deletion removes them while the card
    reads the size."""
    put_snapshot(cache)

    def vanishing(real, *, never_follows):
        def stat(path, *args, **kwargs):
            unfollowed = never_follows or kwargs.get("follow_symlinks") is False
            if unfollowed and str(path).endswith("blob0"):
                raise FileNotFoundError(2, "gone", str(path))
            return real(path, *args, **kwargs)

        return stat

    monkeypatch.setattr(os, "stat", vanishing(os.stat, never_follows=False))
    monkeypatch.setattr(os, "lstat", vanishing(os.lstat, never_follows=True))

    response = client.get(URL)

    assert response.status_code == 200
    assert response.json()["size_bytes"] == 1000 * (len(embedding_model.REQUIRED_FILES) - 1) + len(
        REV
    )


def test_no_database_connection_is_held_while_the_deletion_waits(test_db_engine, monkeypatch):
    from sqlalchemy.orm import sessionmaker

    from src.domains.knowledge_base import services

    session = sessionmaker(bind=test_db_engine)()
    held = []
    monkeypatch.setattr(
        services, "delete_embedding_artifact", lambda: held.append(session.in_transaction())
    )
    try:
        services.KB_Service().delete_embedding_model(session)
    finally:
        session.close()

    assert held == [False]
