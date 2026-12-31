"""Pytest configuration and shared fixtures for all test modules.

Provides database session fixtures, test client, and mock data factories
following the repository pattern used in the codebase.

Architecture:
    Tests run against a REAL embedded PostgreSQL cluster (pgserver) — the
    exact mechanism production uses (vector extension included). The cluster
    and the schema are session-scoped (boot + create_all once); per-test
    isolation comes from the outer-transaction rollback in test_db_session,
    so nothing a test commits ever reaches the shared tables.

    Note: PostgreSQL sequences are non-transactional — ids keep growing
    across tests. Never assert on absolute primary-key values.
"""

# The agent's home (runtime_paths.home_dir) of the whole suite: a throwaway
# folder, set before anything resolves the runtime paths, so no test ever
# writes into the installed app's ~/.erudi or the dev backend's home. A test
# that needs a home of its own sets ERUDI_HOME_DIR or patches the paths.
import atexit as _atexit
import os as _os
import shutil as _shutil
import tempfile as _tempfile

_os.environ["ERUDI_HOME_DIR"] = _tempfile.mkdtemp(prefix="erudi-test-home-")
_atexit.register(_shutil.rmtree, _os.environ["ERUDI_HOME_DIR"], ignore_errors=True)

# Force the multiprocessing start method to "spawn" BEFORE any heavy import
# below loads modules that would interact with multiprocessing internals.
# This mirrors `backend/run.py:force_mp_spawn()` and is required because:
#   1. The MLX engine refactor will use `multiprocessing.Process` to spawn
#      `mlx_lm.server` as a child process. Spawn is the only start method
#      that works inside PyInstaller frozen builds (`mp.freeze_support()`).
#   2. On Linux (CI), the default is `fork`, which is unsafe once threads
#      exist (the embedded Postgres client, the reaper threads).
#   3. Setting `force=True` here makes the test environment match production.
import multiprocessing as _mp

try:
    _mp.set_start_method("spawn", force=True)
except RuntimeError:
    # Already configured (e.g. pytest re-execution) — safe to ignore.
    pass

# Match production's asyncio event loop policy BEFORE any loop can exist.
# `run.py:set_event_loop_policy` is the single source of truth (it installs
# WindowsSelectorEventLoopPolicy on Windows, no-op elsewhere); calling it here
# rather than duplicating the choice keeps the two from diverging. Without it,
# pytest-asyncio builds its loops under Windows' default Proactor policy and
# psycopg refuses to run in async mode on them ("Psycopg cannot use the
# 'ProactorEventLoop'"), so on Windows the suite exercised a configuration the
# shipped app never runs in (#335). This must stay at import time: a
# session-scoped autouse fixture runs after pytest-asyncio has already built a
# loop for the first test. `run` is importable because pytest.ini sets
# `pythonpath = .` (rootdir = backend/), the same import tests/test_launcher.py
# already relies on.
import run as _run

_run.set_event_loop_policy()

import os

# The app hard-sets this in run.configure_library_env, which the suite never
# calls. Without it huggingface_hub fetches its agent registry from
# huggingface.co once a day, from inside the first Hub call any test makes.
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
import huggingface_hub.constants as _hf_constants  # noqa: E402

_hf_constants.HF_HUB_DISABLE_TELEMETRY = True

import sys
import pytest
from typing import Generator
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, Session
from fastapi.testclient import TestClient

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.database.core import Base

# Side-effect import: pulls the whole application tree so every entity is
# registered on Base.metadata BEFORE the session-scoped create_all runs.
from src.main import app  # noqa: F401
from src.database.core import get_db

from tests._helpers import is_mlx_platform


_REAL_POPEN = __import__("subprocess").Popen


@pytest.fixture(autouse=True)
def _popen_doubles_get_no_child_job(monkeypatch):
    """A test that replaces ``subprocess.Popen`` starts no process, so the
    pid its double carries (4242...) is put in no job object.

    On Windows `child_stop.start_child` gives every child a job of its own
    and resumes it (`windows_job.contain_suspended_child`); handed a double's
    pid, it would open whatever process carries that number, or fail and
    fail the spawn. Containment runs only while ``Popen`` is the real one, so
    every real child (the integration tests) gets the production path whole.
    A test that observes containment patches it itself, which overrides this.
    """
    import subprocess

    from src.launcher import windows_job

    contain = windows_job.contain_suspended_child

    def contain_real_children_only(pid):
        if subprocess.Popen is not _REAL_POPEN:
            return None
        return contain(pid)

    monkeypatch.setattr(windows_job, "contain_suspended_child", contain_real_children_only)


@pytest.fixture(autouse=True)
def _no_gc_freeze(monkeypatch):
    """The real lifespan calls ``gc.freeze()``: never freeze the test process's heap.

    A test that observes the call patches ``gc.freeze`` itself, which overrides this.
    """
    import gc

    monkeypatch.setattr(gc, "freeze", lambda: None)


@pytest.fixture(autouse=True)
def _no_mcp_server_at_start(monkeypatch):
    """The real lifespan starts the user's MCP servers in the background, read
    from the database: a lifespan a test runs without one would log an ERROR,
    some of the time. A test of the servers has a hub of its own."""
    from src.domains.mcp.store import hub

    async def none():
        return None

    monkeypatch.setattr(hub, "start", none)


_LOCAL_HOSTS = frozenset({"localhost", "0.0.0.0", "::1", "", None})


@pytest.fixture(autouse=True)
def _no_remote_network(request):
    """A test resolves no host but this machine unless it is marked
    ``network`` (the live Hugging Face API, opt-in) or ``mlx_only`` (the real
    MLX fixture model). Any other lookup through Python's resolver is refused
    and the test fails at teardown naming the host: a test that reaches
    huggingface.co by accident turns every CI leg red the day the Hub is slow
    (#457).

    Loopback stays open (the test's own servers, the throwaway Postgres). What
    this cannot see: child processes, and clients that resolve names in native
    code (ddgs's Rust HTTP client, hf_xet); those are stubbed by the tests that
    reach them. It holds its own MonkeyPatch, so a test calling
    ``monkeypatch.undo()`` does not lift it.
    """
    import socket

    if request.node.get_closest_marker("network") or request.node.get_closest_marker("mlx_only"):
        yield
        return
    real_getaddrinfo = socket.getaddrinfo
    reached = []

    def _local_only(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if name in _LOCAL_HOSTS or (isinstance(name, str) and name.startswith("127.")):
            return real_getaddrinfo(host, *args, **kwargs)
        reached.append(name)
        raise socket.gaierror(socket.EAI_NONAME, f"test resolved a remote host: {name}")

    guard = pytest.MonkeyPatch()
    guard.setattr(socket, "getaddrinfo", _local_only)
    try:
        yield
    finally:
        guard.undo()
    if reached:
        pytest.fail(
            f"the test tried to reach {sorted(set(reached))}: stub the call, "
            "or mark the test `network` if it is meant to hit the live service"
        )


@pytest.fixture(autouse=True)
def _memory_observations_in_tmp(tmp_path, monkeypatch):
    """No test ever writes the user's ``memory_calibration.json``: the
    recorded memory observations go to a per-test temporary file."""
    from src.engines import memory_observations

    path = tmp_path / "memory_calibration.json"
    monkeypatch.setattr(memory_observations, "observations_path", lambda: path)
    yield path


class FakeTrash:
    """The Trash of a test: a folder of its own. Each item keeps its name
    and its original path (``items``), like the system's Trash records it."""

    def __init__(self, folder):
        self.folder = folder
        self.items = []  # (original path, path in the fake Trash)

    def __call__(self, path):
        import shutil as _shutil

        if not os.path.lexists(path):
            raise FileNotFoundError(str(path))
        target = self.folder / f"{len(self.items)}-{path.name}"
        _shutil.move(str(path), str(target))
        self.items.append((path, target))

    @property
    def originals(self):
        return [original for original, _target in self.items]


@pytest.fixture(autouse=True)
def fake_trash(tmp_path_factory):
    """No test ever reaches the system's Trash (``src.utils.trash``): every
    test gets a Trash folder of its own, which this fixture returns."""
    from src.utils import trash

    fake = FakeTrash(tmp_path_factory.mktemp("trash"))
    trash.set_trash_override(fake)
    yield fake
    trash.set_trash_override(None)


class MemoryKeyring:
    """A credential store in memory: the calls ``src.core.secret_store`` makes.

    ``entries`` maps a service to its secret. ``fail`` holds the operations
    (``get``, ``set``, ``delete``) that raise, each with its exception.
    """

    def __init__(self):
        self.entries = {}
        self.fail = {}

    def _maybe_fail(self, operation):
        if operation in self.fail:
            raise self.fail[operation]

    def get_password(self, service, username):
        self._maybe_fail("get")
        return self.entries.get(service)

    def set_password(self, service, username, password):
        self._maybe_fail("set")
        self.entries[service] = password

    def delete_password(self, service, username):
        self._maybe_fail("delete")
        del self.entries[service]


@pytest.fixture(autouse=True)
def _no_system_keyring():
    """No test ever reaches the computer's credential store: a call to it
    fails, and the test fails at teardown whatever caught the error. A test
    that keeps secrets takes ``memory_keyring``. It holds its own MonkeyPatch,
    so a test calling ``monkeypatch.undo()`` does not lift it."""
    from src.core import secret_store

    reached = []

    def _refused():
        reached.append(True)
        raise AssertionError("a test reached the credential store of this computer")

    guard = pytest.MonkeyPatch()
    guard.setattr(secret_store, "_system_backend", _refused)
    try:
        yield
    finally:
        guard.undo()
    if reached:
        pytest.fail("the test reached the credential store of this computer: take memory_keyring")


@pytest.fixture
def memory_keyring(_no_system_keyring, monkeypatch):
    """The secrets of the test, in memory (``MemoryKeyring``)."""
    from src.core import secret_store

    store = MemoryKeyring()
    monkeypatch.setattr(secret_store, "_system_backend", lambda: store)
    return store


@pytest.fixture(autouse=True)
def _downloads_open(monkeypatch):
    """A test that walks a real shutdown path (``run.request_shutdown``, the
    lifespan) closes the download registry for the rest of the process, by
    design; every test starts with it open again."""
    from src.domains.llms import services

    monkeypatch.setattr(services, "_downloads_closed", False)


@pytest.fixture(autouse=True)
def _turns_running(monkeypatch):
    """A test that walks a real shutdown path interrupts every conversation
    turn for the rest of the process, by design (a turn registered after it
    is stopped at once); every test starts with the turns running again."""
    from src.domains.conversations.turns import conversation_turns

    monkeypatch.setattr(conversation_turns, "_stopping", False)


@pytest.fixture
async def _checkpoint_prune_worker_stopped():
    """Teardown of an async test: the prune worker still running is
    cancelled and awaited on the test's own loop (an async fixture runs on
    the runner of its scope, the test's), before that loop closes."""
    import asyncio

    from src.domains.conversations.checkpoint_prunes import checkpoint_prunes

    yield
    left = checkpoint_prunes.running()
    for task in left:
        task.cancel()
    if left:
        await asyncio.wait(left, timeout=5)


@pytest.fixture(autouse=True)
def _no_checkpoint_prune_running(request, monkeypatch):
    """A turn that ends normally on the real checkpointer queues a prune of
    its thread (#815) on a process-wide worker. Every test starts with an
    empty registry (a test that walks a real shutdown path also refuses
    every prune for the rest of the process, by design), and an async test's
    worker still running at its end is cancelled and awaited on the test's
    own loop (``_checkpoint_prune_worker_stopped``): it never outlives the
    loop, nor the saver the test closed. A sync test runs no loop of its
    own the worker could run on, and gets no async fixture."""
    import inspect

    from src.domains.conversations.checkpoint_prunes import CheckpointPrunes, checkpoint_prunes

    for name, value in vars(CheckpointPrunes()).items():
        monkeypatch.setattr(checkpoint_prunes, name, value)
    if inspect.iscoroutinefunction(getattr(request, "function", None)):
        request.getfixturevalue("_checkpoint_prune_worker_stopped")


@pytest.fixture(autouse=True)
def _loads_allowed(monkeypatch):
    """A test that walks a real shutdown path (``run.request_shutdown``, the
    lifespan) refuses every model load for the rest of the process, by
    design (``base_engine.request_load_stop``); every test starts with loads
    allowed again."""
    from src.engines import base_engine

    monkeypatch.setattr(base_engine, "_shutdown_requested_at", None)


@pytest.fixture(autouse=True)
def _no_real_cache_limit(request, monkeypatch):
    """Keep `run_mlx_vlm_server` from capping the test process's own MLX cache.

    On an MLX host the real `mx.set_cache_limit(0)` would apply to the pytest
    process, and off a Mac its failure path would add a warning to every test
    that records the child's diagnostics. A test that exercises the real
    function opts out with `@pytest.mark.real_cache_limit`.
    """
    if request.node.get_closest_marker("real_cache_limit"):
        return
    from src.engines import _mlx_vlm_server_runner as runner

    monkeypatch.setattr(runner, "_bound_buffer_cache", lambda: None)


def pytest_addoption(parser):
    parser.addoption(
        "--record-e5-reference",
        action="store_true",
        default=False,
        help=(
            "Embed every text a strict KB test misses in tests/fixtures/"
            "e5_reference_vectors.json through the REAL embedding child, and "
            "merge them into the file (see tests/_e5_reference.py)."
        ),
    )


@pytest.fixture(scope="session", autouse=True)
def _reference_embeddings(request):
    """The suite's KB embeddings: real e5 reference vectors, no child (#594).

    The product embeds through a dedicated child process (an `mlx_vlm.server`
    on macOS, a `llama-server` on Windows/Linux) that backend-ci cannot run
    on every leg. ``vector_store`` embeds through
    ``tests._e5_reference.ReferenceE5Embeddings`` instead: the production
    ``ChildE5Embeddings`` (prefixes, 512-token bound) over a lookup of
    vectors recorded from the real child. SESSION-scoped on purpose: KB
    module-scoped fixtures embed during their own setup, which runs before
    any function-scoped fixture. The manager is disarmed too: a stray
    `prewarm_embedder` (a conversation GET on a KB assistant) stays a no-op
    and never resolves the real platform adapter. Tests of the manager
    install their own fake over this; the real-child tests opt back in.

    ``--record-e5-reference`` leaves the manager armed: the recording embeds
    through the real platform child.
    """
    from src.ingestion import embedder_child, vector_store
    from tests import _e5_reference

    record = request.config.getoption("--record-e5-reference")
    _e5_reference.STORE.record = record
    factory_before = vector_store.get_embeddings
    adapter_before = embedder_child._adapter_override
    vector_store.get_embeddings = _e5_reference.ReferenceE5Embeddings
    if not record:
        embedder_child._adapter_override = None
    yield
    vector_store.get_embeddings = factory_before
    embedder_child._adapter_override = adapter_before
    if record:
        embedder_child.shutdown_embedder()
        written = _e5_reference.write_recorded()
        print(
            f"\n[e5-reference] recorded {written} new vector(s) into {_e5_reference.REFERENCE_FILE}"
        )


@pytest.fixture
def strict_e5_reference():
    """Fail on any text without a reference vector (see tests/_e5_reference.py)."""
    from tests import _e5_reference

    _e5_reference.STORE.strict = True
    yield
    _e5_reference.STORE.strict = False


# ============ Database Fixtures ============


@pytest.fixture(scope="session")
def pg_test_cluster(tmp_path_factory):
    """One embedded PostgreSQL cluster for the whole test session.

    Same mechanism as production (src.launcher.postgres_runtime): pgserver
    boot on a throwaway data dir, `erudi` database, pgvector extension.
    """
    from src.launcher.postgres_runtime import start_postgres, stop_postgres

    handle = start_postgres(tmp_path_factory.mktemp("pg-test-cluster"))
    yield handle
    stop_postgres(handle)


@pytest.fixture(scope="session")
def _session_db_engine(pg_test_cluster):
    """Session-scoped engine with the full schema applied via Alembic.

    Uses the REAL startup path (``run_migrations`` → ``alembic upgrade head``)
    rather than ``create_all``, so the whole suite exercises the migration chain
    that ships to users — a broken/incomplete migration fails fast here.
    """
    from src.database.migrations import run_migrations

    run_migrations(pg_test_cluster)
    engine = create_engine(pg_test_cluster.sqlalchemy_url)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture(scope="function")
def test_db_engine(_session_db_engine):
    """Engine handle for tests (kept function-scoped for fixture compat).

    Tables are session-scoped; per-test isolation is provided by
    test_db_session's outer-transaction rollback, NOT by recreating tables.
    """
    yield _session_db_engine


@pytest.fixture(scope="function")
def test_db_session(test_db_engine) -> Generator[Session, None, None]:
    """Create test database session with savepoint-based nested transactions.

    Uses SAVEPOINT to allow code under test to call commit() without affecting
    the outer test transaction. All changes are rolled back at test completion.

    Args:
        test_db_engine: SQLAlchemy engine fixture.

    Yields:
        Database session that supports nested transactions via savepoints.
    """
    connection = test_db_engine.connect()
    transaction = connection.begin()  # Outer transaction
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=connection)
    session = TestingSessionLocal(bind=connection)

    # Begin nested transaction (savepoint)
    nested = connection.begin_nested()

    @event.listens_for(session, "after_transaction_end")
    def restart_savepoint(session, transaction):
        """Automatically restart savepoint after each commit."""
        if transaction.nested and not transaction._parent.nested:
            # Re-establish savepoint after inner transaction ends
            session.begin_nested()

    try:
        yield session
    finally:
        session.close()
        transaction.rollback()  # Roll back everything
        connection.close()


@pytest.fixture(autouse=True)
def _permission_sessions(request, monkeypatch):
    """The sessions a turn's permission step opens (``DbPermissionStore``),
    on the test session's connection when the test has one: each joins its
    transaction as a savepoint, so it reads the test's rows and what it
    commits is rolled back with them."""
    if "test_db_session" not in request.fixturenames:
        yield
        return
    from src.domains.permissions import store as permission_store

    session = request.getfixturevalue("test_db_session")
    factory = sessionmaker(bind=session.connection(), join_transaction_mode="create_savepoint")
    monkeypatch.setattr(permission_store, "_default_session_factory", lambda: factory)
    yield


# The session token the `client` fixture's app requires and its requests carry.
TEST_SESSION_TOKEN = "test-session-token-0123456789abcdefABCDEF"


@pytest.fixture(scope="function")
def client(test_db_session):
    """Create FastAPI test client with dependency injection.

    Overrides get_db dependency to use test database session.
    Creates app without lifespan to avoid production DB interactions.

    Args:
        test_db_session: Test database session fixture.

    Yields:
        FastAPI TestClient instance.
    """
    from fastapi import FastAPI
    from src.core.api import register_routers, add_exception_handlers, add_middleware
    from src.engines.base_engine import BaseEngine
    from src.core import config

    from src.core.session_token import SESSION_HEADER, SessionTokenSetting

    # Create app WITHOUT lifespan
    test_app = FastAPI(title="Erudi Test", version="0.1.0")
    # The production stack, with a token of the test's own: every request of
    # this client carries it (tests/test_session_token.py covers the refusals).
    add_middleware(app=test_app, session=SessionTokenSetting(TEST_SESSION_TOKEN, None))
    add_exception_handlers(app=test_app)
    register_routers(app=test_app)

    # Override get_db to use test session
    def override_get_db():
        try:
            yield test_db_session
        finally:
            pass

    test_app.dependency_overrides[get_db] = override_get_db

    # Initialize engine for tests
    if not config.LLM_Engine:
        config.LLM_Engine = BaseEngine.get_engine()

    # Provide an in-memory checkpointer (production lifespan is bypassed here).
    from langgraph.checkpoint.memory import InMemorySaver

    test_app.state.checkpointer = InMemorySaver()

    # base_url pins the Host header to a local name: TrustedHostMiddleware
    # (#89) rejects TestClient's default "testserver" host.
    with TestClient(
        test_app,
        raise_server_exceptions=False,
        base_url="http://127.0.0.1",
        headers={SESSION_HEADER: TEST_SESSION_TOKEN},
    ) as test_client:
        yield test_client

    test_app.dependency_overrides.clear()


# ============ Mock Data Fixtures ============


@pytest.fixture
def mock_llm(test_db_session):
    """Create mock base LLM for testing KB attachment.

    Args:
        test_db_session: Test database session.

    Returns:
        Llm entity with local=1, ready for KB attachment.
    """
    from src.entities.Llm import Llm

    llm = Llm(
        name="Test Base Model",
        description="Base model for testing",
        local=1,
        link="test/model/path",
        type="test",
        is_attached_to_kb=False,  # Boolean
        param_size=7.0,
        quantized=True,  # Boolean
    )
    test_db_session.add(llm)
    test_db_session.commit()
    test_db_session.refresh(llm)
    return llm


@pytest.fixture
def mock_llm_with_kb(test_db_session):
    """Create mock specialized LLM with an attached KnowledgeBase.

    Args:
        test_db_session: Test database session.

    Returns:
        Tuple of (Llm, KnowledgeBase).
    """
    from src.entities.Llm import Llm
    from src.entities.KnowledgeBase import KnowledgeBase
    from src.entities.KnowledgeDocument import KnowledgeDocument

    kb = KnowledgeBase()
    test_db_session.add(kb)
    test_db_session.flush()

    test_db_session.add(
        KnowledgeDocument(
            kb_id=kb.id,
            name="doc1.pdf",
            content_hash_sha256="0" * 64,
            size_bytes=1024,
        )
    )

    # Create LLM with KB attachment
    llm = Llm(
        name="Test Model with KB",
        description="Model with existing KB",
        local=1,
        link="test/model/path",
        type="test",
        is_attached_to_kb=True,  # Boolean
        kb_id=kb.id,
        param_size=7.0,
        quantized=True,  # Boolean
    )
    test_db_session.add(llm)
    test_db_session.commit()

    test_db_session.refresh(llm)
    test_db_session.refresh(kb)

    return llm, kb


# ============ MLX-specific fixtures (Phase 0 — refactor/mlx-server-subprocess) ============
#
# Shared infrastructure for the MLX server-mode refactor test suite. These
# fixtures are session-scoped to amortize the cost of downloading the test
# models across the whole suite, and skip cleanly on non-Apple-Silicon hosts
# so that Linux CI stays green.
#
# Two models are provided:
#
#   `mlx_test_model_path` — default, always available
#       repo: mlx-community/Qwen2.5-0.5B-Instruct-4bit
#       - Apache 2.0 (no HF license accept required, works in unattended CI)
#       - 4-bit quantized, ~280 MB on disk
#       - No <think> tokens (keeps text-only assertions simple)
#       - Standard ChatML template (validates apply_chat_template path)
#
#   `mlx_thinking_model_path` — opt-in via ERUDI_TEST_THINKING=1
#       repo: mlx-community/Qwen3-0.6B-4bit (override: ERUDI_MLX_THINKING_MODEL_REPO)
#       - Required to validate the #554 reasoning chain on a real server:
#         mlx_vlm.server's native split routes chain-of-thought to the
#         dedicated `delta.reasoning` field (which `Erudi_Chat_OpenAI`
#         carries to the runner's `thinking` events) and no
#         `<think>...</think>` marker leaks into `delta.content`.
#       - Without this fixture, a regression that dropped the reasoning on
#         the floor or leaked markers into the visible answer would be
#         invisible.
#
# Gemma-specific EOS regression coverage is opt-in via ERUDI_TEST_GEMMA=1
# (added in Phase 1 once we have the corresponding test).

MLX_TEST_MODEL_REPO = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
# The commit the fixture loads, so a new upload to the repo never changes the
# model under the tests. quality.yml downloads the same one before the suite.
MLX_TEST_MODEL_REVISION = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3"
MLX_TEST_THINKING_MODEL_REPO_DEFAULT = "mlx-community/Qwen3-0.6B-4bit"


def _download_mlx_model(
    repo_id: str, local_dir_env_var: str | None = None, revision: str | None = None
) -> Path:
    """Download (or reuse cache for) an MLX-quantized model from the HF Hub.

    Returns the absolute local path as a `Path`. Skips the calling test on:
      - non-MLX platforms (Linux CI, Mac Intel, etc.)
      - missing huggingface_hub
      - network failure with no local cache (offline dev)

    Args:
        repo_id: HF repo id, e.g. "mlx-community/Qwen2.5-0.5B-Instruct-4bit".
        local_dir_env_var: optional env var name that, if set and non-empty,
            overrides the HF cache directory for offline / pre-seeded setups.
        revision: optional commit to download (None: the repo's main branch).
    """
    if not is_mlx_platform():
        pytest.skip("MLX_Engine not selected on this platform — MLX fixture skipped")

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        pytest.skip(f"huggingface_hub not available: {exc}")

    # Treat "" as None so an unset env var doesn't get passed as an empty path.
    override = os.environ.get(local_dir_env_var) if local_dir_env_var else None
    local_dir = override or None

    try:
        local_path = snapshot_download(repo_id=repo_id, local_dir=local_dir, revision=revision)
    except Exception as exc:
        # Covers LocalEntryNotFoundError, HfHubHTTPError, ConnectionError, etc.
        # On offline runs with cold cache we skip rather than ERROR so the
        # rest of the suite is not blocked.
        pytest.skip(f"Cannot fetch MLX test model {repo_id!r} (offline?): {exc}")

    return Path(local_path)


@pytest.fixture(scope="session")
def mlx_test_model_path() -> Path:
    """Local path to the default MLX test model (no thinking tokens).

    See module-level comment for repo details and rationale.
    """
    return _download_mlx_model(
        MLX_TEST_MODEL_REPO,
        local_dir_env_var="ERUDI_MLX_TEST_MODEL_DIR",
        revision=MLX_TEST_MODEL_REVISION,
    )


@pytest.fixture(scope="session")
def mlx_thinking_model_path() -> Path:
    """Local path to an MLX test model that emits `<think>` tokens.

    Opt-in via ERUDI_TEST_THINKING=1 to keep the default suite fast. The repo
    can be overridden via ERUDI_MLX_THINKING_MODEL_REPO for forward
    compatibility (e.g. when newer thinking-capable MLX repos appear).
    """
    if os.environ.get("ERUDI_TEST_THINKING") != "1":
        pytest.skip(
            "Thinking-model integration tests are opt-in. "
            "Run with ERUDI_TEST_THINKING=1 to enable."
        )

    repo_id = os.environ.get(
        "ERUDI_MLX_THINKING_MODEL_REPO",
        MLX_TEST_THINKING_MODEL_REPO_DEFAULT,
    )
    return _download_mlx_model(
        repo_id,
        local_dir_env_var="ERUDI_MLX_THINKING_MODEL_DIR",
    )
