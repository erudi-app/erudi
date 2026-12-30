"""The background refresh of the model catalog (#403).

Every week the catalog is published, signed, on the GitHub release ``catalog``
(docs/dev/catalog-publication.md). While the app runs, a task of its own asks for the signed
manifest shortly after the start, then once a day, and fetches the payload only when the
manifest names a newer catalog than the one in use. The catalog is then applied in place by the
reconcile every boot runs (``Database_Seeder.apply_catalog``: installed models are never
touched) and saved for the next start (``src.database.catalog_store``), in that order and in one
transaction: a catalog is saved only if the database took it.

Whatever goes wrong, the catalog in use stays. Nothing here is read before
``src.core.catalog_trust`` authenticated it, and the highest sequence ever applied, kept in the
database, refuses an older catalog however well signed.

The task never holds the event loop: the transfer is asynchronous, and the files, the
verification and the database run in a thread. ``Refresh the model catalog`` in Settings turns it
off, and without a committed public key it never starts.
"""

import asyncio
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import httpx

from src.core import catalog_trust as trust
from src.core import config
from src.core.build_flags import smoke_build_enabled
from src.core.logging import logger
from src.database import catalog_store, core
from src.entities.StartupVariables import StartupVariables
from src.entities.UserSettings import UserSettings

RELEASE_URL = "https://github.com/erudi-app/erudi/releases/download/catalog"

# After the start, once the first screen has made its own requests.
FIRST_CHECK_DELAY_S = 10
CHECK_EVERY_S = 24 * 3600
# How often the task looks at the clock. A sleep of a day would not count the time the computer
# itself sleeps; the wall clock read at each tick does.
TICK_S = 15 * 60

CHECK_TIMEOUT_S = 120  # one check, both transfers
_HTTP_TIMEOUT = httpx.Timeout(15.0)  # one connection, or one read
MAX_REDIRECTS = 3
# github.com redirects a release's files to its own storage.
_GITHUB = "github.com"
_GITHUB_STORAGE = ".githubusercontent.com"

# How long the shutdown waits for a catalog being written, counted from its request
# (backend/tests/fixtures/shutdown_budget.json).
CATALOG_REFRESH_STOP_SECONDS = 2.0

Emit = Callable[[Dict[str, Any]], None]


class _Unavailable(Exception):
    """GitHub did not give the file: the network, or its answer."""


class _Stopped(Exception):
    """The app is stopping: nothing was written."""


class _State:
    def __init__(self) -> None:
        self.mock_url: Optional[str] = None
        self.task: Optional[asyncio.Task] = None
        self.applying: Optional[asyncio.Future] = None
        self.stopping = threading.Event()
        self.stop_requested_at = 0.0
        self.last_failure = ""


_state = _State()


# ---------------------------------------------------------------- the transfer


def arm_catalog_seam() -> None:
    """In a test build, read the catalog from a double on this computer
    (``src.seams.catalog``). Before the first catalog is read: it changes the trusted key."""
    if smoke_build_enabled():
        from src.seams.catalog import arm_catalog_double

        _state.mock_url = arm_catalog_double()


def _client(**kwargs) -> httpx.AsyncClient:
    # The environment gives the system's proxy and certificates, except to a double.
    return httpx.AsyncClient(
        timeout=_HTTP_TIMEOUT,
        trust_env=_state.mock_url is None,
        headers={"User-Agent": "Erudi", "Accept-Encoding": "identity"},
        **kwargs,
    )


def _allowed(url: httpx.URL) -> bool:
    if _state.mock_url is not None:
        double = httpx.URL(_state.mock_url)
        return (url.scheme, url.host, url.port) == (double.scheme, double.host, double.port)
    return (
        url.scheme == "https"
        and url.port is None
        and not url.userinfo
        and (url.host == _GITHUB or url.host.endswith(_GITHUB_STORAGE))
    )


async def _get(client: httpx.AsyncClient, name: str, cap: int) -> bytes:
    """A file of the release, at most ``cap`` bytes of it, whatever the server sends."""
    url = httpx.URL(f"{_state.mock_url or RELEASE_URL}/{name}")
    for _hop in range(1 + MAX_REDIRECTS):
        if not _allowed(url):
            raise trust.CatalogRefused("the download was redirected outside GitHub")
        client.cookies.clear()
        async with client.stream("GET", url) as response:
            if response.has_redirect_location:
                url = url.join(response.headers["location"])
                continue
            if response.status_code != 200:
                raise _Unavailable(f"HTTP {response.status_code}")
            data = bytearray()
            async for chunk in response.aiter_raw():
                data += chunk
                if len(data) > cap:
                    raise trust.CatalogRefused(f"the file is larger than {cap} bytes")
            return bytes(data)
    raise trust.CatalogRefused("the download was redirected too many times")


# ---------------------------------------------------------------- one check


def _highest_accepted() -> int:
    db = core.SessionLocal()
    try:
        startup_vars = db.query(StartupVariables).first()
        return startup_vars.catalog_sequence if startup_vars else 0
    finally:
        db.close()


def _apply(
    signed: bytes, manifest: trust.Manifest, payload: bytes, rows: List[Dict[str, Any]]
) -> None:
    from src.database.seed import Database_Seeder

    if _state.stopping.is_set():
        raise _Stopped
    db = core.SessionLocal()
    try:
        Database_Seeder().apply_catalog(
            db,
            catalog_store.Catalog(rows, manifest.sequence),
            before_commit=lambda: catalog_store.save(signed, manifest.payload, payload),
        )
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def _verify_and_apply(signed: bytes, manifest: trust.Manifest, payload: bytes, tag: str) -> None:
    rows = catalog_store.rows_of(trust.open_payload(manifest, payload), tag)
    _apply(signed, manifest, payload, rows)


async def _refresh() -> Optional[trust.Manifest]:
    """Take the published catalog when it is newer than the one in use; its manifest then."""
    tag = config.LLM_Engine.FORMAT_TAG
    in_use = await asyncio.to_thread(catalog_store.sequence_in_use, tag)
    floor = max(in_use, await asyncio.to_thread(_highest_accepted))
    try:
        async with asyncio.timeout(CHECK_TIMEOUT_S):
            # Building the client reads the certificates and the system's proxy.
            async with await asyncio.to_thread(_client) as client:
                signed = await _get(client, trust.MANIFEST_NAME, trust.MAX_MANIFEST_BYTES)
                manifest = trust.open_manifest(signed, floor)
                if manifest.sequence <= in_use:
                    return None
                payload = await _get(client, manifest.payload, manifest.size)
    except (httpx.HTTPError, OSError) as e:  # a TimeoutError is an OSError
        raise _Unavailable(f"{type(e).__name__}: {e}") from e
    except httpx.InvalidURL as e:
        raise trust.CatalogRefused("the download was redirected to no address") from e
    # Kept apart from the task: a cancelled wait does not stop a thread, and the shutdown waits
    # for this one before it stops the database.
    _state.applying = asyncio.get_running_loop().run_in_executor(
        None, _verify_and_apply, signed, manifest, payload, tag
    )
    await asyncio.shield(_state.applying)
    return manifest


def _say(level: str, message: str, **kwargs) -> None:
    """One record per failure, not one a day while it lasts."""
    if message == _state.last_failure:
        level, kwargs = "debug", {}
    _state.last_failure = message
    getattr(logger, level)(message, **kwargs)


async def check(emit: Emit) -> None:
    """Look for a newer catalog once. Any failure keeps the one in use and is logged here."""
    try:
        manifest = await _refresh()
    except _Unavailable as e:
        _say("info", f"No newer model catalog could be fetched, keeping the one in use: {e}")
    except trust.CatalogRefused as e:
        _say("warning", f"The published model catalog is refused, keeping the one in use: {e}")
    except _Stopped:
        logger.info("The app is stopping: the newer model catalog is left for the next start")
    except OSError as e:
        _say("warning", f"The newer model catalog could not be saved, keeping the one in use: {e}")
    except Exception as e:
        _say(
            "error",
            f"The model catalog could not be refreshed, keeping the one in use: {e}",
            exc_info=True,
        )
    else:
        _state.last_failure = ""
        if manifest is None:
            logger.debug("The model catalog in use is the published one")
            return
        logger.info(f"Model catalog refreshed: {manifest.sequence}, {manifest.generated_at}")
        emit(
            {
                "event": "catalog_updated",
                "sequence": manifest.sequence,
                "generated_at": manifest.generated_at,
            }
        )


# ---------------------------------------------------------------- the task


def _enabled() -> bool:
    db = core.SessionLocal()
    try:
        settings = db.query(UserSettings).first()
        return settings.catalog_refresh_enabled if settings else True
    finally:
        db.close()


async def _asked_for() -> bool:
    try:
        return await asyncio.to_thread(_enabled)
    except Exception as e:
        # The user may have said no: nothing is asked until the answer can be read.
        _say("warning", f"The model catalog is not refreshed, its setting cannot be read: {e}")
        return False


_sleep = asyncio.sleep


async def _run(emit: Emit) -> None:
    await _sleep(FIRST_CHECK_DELAY_S)
    last: Optional[float] = None
    while True:
        now = time.time()
        # A clock set back would otherwise put the next check off for as long.
        due = last is None or now < last or now - last >= CHECK_EVERY_S
        if due and await _asked_for():
            last = now
            await check(emit)
        await _sleep(TICK_S)


def start_catalog_refresh(emit: Emit) -> None:
    """Start the task, once the boot's own catalog write is done: from then on this task is the
    only writer of the remote catalog, one check at a time."""
    _state.stopping.clear()
    _state.task = _state.applying = None
    if trust.CATALOG_PUBLIC_KEYS:
        _state.task = asyncio.create_task(_run(emit), name="catalog-refresh")


def request_catalog_refresh_stop() -> None:
    """Drop the transfer in flight and let no write begin."""
    _state.stopping.set()
    _state.stop_requested_at = time.monotonic()
    if _state.task is not None:
        _state.task.cancel()


async def stop_catalog_refresh() -> None:
    """Wait for the task, and for a catalog being written, before the database stops."""
    pending = {f for f in (_state.task, _state.applying) if f is not None}
    if not pending:
        return
    left = _state.stop_requested_at + CATALOG_REFRESH_STOP_SECONDS - time.monotonic()
    done, running = await asyncio.wait(pending, timeout=max(left, 0))
    for future in done:
        if not future.cancelled():
            future.exception()  # read, so it is not reported as lost; `check` logs its own
    if running:
        logger.warning(
            "The model catalog was still being written when the app stopped; "
            "the database drops what was not committed"
        )
