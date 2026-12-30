"""The background refresh of the model catalog: what it asks, of whom, and what it refuses.

GitHub is a transport that answers in memory: a test here that opened a connection would fail
(``_no_remote_network``). The catalogs are signed with throwaway keys.
"""

import asyncio
import base64
import json
import logging
import threading
from urllib.parse import urlsplit

import httpx
import pytest

from src.core import build_flags
from src.core import catalog_trust as trust
from src.core import config
from src.database import catalog_refresh as refresh
from src.database import catalog_store as store
from src.database import core
from src.entities.Llm import Llm
from src.entities.StartupVariables import StartupVariables
from src.entities.UserSettings import UserSettings
from tests._catalog_signer import TEST_SEED, Signer, row

T0 = 1_790_000_000
ASSETS = "release-assets.githubusercontent.com"
NEW = row("org/New-GGUF")


class _Engine:
    FORMAT_TAG = "gguf"


def served(data: bytes) -> httpx.Response:
    """An answer whose body comes from the wire, as the app reads it."""

    async def body():
        yield data

    return httpx.Response(200, content=body())


class GitHub:
    """The release `catalog` behind its public address: a redirect, then the bytes."""

    def __init__(self):
        self.files: dict = {}
        self.requests: list[httpx.Request] = []
        self.answer = None  # a function of the request, tried first

    @property
    def asked(self) -> list[str]:
        """The assets asked for on github.com, in order."""
        return [r.url.path.split("/")[-1] for r in self.requests if r.url.host == "github.com"]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.answer is not None and (answer := self.answer(request)) is not None:
            return answer
        name = request.url.path.split("/")[-1]
        if name not in self.files:
            return httpx.Response(404)
        if request.url.host == "github.com":
            assert request.url.path.startswith("/erudi-app/erudi/releases/download/catalog/")
            return httpx.Response(302, headers={"location": f"https://{ASSETS}/{name}?sig=s3cret"})
        return served(self.files[name])


@pytest.fixture
def events():
    return []


@pytest.fixture(autouse=True)
def app(monkeypatch, tmp_path):
    """An app whose data folder is empty and that bundles the catalog ``T0``."""
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(config, "ROOT_DIR", tmp_path / "app")
    monkeypatch.setattr(config, "LLM_Engine", _Engine)
    bundle = tmp_path / "app" / "src" / "database"
    bundle.mkdir(parents=True)
    (bundle / "catalog_snapshot_gguf.json").write_text(json.dumps([row("org/Bundled-GGUF")]))
    at = {"sequence": T0, "generated_at": trust.generated_at(T0)}
    (bundle / "catalog_snapshot_version.json").write_text(json.dumps(at))
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", ())
    monkeypatch.setattr(refresh, "_state", refresh._State())
    for name in build_flags.SEAM_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def signer(monkeypatch):
    signer = Signer()
    monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", (signer.public,))
    return signer


@pytest.fixture
def github(monkeypatch):
    github = GitHub()
    build = refresh._client
    monkeypatch.setattr(refresh, "_client", lambda: build(transport=httpx.MockTransport(github)))
    return github


@pytest.fixture
def db(test_db_session, monkeypatch):
    """The refresh's own sessions, on the test's transaction."""

    monkeypatch.setattr(core, "SessionLocal", lambda: test_db_session)
    monkeypatch.setattr(test_db_session, "close", lambda: None)
    test_db_session.query(Llm).delete()
    test_db_session.query(StartupVariables).delete()
    test_db_session.add(StartupVariables(catalog_sequence=T0))
    test_db_session.add(Llm(name="B", link="org/Bundled-GGUF", local=0, type="qwen", is_base=True))
    test_db_session.commit()
    return test_db_session


def links(db, local=0):
    db.expire_all()
    return {m.link for m in db.query(Llm).filter(Llm.local == local)}


def said(caplog, level=logging.INFO):
    """What the refresh wrote for someone to read, at ``level`` exactly."""
    records = [r for r in caplog.records if r.levelno == level]
    return [r.getMessage() for r in records if "model catalog" in r.getMessage().lower()]


@pytest.fixture(autouse=True)
def _records(caplog):
    caplog.set_level(logging.DEBUG, logger="erudi")


# ---------------------------------------------------------------- a newer catalog


@pytest.mark.integration
class TestANewerCatalog:
    async def test_it_is_applied_saved_and_announced(self, signer, github, db, events, caplog):
        db.add(Llm(name="Mine", link="/models/7", local=1, type="qwen", is_base=True))
        db.add(Llm(name="Coming", link="/models/8", local=2, type="qwen", is_base=True))
        db.commit()
        github.files = signer.publish(T0 + 60, [NEW])

        await refresh.check(events.append)

        assert links(db) == {"org/New-GGUF"}
        assert links(db, local=1) == {"/models/7"} and links(db, local=2) == {"/models/8"}
        assert store.sequence_in_use("gguf") == T0 + 60
        assert db.query(StartupVariables).one().catalog_sequence == T0 + 60
        assert events == [
            {
                "event": "catalog_updated",
                "sequence": T0 + 60,
                "generated_at": trust.generated_at(T0 + 60),
            }
        ]
        (line,) = [m for m in said(caplog) if "refreshed" in m]
        assert str(T0 + 60) in line

    async def test_the_same_one_costs_its_manifest_alone(self, signer, github, db, events, caplog):
        github.files = signer.publish(T0 + 60, [NEW])
        await refresh.check(events.append)
        github.requests.clear()
        await refresh.check(events.append)
        assert github.asked == [trust.MANIFEST_NAME]
        assert len(events) == 1

    async def test_the_bundled_one_is_not_fetched_again(self, signer, github, db, events):
        github.files = signer.publish(T0, [NEW])
        await refresh.check(events.append)
        assert github.asked == [trust.MANIFEST_NAME]
        assert events == [] and links(db) == {"org/Bundled-GGUF"}

    async def test_an_older_signed_one_is_refused_even_after_the_cache_is_lost(
        self, signer, github, db, events, caplog
    ):
        github.files = signer.publish(T0 + 600, [NEW])
        await refresh.check(events.append)
        store.discard()
        github.files = signer.publish(T0 + 60, [row("org/Old-GGUF")])
        await refresh.check(events.append)
        assert links(db) == {"org/New-GGUF"}
        (line,) = said(caplog, logging.WARNING)
        assert "older" in line

    async def test_a_lost_cache_is_filled_again(self, signer, github, db, events):
        github.files = signer.publish(T0 + 60, [NEW])
        await refresh.check(events.append)
        store.discard()
        await refresh.check(events.append)
        assert store.sequence_in_use("gguf") == T0 + 60

    async def test_a_full_disk_changes_nothing(
        self, signer, github, db, events, monkeypatch, caplog
    ):
        github.files = signer.publish(T0 + 60, [NEW])

        def full(*_):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(store, "save", full)
        await refresh.check(events.append)
        db.rollback()
        assert links(db) == {"org/Bundled-GGUF"}
        assert db.query(StartupVariables).one().catalog_sequence == T0
        assert events == []
        (line,) = said(caplog, logging.WARNING)
        assert "No space left" in line

    async def test_a_commit_that_fails_leaves_the_catalog_for_the_next_check(
        self, signer, github, db, events, monkeypatch, caplog
    ):
        # The files are on the disk by then: they must not pass for the catalog in use.
        github.files = signer.publish(T0 + 60, [NEW])

        def lost():
            raise RuntimeError("server closed the connection unexpectedly")

        with monkeypatch.context() as broken:
            broken.setattr(db, "commit", lost)
            await refresh.check(events.append)
        assert links(db) == {"org/Bundled-GGUF"} and events == []
        assert [r.levelno for r in caplog.records if r.exc_info] == [logging.ERROR]

        await refresh.check(events.append)
        assert links(db) == {"org/New-GGUF"} and len(events) == 1
        assert store.sequence_in_use("gguf") == T0 + 60
        assert db.query(StartupVariables).one().catalog_sequence == T0 + 60

    async def test_a_catalog_the_database_refuses_is_not_saved(
        self, signer, github, db, events, caplog
    ):
        github.files = signer.publish(T0 + 60, [row("org/Bad", model_metadata="a\x00b")])
        await refresh.check(events.append)
        assert links(db) == {"org/Bundled-GGUF"}
        assert store.sequence_in_use("gguf") == T0 and events == []
        (record,) = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert record.exc_info


# ---------------------------------------------------------------- what is refused


def _alter(files, name=trust.MANIFEST_NAME):
    data = files[name]
    return {**files, name: data[:-3] + b"000"}


@pytest.fixture
def applied(monkeypatch):
    """Without a database: what would have been applied."""
    applied = []
    monkeypatch.setattr(refresh, "_highest_accepted", lambda: 0)
    monkeypatch.setattr(refresh, "_apply", lambda *a: applied.append(a[1].sequence))
    monkeypatch.setattr(refresh, "_enabled", lambda: True)
    return applied


@pytest.mark.unit
class TestRefusals:
    REFUSED = {
        "another key": lambda s: Signer().publish(T0 + 60, [NEW]),
        "an altered manifest": lambda s: _alter(s.publish(T0 + 60, [NEW])),
        "an altered payload": lambda s: _alter(
            s.publish(T0 + 60, [NEW]), trust.payload_name(T0 + 60)
        ),
        "a schema newer than the app": lambda s: s.publish(
            T0 + 60, [NEW], schema=2, min_app_schema=2
        ),
        "a date in the future": lambda s: s.publish(trust.MAX_SEQUENCE, [NEW]),
        "no base model": lambda s: s.publish(T0 + 60, [row("org/C", is_base=False)]),
        "not a manifest": lambda s: {trust.MANIFEST_NAME: b"<html>Sign in to the wifi</html>"},
    }

    @pytest.mark.parametrize("what", REFUSED)
    async def test_it_keeps_the_catalog_and_warns_once(
        self, signer, github, applied, events, caplog, what
    ):
        github.files = self.REFUSED[what](signer)
        await refresh.check(events.append)
        await refresh.check(events.append)
        assert applied == [] and events == []
        (line,) = said(caplog, logging.WARNING)
        assert line.isascii()
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]

    @pytest.mark.parametrize("name", [trust.MANIFEST_NAME, trust.payload_name(T0 + 60)])
    async def test_an_endless_answer_is_cut_at_the_cap(
        self, signer, github, applied, events, caplog, name
    ):
        github.files = signer.publish(T0 + 60, [NEW])
        size = len(github.files[trust.payload_name(T0 + 60)])
        sent = []

        async def endless():
            # Far past either cap, yet bounded: without the cap this test fails
            # instead of filling the computer's memory.
            while sum(sent) < 1024 * 1024:
                sent.append(1024)
                yield b"x" * 1024

        def answer(request):
            if request.url.host == ASSETS and request.url.path == f"/{name}":
                return httpx.Response(200, content=endless())

        github.answer = answer
        await refresh.check(events.append)
        assert applied == []
        cap = trust.MAX_MANIFEST_BYTES if name == trust.MANIFEST_NAME else size
        assert sum(sent) <= cap + 2048
        assert "larger than" in said(caplog, logging.WARNING)[0]

    @pytest.mark.parametrize(
        "location",
        [
            "http://release-assets.githubusercontent.com/m",
            "https://example.com/m",
            "https://githubusercontent.com.example.com/m",
            "https://evilgithubusercontent.com/m",
            "https://github.com@example.com/m",
            "https://github.com:8443/m",
            "file:///etc/passwd",
            "https://github.com/loop",
        ],
    )
    async def test_a_redirect_elsewhere_is_not_followed(
        self, signer, github, applied, events, caplog, location
    ):
        github.answer = lambda request: httpx.Response(302, headers={"location": location})
        await refresh.check(events.append)
        assert applied == []
        assert {r.url.host for r in github.requests} == {"github.com"}
        assert all(r.url.scheme == "https" and r.url.port is None for r in github.requests)
        assert len(github.requests) <= 1 + refresh.MAX_REDIRECTS
        assert len(said(caplog, logging.WARNING)) == 1


# ---------------------------------------------------------------- GitHub out of reach


@pytest.mark.unit
class TestOutOfReach:
    @pytest.mark.parametrize(
        "failure",
        [
            httpx.ConnectError("[Errno 8] nodename nor servname provided"),
            httpx.ConnectTimeout("timed out"),
            httpx.ReadTimeout("timed out"),
            httpx.RemoteProtocolError("peer closed connection"),
            404,
            429,
            503,
        ],
        ids=str,
    )
    async def test_it_is_said_once_and_is_no_warning(
        self, signer, github, applied, events, caplog, failure
    ):
        def answer(request):
            if isinstance(failure, int):
                return httpx.Response(failure)
            raise failure

        github.answer = answer
        for _day in range(3):
            await refresh.check(events.append)
        assert applied == [] and events == []
        assert len(said(caplog)) == 1
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    async def test_a_server_that_never_ends_is_left(
        self, signer, github, applied, events, monkeypatch, caplog
    ):
        monkeypatch.setattr(refresh, "CHECK_TIMEOUT_S", 0.05)

        async def drip():
            for _ in range(200):  # two seconds, past the bound under test
                await asyncio.sleep(0.01)
                yield b""

        github.answer = lambda request: httpx.Response(200, content=drip())
        await asyncio.wait_for(refresh.check(events.append), timeout=5)
        assert "TimeoutError" in said(caplog)[0]

    @pytest.mark.parametrize(
        "proxy", ["ftp://me:s3cret@127.0.0.1:21", "http://me:s3cret@127.0.0.1:99999"]
    )
    async def test_a_proxy_that_cannot_be_used_is_one_warning(
        self, signer, applied, events, monkeypatch, caplog, proxy
    ):
        monkeypatch.setenv("HTTPS_PROXY", proxy)
        for _day in range(2):
            assert await refresh.check(events.append) is False
        (line,) = said(caplog, logging.WARNING)
        assert "proxy" in line and "s3cret" not in caplog.text
        assert not [r for r in caplog.records if r.levelno > logging.WARNING or r.exc_info]

    async def test_only_an_answer_counts_as_one(self, signer, github, applied, events):
        assert await refresh.check(events.append) is False  # nothing published: a 404
        github.files = Signer().publish(T0 + 60, [NEW])
        assert await refresh.check(events.append) is True  # refused
        github.files = signer.publish(T0, [NEW])
        assert await refresh.check(events.append) is True  # nothing newer
        github.files = signer.publish(T0 + 60, [NEW])
        assert await refresh.check(events.append) is True

    async def test_no_address_of_the_transfer_reaches_the_log(
        self, signer, github, applied, events, caplog
    ):
        github.files = signer.publish(T0 + 60, [NEW])
        github.answer = lambda r: httpx.Response(500) if r.url.host == ASSETS else None
        await refresh.check(events.append)
        assert "s3cret" not in caplog.text


# ---------------------------------------------------------------- what is sent


@pytest.mark.unit
class TestTheRequest:
    async def test_it_says_nothing_of_the_user_or_the_computer(
        self, signer, github, applied, events
    ):
        github.files = signer.publish(T0 + 60, [NEW])
        await refresh.check(events.append)
        assert github.asked == [trust.MANIFEST_NAME, trust.payload_name(T0 + 60)]
        for request in github.requests:
            assert request.method == "GET" and request.content == b""
            assert dict(request.headers) == {
                "host": request.url.host,
                "user-agent": "Erudi",
                "accept": "*/*",
                "accept-encoding": "identity",
                "connection": "keep-alive",
            }

    async def test_turned_off_after_the_manifest_the_second_request_never_leaves(
        self, signer, github, applied, events, monkeypatch, caplog
    ):
        monkeypatch.setattr(refresh, "_enabled", lambda: False)
        github.files = signer.publish(T0 + 60, [NEW])
        await refresh.check(events.append)
        assert github.asked == [trust.MANIFEST_NAME]
        assert applied == [] and events == [] and said(caplog, logging.WARNING) == []

    async def test_a_cookie_is_never_sent_back(self, signer, github, applied, events):
        github.files = signer.publish(T0 + 60, [NEW])
        ordinary = GitHub()
        ordinary.files = github.files

        def answer(request):
            response = ordinary(request)
            response.headers["set-cookie"] = "id=42; Domain=github.com; Path=/"
            return response

        github.answer = answer
        await refresh.check(events.append)
        assert not [r for r in github.requests if "cookie" in r.headers]


# ---------------------------------------------------------------- when


class Clock:
    """The wall clock and the loop's sleeps: ``run`` sleeps in no time."""

    def __init__(self, monkeypatch, steps):
        self.now = 1_800_000_000.0
        self.checks: list[float] = []
        self._steps = list(steps)
        monkeypatch.setattr(refresh.time, "time", lambda: self.now)
        monkeypatch.setattr(refresh, "_sleep", self._sleep)

    async def _sleep(self, seconds):
        if not self._steps:
            raise asyncio.CancelledError
        step = self._steps.pop(0)
        self.now += seconds if step is None else step

    async def run(self, monkeypatch, enabled=lambda: True, answered=lambda at: True, lasts=0):
        start = self.now

        async def check(emit):
            at = self.now - start
            self.checks.append(at)
            self.now += lasts
            return answered(at)

        monkeypatch.setattr(refresh, "check", check)
        monkeypatch.setattr(refresh, "_enabled", enabled)
        with pytest.raises(asyncio.CancelledError):
            await refresh._run(lambda event: None)
        return self.checks


DAY = 86400


@pytest.mark.unit
class TestWhen:
    async def test_after_the_start_then_once_a_day(self, monkeypatch):
        ticks = 2 * DAY // refresh.TICK_S + 2
        checks = await Clock(monkeypatch, [None] * ticks).run(monkeypatch)
        assert len(checks) == 3
        assert checks[0] == refresh.FIRST_CHECK_DELAY_S > 0
        assert all(DAY <= b - a <= DAY + refresh.TICK_S for a, b in zip(checks, checks[1:]))

    async def test_out_of_reach_it_tries_again_sooner_then_less_and_less(self, monkeypatch):
        ticks = 16 * 3600 // refresh.TICK_S
        checks = await Clock(monkeypatch, [None] * ticks).run(
            monkeypatch, answered=lambda at: False
        )
        minutes = [round((b - a) / 60) for a, b in zip(checks, checks[1:])]
        assert minutes == [15, 30, 60, 120, 240, 240, 240]

    async def test_a_launch_before_the_wifi_is_up_catches_up_then_goes_back_to_a_day(
        self, monkeypatch
    ):
        # Out of reach twice, an answer, a day, out of reach again: the first wait is the
        # shortest again.
        answers = iter([False, False, True, False, True])
        ticks = 2 * DAY // refresh.TICK_S
        checks = await Clock(monkeypatch, [None] * ticks).run(
            monkeypatch, answered=lambda at: next(answers)
        )
        minutes = [round((b - a) / 60) for a, b in zip(checks, checks[1:])]
        assert minutes == [15, 30, 24 * 60, 15]

    async def test_the_wait_is_counted_from_the_start_of_a_check(self, monkeypatch):
        # A check may last two minutes: counted from its end, each day's would slip further.
        ticks = 5 * DAY // refresh.TICK_S
        checks = await Clock(monkeypatch, [None] * ticks).run(monkeypatch, lasts=600)
        assert all(b - a <= DAY for a, b in zip(checks, checks[1:])) and len(checks) > 4

    async def test_a_computer_that_slept_a_week_checks_once_when_it_wakes(self, monkeypatch):
        checks = await Clock(monkeypatch, [None, None, 7 * DAY, None, None]).run(monkeypatch)
        assert len(checks) == 2

    async def test_a_clock_set_back_does_not_stop_the_checks(self, monkeypatch):
        checks = await Clock(monkeypatch, [None, -400 * DAY, None, None]).run(monkeypatch)
        assert len(checks) == 2

    async def test_off_asks_nothing_and_on_again_checks_at_the_next_tick(self, monkeypatch):
        answers = iter([False, False, True, True, True])
        clock = Clock(monkeypatch, [None] * 5)
        checks = await clock.run(monkeypatch, enabled=lambda: next(answers))
        assert checks == [refresh.FIRST_CHECK_DELAY_S + 2 * refresh.TICK_S]

    async def test_settings_that_cannot_be_read_ask_nothing(self, monkeypatch, caplog):
        def broken():
            raise RuntimeError("the database is away")

        checks = await Clock(monkeypatch, [None] * 4).run(monkeypatch, enabled=broken)
        assert checks == []
        assert len(said(caplog, logging.WARNING)) == 1

    @pytest.mark.parametrize("stored, enabled", [(None, True), (True, True), (False, False)])
    def test_the_switch_is_the_one_of_the_settings(self, db, stored, enabled):
        db.query(UserSettings).delete()
        if stored is not None:
            db.add(UserSettings(catalog_refresh_enabled=stored))
        db.commit()
        assert refresh._enabled() is enabled

    async def test_without_a_committed_key_nothing_starts(self, github, events):
        refresh.start_catalog_refresh(events.append)
        assert refresh._state.task is None
        await refresh.stop_catalog_refresh()
        assert github.requests == []


# ---------------------------------------------------------------- the shutdown


@pytest.mark.unit
class TestTheShutdown:
    async def _start(self, monkeypatch, events):
        monkeypatch.setattr(refresh, "FIRST_CHECK_DELAY_S", 0)
        monkeypatch.setattr(refresh, "_enabled", lambda: True)
        refresh.start_catalog_refresh(events.append)

    async def test_a_transfer_in_flight_is_dropped_at_once(
        self, signer, github, applied, events, monkeypatch
    ):
        asked = asyncio.Event()

        async def never():
            asked.set()
            await asyncio.sleep(3600)
            yield b""

        github.answer = lambda request: httpx.Response(200, content=never())
        await self._start(monkeypatch, events)
        await asyncio.wait_for(asked.wait(), 5)
        started = asyncio.get_running_loop().time()
        refresh.request_catalog_refresh_stop()
        await refresh.stop_catalog_refresh()
        assert asyncio.get_running_loop().time() - started < 0.5
        assert refresh._state.task.cancelled() and applied == []

    async def test_a_write_in_progress_is_waited_for(self, signer, github, events, monkeypatch):
        # The database stops after this: the write must not be cut under it.
        writing, go_on, written = threading.Event(), threading.Event(), []

        def slow(*_):
            writing.set()
            go_on.wait(5)
            written.append(True)

        monkeypatch.setattr(refresh, "_highest_accepted", lambda: 0)
        monkeypatch.setattr(refresh, "_apply", slow)
        github.files = signer.publish(T0 + 60, [NEW])
        await self._start(monkeypatch, events)
        await asyncio.to_thread(writing.wait, 5)
        refresh.request_catalog_refresh_stop()
        stop = asyncio.create_task(refresh.stop_catalog_refresh())
        await asyncio.sleep(0.05)
        assert not stop.done()
        go_on.set()
        await stop
        assert written == [True] and events == []

    async def test_the_wait_is_bounded(self, signer, github, events, monkeypatch, caplog):
        writing, go_on = threading.Event(), threading.Event()

        def stuck(*_):
            writing.set()
            go_on.wait(10)

        monkeypatch.setattr(refresh, "_highest_accepted", lambda: 0)
        monkeypatch.setattr(refresh, "_apply", stuck)
        monkeypatch.setattr(refresh, "CATALOG_REFRESH_STOP_SECONDS", 0.1)
        github.files = signer.publish(T0 + 60, [NEW])
        await self._start(monkeypatch, events)
        await asyncio.to_thread(writing.wait, 5)
        refresh.request_catalog_refresh_stop()
        await asyncio.wait_for(refresh.stop_catalog_refresh(), 2)
        assert len(said(caplog, logging.WARNING)) == 1
        go_on.set()

    async def test_a_write_not_begun_does_not_begin(self, signer, db):
        refresh._state.stopping.set()
        files = signer.publish(T0 + 60, [NEW])
        manifest = trust.open_manifest(files[trust.MANIFEST_NAME])
        with pytest.raises(refresh._Stopped):
            refresh._apply(files[trust.MANIFEST_NAME], manifest, files[manifest.payload], [NEW])
        assert links(db) == {"org/Bundled-GGUF"}
        assert store.sequence_in_use("gguf") == T0


# ---------------------------------------------------------------- the seam


MOCK = "http://127.0.0.1:27999/catalog"


@pytest.mark.unit
class TestTheSeam:
    @pytest.fixture
    def armed(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ERUDI_DATA_ROOT", str(tmp_path))
        monkeypatch.setenv("ERUDI_MOCK_CATALOG_URL", MOCK)

    async def test_armed_it_reads_the_double_and_trusts_the_test_key(
        self, armed, github, applied, events
    ):
        files = Signer(TEST_SEED).publish(T0 + 60, [NEW])
        github.answer = lambda r: served(files[r.url.path.split("/")[-1]])
        refresh.arm_catalog_seam()
        await refresh.check(events.append)
        assert applied == [T0 + 60]
        assert {str(r.url).rsplit("/", 1)[0] for r in github.requests} == {MOCK}

    async def test_armed_it_takes_what_the_end_to_end_suite_publishes(
        self, armed, github, applied, events
    ):
        # Signed by frontend/e2e/helpers/catalog.js, whose own test holds the fixture to it.
        fixture = store.Path(__file__).parent / "fixtures" / "e2e_catalog.json"
        files = {k: base64.b64decode(v) for k, v in json.loads(fixture.read_text()).items()}
        github.answer = lambda r: served(files[r.url.path.split("/")[-1]])
        refresh.arm_catalog_seam()
        await refresh.check(events.append)
        assert applied == [1_790_000_060]

    def test_armed_it_ignores_the_proxy_of_the_computer(self, armed, monkeypatch):
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        proxied = httpx.URL(MOCK)
        direct = refresh._client()
        assert direct._transport_for_url(proxied) is not direct._transport
        refresh.arm_catalog_seam()
        double = refresh._client()
        assert double._transport_for_url(proxied) is double._transport

    async def test_armed_it_never_leaves_the_double(self, armed, github, applied, events):
        github.answer = lambda r: httpx.Response(
            302, headers={"location": "https://github.com/erudi-app/erudi/x"}
        )
        refresh.arm_catalog_seam()
        await refresh.check(events.append)
        assert {urlsplit(str(r.url)).hostname for r in github.requests} == {"127.0.0.1"}

    async def test_a_release_refuses_the_address_and_the_key(
        self, armed, github, applied, events, monkeypatch, caplog
    ):
        # The lock as a release has it: frozen, SMOKE_BUILD compiled False.
        monkeypatch.setattr(build_flags, "_frozen", lambda: True)
        monkeypatch.setattr(build_flags, "compiled_smoke_build", lambda: False)
        committed = Signer()
        monkeypatch.setattr(trust, "CATALOG_PUBLIC_KEYS", (committed.public,))
        github.files = Signer(TEST_SEED).publish(T0 + 60, [NEW])

        refresh.arm_catalog_seam()
        await refresh.check(events.append)

        assert trust.CATALOG_PUBLIC_KEYS == (committed.public,)
        assert {r.url.host for r in github.requests} == {"github.com", ASSETS}
        assert applied == []
        assert "signature" in said(caplog, logging.WARNING)[0]

    def test_a_release_without_a_key_starts_nothing_whatever_the_variable(
        self, armed, events, monkeypatch
    ):
        monkeypatch.setattr(build_flags, "_frozen", lambda: True)
        monkeypatch.setattr(build_flags, "compiled_smoke_build", lambda: False)
        refresh.arm_catalog_seam()
        refresh.start_catalog_refresh(events.append)
        assert refresh._state.task is None

    def test_without_a_data_root_it_refuses(self, armed, monkeypatch):
        monkeypatch.delenv("ERUDI_DATA_ROOT")
        refresh.arm_catalog_seam()
        assert trust.CATALOG_PUBLIC_KEYS == ()

    @pytest.mark.parametrize("value", ["https://github.com/x", "http://127.0.0.1.evil.com/", "x"])
    def test_an_address_off_this_computer_fails_the_start(self, armed, monkeypatch, value):
        monkeypatch.setenv("ERUDI_MOCK_CATALOG_URL", value)
        with pytest.raises(Exception, match="ERUDI_MOCK_CATALOG_URL"):
            refresh.arm_catalog_seam()

    def test_the_test_key_is_in_the_seam_package_alone(self):
        key = Signer(TEST_SEED).public
        source = store.Path(refresh.__file__).parents[1]
        holders = [
            p.relative_to(source).as_posix()
            for p in source.rglob("*.py")
            if key in p.read_text(encoding="utf-8")
        ]
        assert holders == ["seams/catalog.py"]
