"""get_hf_api() returns a client that survives HF anonymous rate limiting (#108
follow-up). The build-time catalog snapshot generation fires hundreds of anonymous
metadata calls in a burst; a 429 must be retried (with backoff), not abort the build
or be swallowed as 'no result'. These are offline unit tests — the HfApi base
methods are stubbed."""

from types import SimpleNamespace

import httpx2
import pytest
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError

from src.core import config as cfg


def _http_error(status: int) -> HfHubHTTPError:
    resp = httpx2.Response(
        status, request=httpx2.Request("GET", "https://huggingface.co/api/models")
    )
    return HfHubHTTPError("boom", response=resp)


@pytest.fixture(autouse=True)
def _no_real_sleep(monkeypatch):
    # Don't actually wait through the backoff in tests.
    monkeypatch.setattr(cfg.time, "sleep", lambda *a, **k: None)


class TestRetryingHfApi:
    def test_list_models_retries_on_429_then_succeeds(self, monkeypatch):
        calls = {"n": 0}

        def fake(self, *a, **k):
            calls["n"] += 1
            if calls["n"] < 3:
                raise _http_error(429)
            return iter([SimpleNamespace(id="org/model")])

        monkeypatch.setattr(cfg.HfApi, "list_models", fake)
        api = cfg._RetryingHfApi(token=None)
        out = api.list_models(filter="mlx", search="x", limit=5)
        assert calls["n"] == 3
        assert [m.id for m in out] == ["org/model"]  # materialized, not a generator

    def test_model_info_retries_on_429_then_succeeds(self, monkeypatch):
        calls = {"n": 0}

        def fake(self, *a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _http_error(429)
            return SimpleNamespace(id="org/model")

        monkeypatch.setattr(cfg.HfApi, "model_info", fake)
        api = cfg._RetryingHfApi(token=None)
        assert api.model_info("org/model").id == "org/model"
        assert calls["n"] == 2

    def test_hf_hub_download_retries_on_429_then_succeeds(self, monkeypatch):
        # The sampling-hints capture (#388) fetches small files through this
        # client in a burst, so its downloads ride the same 429 ladder.
        calls = {"n": 0}

        def fake(self, *a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                raise _http_error(429)
            return "/p"

        monkeypatch.setattr(cfg.HfApi, "hf_hub_download", fake)
        api = cfg._RetryingHfApi(token=None)
        assert api.hf_hub_download("org/model", "generation_config.json") == "/p"
        assert calls["n"] == 2

    def test_non_429_propagates_without_retry(self, monkeypatch):
        calls = {"n": 0}

        def fake(self, *a, **k):
            calls["n"] += 1
            raise _http_error(404)

        monkeypatch.setattr(cfg.HfApi, "list_models", fake)
        api = cfg._RetryingHfApi(token=None)
        with pytest.raises(HfHubHTTPError):
            api.list_models(filter="mlx", limit=5)
        assert calls["n"] == 1  # a 404 is a real answer, not retried

    def test_list_models_honors_short_retry_budget(self, monkeypatch):
        """Interactive search (#210) passes a small budget so the ladder stays
        under the client timeout instead of running the full ~32s resync ladder."""
        calls = {"n": 0}
        slept = []
        monkeypatch.setattr(cfg.time, "sleep", lambda s: slept.append(s))

        def fake(self, *a, **k):
            calls["n"] += 1
            raise _http_error(429)

        monkeypatch.setattr(cfg.HfApi, "list_models", fake)
        api = cfg._RetryingHfApi(token=None)
        with pytest.raises(HfHubHTTPError):
            api.list_models(filter="mlx", limit=5, _max_retries=2, _max_backoff=4.0)

        # 2 retries => 3 attempts total, and the private kwargs never leak to HfApi.
        assert calls["n"] == 3
        backoffs = [s for s in slept if s != cfg._RetryingHfApi._PACE_SECONDS]
        assert backoffs == [1, 2]  # 2**0, 2**1, both under the 4s cap
        assert sum(backoffs) < 30  # far below the default resync ladder


def _unlocated(cause: Exception) -> LocalEntryNotFoundError:
    """What ``hf_hub_download`` raises when it cannot reach the Hub for an uncached file."""
    error = LocalEntryNotFoundError("cannot find the file on the Hub")
    error.__cause__ = cause
    return error


TRANSIENT = {
    "timeout": lambda: httpx2.ReadTimeout("slow"),
    "connection": lambda: httpx2.ConnectError("unreachable"),
    "cut off": lambda: httpx2.RemoteProtocolError("server disconnected"),
    "socket timeout": lambda: TimeoutError("timed out"),
    "500": lambda: _http_error(500),
    "503": lambda: _http_error(503),
    "download unreachable": lambda: _unlocated(httpx2.ConnectError("unreachable")),
    "download 502": lambda: _unlocated(_http_error(502)),
    "download 429": lambda: _unlocated(_http_error(429)),
}
DEFINITIVE = {
    "401": lambda: _http_error(401),
    "404": lambda: _http_error(404),
    "gated": lambda: GatedRepoError("gated", response=_http_error(401).response),
    "download without metadata": lambda: _unlocated(ValueError("no etag")),
}
CALLS = {
    "list_models": lambda api: api.list_models(author="org", limit=5),
    "model_info": lambda api: api.model_info("org/model"),
    "hf_hub_download": lambda api: api.hf_hub_download("org/model", "config.json"),
}


def _failing(monkeypatch, method, error, times):
    calls = {"n": 0}

    def fake(self, *a, **k):
        calls["n"] += 1
        if calls["n"] <= times:
            raise error()
        return iter(()) if method == "list_models" else "/p"

    monkeypatch.setattr(cfg.HfApi, method, fake)
    return calls


@pytest.mark.parametrize("method", CALLS)
@pytest.mark.parametrize("error", TRANSIENT.values(), ids=TRANSIENT)
def test_the_build_client_retries_a_transient_failure(monkeypatch, method, error):
    calls = _failing(monkeypatch, method, error, times=2)
    CALLS[method](cfg.catalog_hf_api())
    assert calls["n"] == 3


@pytest.mark.parametrize("error", DEFINITIVE.values(), ids=DEFINITIVE)
def test_the_build_client_takes_a_real_answer_at_once(monkeypatch, error):
    calls = _failing(monkeypatch, "hf_hub_download", error, times=9)
    with pytest.raises(type(error())):
        CALLS["hf_hub_download"](cfg.catalog_hf_api())
    assert calls["n"] == 1


def test_the_build_client_gives_up_after_its_retries(monkeypatch):
    calls = _failing(monkeypatch, "list_models", TRANSIENT["503"], times=99)
    with pytest.raises(HfHubHTTPError):
        CALLS["list_models"](cfg.catalog_hf_api())
    assert calls["n"] == 6


@pytest.mark.parametrize("method", CALLS)
def test_the_app_client_fails_at_once_without_a_network(monkeypatch, method):
    """Someone is waiting, offline or not: only the build sits out a failure."""
    calls = _failing(monkeypatch, method, TRANSIENT["connection"], times=9)
    with pytest.raises(httpx2.ConnectError):
        CALLS[method](cfg._RetryingHfApi(token=None))
    assert calls["n"] == 1
