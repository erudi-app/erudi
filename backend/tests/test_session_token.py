"""The per-launch session token of the local API (#89).

Every request to the backend carries ``X-Erudi-Session``, the token the
Electron main process mints for its launch and hands to the backend through
the ``ERUDI_SESSION_TOKEN`` environment variable. CORS and host pinning keep a
web page from READING the API; the token keeps it from USING it, sandboxed
``Origin: null`` iframes included.
"""

import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core import session_token
from src.core.api import add_middleware, lifespan_session_warning
from src.core.session_token import (
    SESSION_HEADER,
    SESSION_TOKEN_ENV,
    SessionTokenSetting,
    take_session_token,
)

TOKEN = "t" * 43
OTHER = "u" * 43


def _app(setting: SessionTokenSetting) -> FastAPI:
    app = FastAPI()
    add_middleware(app, session=setting)

    @app.get("/erudi/ping")
    def ping():
        return {"pong": True}

    return app


def _client(setting=SessionTokenSetting(TOKEN, None)) -> TestClient:
    return TestClient(_app(setting), raise_server_exceptions=False, base_url="http://127.0.0.1")


def _error(response) -> dict:
    body = response.json()
    assert body["success"] is False
    return body["error"]


@pytest.mark.unit
class TestEveryRequestCarriesTheToken:
    def test_the_right_token_is_served(self):
        response = _client().get("/erudi/ping", headers={SESSION_HEADER: TOKEN})
        assert response.status_code == 200
        assert response.json() == {"pong": True}

    def test_a_request_without_the_header_is_refused(self):
        response = _client().get("/erudi/ping")
        assert response.status_code == 401
        assert _error(response)["type"] == "SESSION_TOKEN_REQUIRED"

    def test_a_wrong_token_is_refused(self):
        response = _client().get("/erudi/ping", headers={SESSION_HEADER: OTHER})
        assert response.status_code == 401
        assert _error(response)["type"] == "SESSION_TOKEN_INVALID"

    def test_an_empty_header_is_a_missing_token(self):
        response = _client().get("/erudi/ping", headers={SESSION_HEADER: ""})
        assert response.status_code == 401
        assert _error(response)["type"] == "SESSION_TOKEN_REQUIRED"

    def test_a_prefix_of_the_token_is_refused(self):
        response = _client().get("/erudi/ping", headers={SESSION_HEADER: TOKEN[:-1]})
        assert response.status_code == 401
        assert _error(response)["type"] == "SESSION_TOKEN_INVALID"

    def test_no_path_is_exempt(self):
        # An unknown route, the OpenAPI schema and the docs page answer 401 too:
        # the refusal comes before routing, so nothing is reachable without it.
        client = _client()
        for path in ("/erudi/nowhere", "/openapi.json", "/docs", "/erudi/health/"):
            assert client.get(path).status_code == 401, path

    def test_every_method_is_guarded(self):
        client = _client()
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            assert client.request(method, "/erudi/ping").status_code == 401, method

    def test_the_comparison_is_constant_time(self, monkeypatch):
        calls = []
        real = session_token.hmac.compare_digest

        def spy(a, b):
            calls.append((a, b))
            return real(a, b)

        monkeypatch.setattr(session_token.hmac, "compare_digest", spy)
        _client().get("/erudi/ping", headers={SESSION_HEADER: OTHER})
        assert calls == [(OTHER.encode(), TOKEN.encode())]


@pytest.mark.unit
class TestTheBrowserSide:
    def test_a_preflight_needs_no_token(self):
        # The browser sends no custom header on a preflight: CORS answers it
        # before the token is looked at, so the renderer's real request can follow.
        response = _client().options(
            "/erudi/ping",
            headers={
                "Origin": "null",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,x-erudi-session",
            },
        )
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == "null"
        assert "x-erudi-session" in response.headers["access-control-allow-headers"].lower()

    def test_a_refusal_is_readable_by_the_renderer(self):
        # Without the CORS grant the renderer would see a network failure and
        # retry; the refusal carries it, so the window reads the 401 itself.
        response = _client().get("/erudi/ping", headers={"Origin": "http://localhost:3000"})
        assert response.status_code == 401
        assert response.headers["access-control-allow-origin"] == "http://localhost:3000"

    def test_a_foreign_origin_gets_no_grant_on_a_refusal(self):
        response = _client().get("/erudi/ping", headers={"Origin": "https://evil.example"})
        assert response.status_code == 401
        assert "access-control-allow-origin" not in response.headers

    def test_a_rebound_host_is_refused_before_the_token(self):
        response = _client().get("/erudi/ping", headers={"Host": "attacker.example"})
        assert response.status_code == 400


@pytest.mark.unit
class TestABackendWithoutAToken:
    def test_it_refuses_every_request(self):
        client = _client(SessionTokenSetting(None, "missing"))
        for headers in ({}, {SESSION_HEADER: TOKEN}, {SESSION_HEADER: ""}):
            response = client.get("/erudi/ping", headers=headers)
            assert response.status_code == 401
            assert _error(response)["type"] == "SESSION_TOKEN_NOT_CONFIGURED"
            assert SESSION_TOKEN_ENV in _error(response)["message"]

    def test_the_boot_says_so_once(self, caplog):
        app = _app(SessionTokenSetting(None, "missing"))
        with caplog.at_level(logging.INFO, logger="erudi"):
            lifespan_session_warning(app)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert SESSION_TOKEN_ENV in warnings[0].getMessage()
        assert "refuses every request" in warnings[0].getMessage()

    def test_a_malformed_token_is_named_as_such(self, caplog):
        app = _app(SessionTokenSetting(None, "malformed"))
        with caplog.at_level(logging.INFO, logger="erudi"):
            lifespan_session_warning(app)
        (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert "malformed" in warning.getMessage()

    def test_a_configured_backend_says_nothing(self, caplog):
        app = _app(SessionTokenSetting(TOKEN, None))
        with caplog.at_level(logging.INFO, logger="erudi"):
            lifespan_session_warning(app)
        assert not caplog.records


@pytest.mark.unit
class TestReadingTheToken:
    def test_the_variable_is_read_and_removed(self, monkeypatch):
        # Removed so the inference, embedding and database children the
        # backend starts never inherit it.
        monkeypatch.setenv(SESSION_TOKEN_ENV, TOKEN)
        assert take_session_token() == SessionTokenSetting(TOKEN, None)
        import os

        assert SESSION_TOKEN_ENV not in os.environ

    def test_an_unset_variable_is_missing(self, monkeypatch):
        monkeypatch.delenv(SESSION_TOKEN_ENV, raising=False)
        assert take_session_token() == SessionTokenSetting(None, "missing")

    def test_an_empty_variable_is_missing(self, monkeypatch):
        monkeypatch.setenv(SESSION_TOKEN_ENV, "")
        assert take_session_token() == SessionTokenSetting(None, "missing")

    @pytest.mark.parametrize(
        "value",
        ["short", "x" * 31, "a b" * 20, "é" * 40, "x" * 513, "+/=" * 15],
        ids=["short", "31-chars", "spaces", "non-ascii", "too-long", "not-url-safe"],
    )
    def test_a_weak_or_odd_token_is_refused(self, monkeypatch, value):
        # Fail closed: a value that could be guessed, or that no header can
        # carry intact, configures no token at all.
        monkeypatch.setenv(SESSION_TOKEN_ENV, value)
        assert take_session_token() == SessionTokenSetting(None, "malformed")

    def test_the_minted_shape_is_accepted(self, monkeypatch):
        # Electron mints 32 random bytes in base64url: 43 characters.
        import base64
        import secrets

        minted = base64.urlsafe_b64encode(secrets.token_bytes(32)).decode().rstrip("=")
        monkeypatch.setenv(SESSION_TOKEN_ENV, minted)
        assert take_session_token().token == minted


@pytest.mark.unit
class TestNothingLeaksTheToken:
    def test_no_record_carries_a_token(self, caplog):
        client = _client()
        with caplog.at_level(logging.DEBUG):
            client.get("/erudi/ping", headers={SESSION_HEADER: TOKEN})
            client.get("/erudi/ping", headers={SESSION_HEADER: OTHER})
            client.get("/erudi/ping")
        text = "\n".join(r.getMessage() for r in caplog.records)
        assert TOKEN not in text
        assert OTHER not in text

    def test_a_refusal_is_one_info_record(self, caplog):
        client = _client()
        with caplog.at_level(logging.DEBUG, logger="erudi"):
            client.post("/erudi/ping", headers={SESSION_HEADER: OTHER})
        refusals = [r for r in caplog.records if "SESSION_TOKEN" in r.getMessage()]
        assert len(refusals) == 1
        assert refusals[0].levelno == logging.INFO
        assert refusals[0].getMessage().startswith("POST /erudi/ping -> 401 SESSION_TOKEN_INVALID:")

    def test_no_response_echoes_the_token(self):
        response = _client().get("/erudi/ping", headers={SESSION_HEADER: OTHER})
        assert OTHER not in response.text
        assert TOKEN not in response.text
        assert TOKEN not in str(response.headers)


@pytest.mark.unit
def test_the_app_reads_its_token_from_the_environment(monkeypatch):
    # add_middleware without an explicit setting takes the variable: the
    # production app (src.main) is built that way.
    monkeypatch.setenv(SESSION_TOKEN_ENV, TOKEN)
    app = FastAPI()
    add_middleware(app)

    @app.get("/erudi/ping")
    def ping():
        return {}

    client = TestClient(app, base_url="http://127.0.0.1")
    assert client.get("/erudi/ping").status_code == 401
    assert client.get("/erudi/ping", headers={SESSION_HEADER: TOKEN}).status_code == 200


@pytest.mark.unit
class TestTheRequestsAPageCanShape:
    # A page sends what it likes without the token: none of it reaches a
    # handler, and none of it can write a record of its own into the log.

    def test_an_options_request_that_is_no_preflight_is_refused(self):
        response = _client().options("/erudi/ping", headers={"Origin": "null"})
        assert response.status_code == 401

    def test_a_head_request_is_refused(self):
        assert _client().head("/erudi/ping").status_code == 401

    def test_a_preflight_without_an_origin_is_refused(self):
        response = _client().options(
            "/erudi/ping", headers={"Access-Control-Request-Method": "GET"}
        )
        assert response.status_code == 401

    def test_a_path_cannot_forge_a_log_record(self, caplog):
        forged = "2026-12-29 00:00:00 - ERROR - forged"
        with caplog.at_level(logging.DEBUG):
            _client().get(f"/erudi/x%0A{forged.replace(' ', '%20')}%0D%E2%80%A8end")
        messages = [r.getMessage() for r in caplog.records]
        assert messages, "the refusal and the access line are written"
        for message in messages:
            # One line per record: the path's line breaks are written escaped.
            assert message.splitlines() == [message], message
        refusal = next(m for m in messages if "SESSION_TOKEN_REQUIRED" in m)
        assert "/erudi/x%0A2026-12-29" in refusal
        assert "%0D" in refusal and "%E2%80%A8" in refusal

    def test_a_long_path_is_cut(self, caplog):
        with caplog.at_level(logging.DEBUG, logger="erudi"):
            _client().get("/erudi/" + "a" * 5000)
        refusal = next(r.getMessage() for r in caplog.records if "SESSION_TOKEN" in r.getMessage())
        assert len(refusal) < 1000
        assert "(5007 chars)" in refusal
