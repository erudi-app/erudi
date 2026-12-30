"""User settings singleton + web-search toggles (issue #310).

Three layers, following the startup-domain pattern:
1. Entity: ``UserSettings`` singleton (mirrors ``StartupVariables``) with
   ``web_search_enabled`` defaulting to False (opt-in egress: nothing leaves
   the machine until the user says so).
2. Repository + endpoints: GET/PUT ``/erudi/user_settings/``.
3. Conversation wiring: ``web_search_enabled`` column copied from the GLOBAL
   default at creation (the conversation owns it afterwards — a later global
   change never retro-affects existing conversations), exposed on the
   conversation GET/POST/PATCH like temperature, and threaded into
   ``plan_turn`` on every turn (conversation: per-conversation flag; arena:
   the global setting — arena panels have no conversation row).
"""

import pytest

from src.agents import reasoning_effort as reasoning_effort_module
from src.agents.kb_mode import TurnPlan
from src.agents.reasoning_effort import ReasoningLever
from src.domains.user_settings.repository import User_Settings_Repository
from src.engines.reasoning_lever import LeverVerdict
from src.entities.UserSettings import UserSettings

pytestmark = pytest.mark.unit


# ============ Entity ============


class TestUserSettingsEntity:
    """The entity's own validators, behind the schema: Pydantic refuses these
    values before a PUT reaches them, so they are tested here directly."""

    def test_the_boolean_validator_covers_every_flag(self):
        for field in (
            "web_search_enabled",
            "auto_update_enabled",
            "auto_download_updates",
            "auto_install_updates",
            "system_notifications_enabled",
            "catalog_refresh_enabled",
        ):
            settings = UserSettings()
            with pytest.raises(ValueError):
                setattr(settings, field, "yes")

    def test_language_validator_rejects_unknown_code(self):
        settings = UserSettings()
        with pytest.raises(ValueError):
            settings.language = "de"

    def test_inference_backend_validator_rejects_unknown_value(self):
        settings = UserSettings()
        with pytest.raises(ValueError):
            settings.inference_backend = "gpu"

    def test_reasoning_effort_validator_rejects_unknown_level(self):
        settings = UserSettings()
        with pytest.raises(ValueError):
            settings.default_reasoning_effort = "extra-high"

    # An int that is not offered, then a float and a bool equal to an offered
    # value (15.0 == 15, False == 0), which only the type check refuses.
    @pytest.mark.parametrize("minutes", [1, 15.0, False])
    def test_idle_unload_validator_rejects_other_values(self, minutes):
        settings = UserSettings()
        with pytest.raises(ValueError):
            settings.idle_unload_minutes = minutes


# ============ Repository ============


class TestUserSettingsRepository:
    def test_get_without_a_row_reads_none_and_writes_nothing(self, test_db_session):
        # A missing singleton IS the defaults (the resolver's constants): the
        # read conversation creation and arena turns make must not write one.
        repo = User_Settings_Repository(test_db_session)
        assert repo.get() is None
        assert test_db_session.query(UserSettings).count() == 0


# ============ Endpoints ============


# Every setting as GET answers it on a fresh install, the one literal of the
# whole payload: a new setting is added here and in the rows that change it.
DEFAULTS = {
    # Opt-in egress: nothing leaves the machine until the user says so.
    "web_search_enabled": False,
    "language": "en",
    # A fresh install behaves as it did before the setting existed, otherwise
    # everyone silently stops receiving updates.
    "auto_update_enabled": True,
    # Nothing is downloaded or installed until the user opts in (#563).
    "auto_download_updates": False,
    "auto_install_updates": False,
    "inference_backend": "auto",
    # The level at which a model that reasons naturally behaves exactly as it
    # did before the setting existed.
    "default_reasoning_effort": "medium",
    "default_compaction_threshold": 80,
    # #619: the delay every release had before the setting.
    "idle_unload_minutes": 5,
    # An answer that ends out of sight is announced unless the user says no.
    "system_notifications_enabled": True,
    # The catalog follows the weekly publication unless the user says no (#403).
    "catalog_refresh_enabled": True,
}

# (earlier PUTs, the PUT under test, what differs from DEFAULTS afterwards):
# a partial update writes what it sends and leaves every other setting alone.
PARTIAL_UPDATES = {
    # A False is written, not skipped as "not sent".
    "web_search_back_off": ([{"web_search_enabled": True}], {"web_search_enabled": False}, {}),
    "language_keeps_web_search": (
        [{"web_search_enabled": True}],
        {"language": "es"},
        {"web_search_enabled": True, "language": "es"},
    ),
    "web_search_keeps_language": (
        [{"language": "zh"}],
        {"web_search_enabled": True},
        {"web_search_enabled": True, "language": "zh"},
    ),
    # Once refused, automatic updates stay refused across reads: a value that
    # did not persist would let updates resume.
    "auto_update": (
        [{"web_search_enabled": True}, {"language": "fr"}],
        {"auto_update_enabled": False},
        {"web_search_enabled": True, "language": "fr", "auto_update_enabled": False},
    ),
    "update_opt_in": (
        [{"auto_update_enabled": False}],
        {"auto_install_updates": True},
        {"auto_update_enabled": False, "auto_install_updates": True},
    ),
    # A user whose GPU the bundled CUDA build cannot drive opts into CPU once
    # and the app honours it on every later boot.
    "inference_backend": (
        [{"web_search_enabled": True}, {"language": "fr"}],
        {"inference_backend": "cpu"},
        {"web_search_enabled": True, "language": "fr", "inference_backend": "cpu"},
    ),
    "reasoning_effort": (
        [{"language": "fr"}],
        {"default_reasoning_effort": "none"},
        {"language": "fr", "default_reasoning_effort": "none"},
    ),
    "system_notifications": (
        [{"language": "fr"}],
        {"system_notifications_enabled": False},
        {"language": "fr", "system_notifications_enabled": False},
    ),
    "catalog_refresh": (
        [{"auto_update_enabled": False}],
        {"catalog_refresh_enabled": False},
        {"auto_update_enabled": False, "catalog_refresh_enabled": False},
    ),
}


class TestUserSettingsEndpoints:
    def test_get_returns_defaults(self, client):
        response = client.get("/erudi/user_settings/")
        assert response.status_code == 200
        assert response.json() == DEFAULTS

    @pytest.mark.parametrize(
        "prior_puts, payload, overrides",
        PARTIAL_UPDATES.values(),
        ids=PARTIAL_UPDATES.keys(),
    )
    def test_put_changes_only_what_it_sends_and_persists(
        self, client, prior_puts, payload, overrides
    ):
        for prior in prior_puts:
            assert client.put("/erudi/user_settings/", json=prior).status_code == 200
        response = client.put("/erudi/user_settings/", json=payload)
        assert response.status_code == 200, response.text
        assert response.json() == {**DEFAULTS, **overrides}
        assert client.get("/erudi/user_settings/").json() == {**DEFAULTS, **overrides}

    def test_put_rejects_missing_field(self, client):
        response = client.put("/erudi/user_settings/", json={})
        assert response.status_code == 422

    def test_put_rejects_unknown_language(self, client):
        response = client.put("/erudi/user_settings/", json={"language": "de"})
        assert response.status_code == 422
        assert client.get("/erudi/user_settings/").json()["language"] == "en"

    @pytest.mark.parametrize("field", ["auto_download_updates", "auto_install_updates"])
    def test_put_an_update_opt_in_and_it_survives(self, client, field):
        response = client.put("/erudi/user_settings/", json={field: True})
        assert response.status_code == 200, response.text
        assert response.json()[field] is True
        assert client.get("/erudi/user_settings/").json()[field] is True
        response = client.put("/erudi/user_settings/", json={field: False})
        assert response.json()[field] is False

    def test_put_rejects_an_unknown_inference_backend(self, client):
        response = client.put("/erudi/user_settings/", json={"inference_backend": "cuda"})
        assert response.status_code == 422
        assert client.get("/erudi/user_settings/").json()["inference_backend"] == "auto"

    @pytest.mark.parametrize("level", ["none", "low", "medium", "high", "xhigh"])
    def test_put_reasoning_effort_persists(self, client, level):
        response = client.put("/erudi/user_settings/", json={"default_reasoning_effort": level})
        assert response.status_code == 200, response.text
        assert response.json()["default_reasoning_effort"] == level
        assert client.get("/erudi/user_settings/").json()["default_reasoning_effort"] == level

    def test_put_rejects_an_unknown_reasoning_effort(self, client):
        response = client.put(
            "/erudi/user_settings/", json={"default_reasoning_effort": "extra-high"}
        )
        assert response.status_code == 422
        assert client.get("/erudi/user_settings/").json()["default_reasoning_effort"] == "medium"

    def test_put_rejects_a_value_that_is_not_a_boolean(self, client):
        # A payload the schema cannot read must leave the preference alone
        # rather than land as a truthy value the user never asked for.
        response = client.put("/erudi/user_settings/", json={"auto_update_enabled": "maybe"})
        assert response.status_code == 422
        assert client.get("/erudi/user_settings/").json()["auto_update_enabled"] is True


# ============ System notifications ============


class TestSystemNotifications:
    def test_a_null_beside_another_setting_leaves_them_alone(self, client):
        # A null is "not sent": the other setting lands and the preference
        # keeps its value instead of being overwritten with NULL.
        response = client.put(
            "/erudi/user_settings/",
            json={"language": "fr", "system_notifications_enabled": None},
        )
        assert response.status_code == 200, response.text
        body = client.get("/erudi/user_settings/").json()
        assert body["language"] == "fr"
        assert body["system_notifications_enabled"] is True


# ============ Idle unload delay (#619) ============


@pytest.fixture
def engine_delay(monkeypatch):
    """The running engine, a class of its own: the PUT must write the delay
    on ``config.LLM_Engine`` (the engine left after the CUDA-to-CPU swap),
    never on whatever ``BaseEngine.get_engine()`` detects, which the
    assertions on this class would miss."""
    from src.core import config
    from src.engines.base_engine import BaseEngine

    class _RunningEngine(BaseEngine):
        pass

    monkeypatch.setattr(config, "LLM_Engine", _RunningEngine)
    detected = BaseEngine.get_engine()
    before = detected._max_idle_time
    monkeypatch.setattr(detected, "_max_idle_time", before)
    yield _RunningEngine
    # The detected engine was never the one to change.
    assert detected._max_idle_time == before


class TestIdleUnloadDelay:
    @pytest.mark.parametrize("minutes", [0, 5, 15, 30, 60])
    def test_put_round_trips_every_choice(self, client, engine_delay, minutes):
        response = client.put("/erudi/user_settings/", json={"idle_unload_minutes": minutes})
        assert response.status_code == 200, response.text
        assert response.json()["idle_unload_minutes"] == minutes
        assert client.get("/erudi/user_settings/").json()["idle_unload_minutes"] == minutes

    # Not offered; then a numeric string, a whole float and a bool that a lax
    # int would coerce to an offered value: the field is strict.
    @pytest.mark.parametrize("minutes", [1, "15", 15.0, False])
    def test_put_rejects_any_other_value(self, client, engine_delay, minutes):
        response = client.put("/erudi/user_settings/", json={"idle_unload_minutes": minutes})
        assert response.status_code == 422
        assert client.get("/erudi/user_settings/").json()["idle_unload_minutes"] == 5
        assert engine_delay._max_idle_time == 300

    def test_put_applies_the_delay_to_the_running_engine_at_once(self, client, engine_delay):
        client.put("/erudi/user_settings/", json={"idle_unload_minutes": 15})
        assert engine_delay._max_idle_time == 900
        client.put("/erudi/user_settings/", json={"idle_unload_minutes": 0})
        assert engine_delay._max_idle_time is None
        client.put("/erudi/user_settings/", json={"idle_unload_minutes": 5})
        assert engine_delay._max_idle_time == 300

    def test_another_setting_leaves_the_delay_and_the_engine_alone(self, client, engine_delay):
        client.put("/erudi/user_settings/", json={"idle_unload_minutes": 30})
        engine_delay._max_idle_time = 1800
        response = client.put("/erudi/user_settings/", json={"language": "fr"})
        assert response.json()["idle_unload_minutes"] == 30
        assert engine_delay._max_idle_time == 1800


class TestReadIdleUnloadMinutes:
    """The lifespan's read, on a session of its own (no request session)."""

    def test_reads_the_stored_delay(self, test_db_session, monkeypatch):
        from src.domains.user_settings import repository

        test_db_session.add(UserSettings(idle_unload_minutes=30))
        test_db_session.flush()
        monkeypatch.setattr("src.database.core.SessionLocal", lambda: _Unclosed(test_db_session))
        assert repository.read_idle_unload_minutes() == 30

    def test_a_missing_row_is_the_default(self, test_db_session, monkeypatch):
        from src.domains.user_settings import repository

        monkeypatch.setattr("src.database.core.SessionLocal", lambda: _Unclosed(test_db_session))
        assert repository.read_idle_unload_minutes() == 5

    def test_an_unreadable_database_is_the_default(self, monkeypatch):
        from src.domains.user_settings import repository

        def _broken():
            raise RuntimeError("database not ready")

        monkeypatch.setattr("src.database.core.SessionLocal", _broken)
        assert repository.read_idle_unload_minutes() == 5


class _Unclosed:
    """The test session behind the lifespan's own-session read: its close()
    must not end the test's outer transaction."""

    def __init__(self, session):
        self._session = session

    def query(self, *args, **kwargs):
        return self._session.query(*args, **kwargs)

    def close(self):
        pass


# ============ Conversation inheritance + PATCH ============


class TestConversationWebSearchField:
    """The web toggle and the reasoning level: copied at creation, owned by
    the conversation afterwards."""

    def _create(self, client, llm_id, **extra):
        payload = {
            "llm_id": llm_id,
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens": 512,
            "custom_prompt": "",
        }
        payload.update(extra)
        response = client.post("/erudi/conversations/", json=payload)
        assert response.status_code == 201, response.text
        return response.json()

    def test_global_change_does_not_retro_affect_existing(self, client, mock_llm):
        conv = self._create(client, mock_llm.id)
        assert (conv["web_search_enabled"], conv["reasoning_effort"]) == (False, "medium")
        client.put(
            "/erudi/user_settings/",
            json={"web_search_enabled": True, "default_reasoning_effort": "none"},
        )
        fetched = client.get(f"/erudi/conversations/{conv['id']}").json()
        assert (fetched["web_search_enabled"], fetched["reasoning_effort"]) == (False, "medium")

    def test_patch_sets_the_conversation_s_own_values(self, client, mock_llm):
        conv = self._create(client, mock_llm.id)
        response = client.patch(
            f"/erudi/conversations/{conv['id']}",
            json={"web_search_enabled": True, "reasoning_effort": "high"},
        )
        assert response.status_code == 200
        assert (response.json()["web_search_enabled"], response.json()["reasoning_effort"]) == (
            True,
            "high",
        )
        fetched = client.get(f"/erudi/conversations/{conv['id']}").json()
        assert (fetched["web_search_enabled"], fetched["reasoning_effort"]) == (True, "high")

    def test_patch_without_the_fields_leaves_them_unchanged(self, client, mock_llm):
        conv = self._create(client, mock_llm.id, web_search_enabled=True, reasoning_effort="low")
        client.patch(f"/erudi/conversations/{conv['id']}", json={"name": "Renamed"})
        fetched = client.get(f"/erudi/conversations/{conv['id']}").json()
        assert fetched["web_search_enabled"] is True
        assert fetched["reasoning_effort"] == "low"
        assert fetched["name"] == "Renamed"


class TestConversationReasoningEffortField:
    def _create(self, client, llm_id, **extra):
        payload = {"llm_id": llm_id, "temperature": 0.7, "top_p": 0.9, "max_tokens": 512}
        payload.update(extra)
        response = client.post("/erudi/conversations/", json=payload)
        assert response.status_code == 201, response.text
        return response.json()

    def test_creation_inherits_the_global_default(self, client, mock_llm):
        assert self._create(client, mock_llm.id)["reasoning_effort"] == "medium"

    def test_patch_rejects_an_unknown_level(self, client, mock_llm):
        conv = self._create(client, mock_llm.id)
        response = client.patch(
            f"/erudi/conversations/{conv['id']}", json={"reasoning_effort": "extra-high"}
        )
        assert response.status_code == 422
        assert (
            client.get(f"/erudi/conversations/{conv['id']}").json()["reasoning_effort"] == "medium"
        )


# ============ Turn wiring: the flag reaches plan_turn ============


def _plan_spy(captured):
    def spy(llm, **kwargs):
        captured.update(kwargs)
        return TurnPlan(
            system_prompt="sys",
            tools=[],
            kb_context_block=None,
            kb_language_line="",
            context=None,
        )

    return spy


async def _stub_stream(**kwargs):
    # Honors the runner contract: event dicts.
    yield {"t": "answer", "text": "ok"}


def _stream_spy(captured):
    """``astream_text`` stand-in that records what the service handed it."""

    async def spy(**kwargs):
        captured.update(kwargs)
        async for chunk in _stub_stream(**kwargs):
            yield chunk

    return spy


def _pin_lever(monkeypatch, lever, is_thinker):
    """Pin the per-artifact lever verdict and record the levels asked for.

    The verdict comes from the artifact on disk, which a wiring test has none
    of: pinning it keeps these tests about the PLUMBING (which level reaches
    which call), with the table itself covered in test_reasoning_effort.
    """
    levels: list = []
    original = reasoning_effort_module.resolve_effort_plan

    def _spy(level, _lever, _is_thinker):
        levels.append(level)
        return original(level, lever, is_thinker)

    monkeypatch.setattr(
        "src.engines.reasoning_lever.model_reasoning_lever",
        lambda local_path, llm_id=None: LeverVerdict(lever=lever, is_thinker=is_thinker),
    )
    monkeypatch.setattr(reasoning_effort_module, "resolve_effort_plan", _spy)
    return levels


class TestConversationTurnThreadsTheFlag:
    async def test_query_stream_passes_the_conversation_flag(
        self, test_db_session, mock_llm, monkeypatch
    ):
        from src.domains.conversations.schemas import ConversationQuery
        from src.domains.conversations.services import ConversationService

        service = ConversationService(test_db_session)
        conversation = service.create_conversation(llm_id=mock_llm.id, web_search_enabled=True)
        test_db_session.commit()

        captured = {}
        monkeypatch.setattr("src.domains.conversations.services.plan_turn", _plan_spy(captured))
        monkeypatch.setattr(
            "src.domains.conversations.services.detect_supports_vision",
            lambda link: False,
        )
        monkeypatch.setattr(service.runner, "astream_text", _stub_stream)

        payload = ConversationQuery(question="latest news?")
        async for _ in service.query_and_respond_stream(conversation.id, payload):
            pass

        assert captured["web_search_enabled"] is True


class TestConversationTurnThreadsTheReasoningEffort:
    async def _run(self, db, mock_llm, monkeypatch, level, lever, is_thinker):
        from src.domains.conversations.schemas import ConversationQuery
        from src.domains.conversations.services import ConversationService

        service = ConversationService(db)
        conversation = service.create_conversation(llm_id=mock_llm.id, reasoning_effort=level)
        db.commit()

        levels = _pin_lever(monkeypatch, lever, is_thinker)
        plan_kwargs: dict = {}
        stream_kwargs: dict = {}
        monkeypatch.setattr("src.domains.conversations.services.plan_turn", _plan_spy(plan_kwargs))
        monkeypatch.setattr(
            "src.domains.conversations.services.detect_supports_vision", lambda link: False
        )
        monkeypatch.setattr(service.runner, "astream_text", _stream_spy(stream_kwargs))

        async for _ in service.query_and_respond_stream(
            conversation.id, ConversationQuery(question="how many primes under 100?")
        ):
            pass
        return levels, plan_kwargs, stream_kwargs

    async def test_the_conversations_level_reaches_the_wire_natively(
        self, test_db_session, mock_llm, monkeypatch
    ):
        levels, plan_kwargs, stream_kwargs = await self._run(
            test_db_session, mock_llm, monkeypatch, "high", ReasoningLever.NATIVE_EFFORT, True
        )
        assert levels == ["high"]
        # A native lever carries it: nothing is added to the prompt.
        assert plan_kwargs["effort_section"] is None
        assert stream_kwargs["effort_plan"].wire_effort == "high"

    async def test_a_level_without_a_lever_reaches_the_prompt_instead(
        self, test_db_session, mock_llm, monkeypatch
    ):
        levels, plan_kwargs, stream_kwargs = await self._run(
            test_db_session, mock_llm, monkeypatch, "xhigh", ReasoningLever.NONE, False
        )
        assert levels == ["xhigh"]
        assert "<think>" in plan_kwargs["effort_section"]
        assert stream_kwargs["effort_plan"].wire_effort is None
        assert stream_kwargs["effort_plan"].degraded_from == "xhigh"


class TestArenaFollowsTheGlobalSetting:
    async def test_arena_passes_the_global_flag(self, test_db_session, mock_llm, monkeypatch):
        from src.domains.arena.schemas import ArenaQueryPayload
        from src.domains.arena.services import ArenaService

        repo = User_Settings_Repository(test_db_session)
        repo.set_web_search_enabled(repo.get_or_create(), True)
        test_db_session.commit()

        captured = {}
        monkeypatch.setattr("src.domains.arena.services.plan_turn", _plan_spy(captured))
        monkeypatch.setattr("src.domains.arena.services.detect_supports_vision", lambda link: False)
        service = ArenaService(test_db_session)
        monkeypatch.setattr(service.runner, "astream_text", _stub_stream)

        payload = ArenaQueryPayload(question="latest news?")
        async for _ in service.query_llm_stream(mock_llm.id, payload):
            pass

        assert captured["web_search_enabled"] is True

    async def test_arena_reads_the_global_reasoning_effort(
        self, test_db_session, mock_llm, monkeypatch
    ):
        # An arena panel has no conversation row, so the level is the GLOBAL
        # setting, read on every turn (the web-search precedent).
        from src.domains.arena.schemas import ArenaQueryPayload
        from src.domains.arena.services import ArenaService

        repo = User_Settings_Repository(test_db_session)
        repo.set_default_reasoning_effort(repo.get_or_create(), "xhigh")
        test_db_session.commit()

        levels = _pin_lever(monkeypatch, ReasoningLever.NATIVE_EFFORT, True)
        captured = {}
        monkeypatch.setattr("src.domains.arena.services.plan_turn", _plan_spy(captured))
        monkeypatch.setattr("src.domains.arena.services.detect_supports_vision", lambda link: False)
        service = ArenaService(test_db_session)
        stream_kwargs = {}
        monkeypatch.setattr(service.runner, "astream_text", _stream_spy(stream_kwargs))

        async for _ in service.query_llm_stream(mock_llm.id, ArenaQueryPayload(question="hi")):
            pass

        assert levels == ["xhigh"]
        assert stream_kwargs["effort_plan"].wire_effort == "xhigh"
