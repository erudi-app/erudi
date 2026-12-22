"""Unit and integration tests for startup domain.

Tests cover the complete startup domain following the 3-layer architecture:
1. Repository tests (data access layer)
2. Endpoint tests (API layer with FastAPI TestClient)
3. Entity validation tests (StartupVariables validators)
4. Integration test (the endpoint's rollback on a database error)

Test Strategy:
    - Real PostgreSQL test database, rolled back after each test
    - Mock-free repository tests (real database operations)
    - Integration tests use FastAPI TestClient
    - Test both success cases and error cases

Example:
    pytest tests/test_startup.py -v
    pytest tests/test_startup.py::TestStartup_Repository -v
"""

import pytest
from sqlalchemy.orm import Session
from fastapi.testclient import TestClient

from src.entities.StartupVariables import StartupVariables
from src.domains.startup.repository import Startup_Variables_Repository


# ============ Repository Layer Tests ============


class TestStartup_Repository:
    """Test suite for Startup_Variables_Repository data access layer.

    ``get_or_create`` is read through the endpoint tests below.
    """

    def test_mark_welcome_popup_displayed(self, test_db_session: Session):
        """Test mark_welcome_popup_displayed sets flag to True."""
        repo = Startup_Variables_Repository(test_db_session)
        vars = repo.get_or_create()

        # Initially False
        assert vars.welcome_popup_has_already_displayed is False

        # Mark as displayed
        updated = repo.mark_welcome_popup_displayed(vars)
        test_db_session.commit()

        # Verify updated
        assert updated.welcome_popup_has_already_displayed is True

        # Verify persisted
        test_db_session.refresh(vars)
        assert vars.welcome_popup_has_already_displayed is True


# ============ Endpoint Layer Tests ============


class TestStartup_Endpoints:
    """Test suite for startup domain FastAPI endpoints.

    Tests use FastAPI TestClient to simulate real HTTP requests and validate
    response schemas, status codes, and business logic.
    """

    def test_get_welcome_popup_status_first_time(
        self, client: TestClient, test_db_session: Session
    ):
        """Test GET /startup/welcome-popup returns False on first call."""
        response = client.get("/erudi/startup/welcome-popup")

        assert response.status_code == 200
        data = response.json()
        assert data == {"has_already_displayed": False}

        # Verify flag was set to True in database
        vars = test_db_session.query(StartupVariables).first()
        assert vars is not None
        assert vars.welcome_popup_has_already_displayed is True

    def test_get_welcome_popup_status_subsequent_calls(
        self, client: TestClient, test_db_session: Session
    ):
        """Test GET /startup/welcome-popup returns True on subsequent calls."""
        # First call
        response1 = client.get("/erudi/startup/welcome-popup")
        assert response1.json() == {"has_already_displayed": False}

        # Second call
        response2 = client.get("/erudi/startup/welcome-popup")
        assert response2.status_code == 200
        assert response2.json() == {"has_already_displayed": True}

        # Third call (still True)
        response3 = client.get("/erudi/startup/welcome-popup")
        assert response3.json() == {"has_already_displayed": True}

        # One row for the whole sequence: the flag is a singleton.
        assert test_db_session.query(StartupVariables).count() == 1

    def test_get_welcome_popup_status_existing_record_false(
        self, client: TestClient, test_db_session: Session
    ):
        """The row the seed creates at the first start (flag False): the
        endpoint answers False and sets the flag on that row."""
        # Pre-create record with flag=False
        vars = StartupVariables(welcome_popup_has_already_displayed=False)
        test_db_session.add(vars)
        test_db_session.commit()
        record_id = vars.id

        response = client.get("/erudi/startup/welcome-popup")

        assert response.status_code == 200
        assert response.json() == {"has_already_displayed": False}

        # Verify flag was updated
        test_db_session.refresh(vars)
        assert vars.welcome_popup_has_already_displayed is True
        assert vars.id == record_id  # Same record, not new one


# ============ Entity Validation Tests ============


class TestStartupVariables_Entity:
    """Test suite for StartupVariables entity SQLAlchemy validators.

    Tests validate that entity-level constraints are enforced, including
    Boolean type checking for welcome_popup_has_already_displayed field.
    """

    def test_create_startup_variables_default_values(self, test_db_session: Session):
        """Test creating StartupVariables with default values."""
        vars = StartupVariables()
        test_db_session.add(vars)
        test_db_session.commit()

        assert vars.id is not None
        assert vars.welcome_popup_has_already_displayed is False

    def test_validate_welcome_popup_flag_rejects_non_boolean(self, test_db_session: Session):
        """Test validator rejects non-Boolean values for welcome_popup_has_already_displayed."""
        vars = StartupVariables()

        # Try setting to integer
        with pytest.raises(ValueError, match="must be a Boolean"):
            vars.welcome_popup_has_already_displayed = 1

        # Try setting to string
        with pytest.raises(ValueError, match="must be a Boolean"):
            vars.welcome_popup_has_already_displayed = "true"

        # Try setting to None
        with pytest.raises(ValueError, match="must be a Boolean"):
            vars.welcome_popup_has_already_displayed = None


# ============ Integration Tests ============


class TestStartup_Integration:
    """Integration tests for complete startup domain workflows.

    Tests end-to-end flows involving multiple layers (endpoint → repository → entity).
    """

    def test_database_rollback_on_error(
        self, client: TestClient, test_db_session: Session, monkeypatch
    ):
        """A database error in the check-and-set is a structured 500 and leaves
        the flag unset: the next start shows the popup again."""
        record = StartupVariables(welcome_popup_has_already_displayed=False)
        test_db_session.add(record)
        test_db_session.commit()

        real_mark = Startup_Variables_Repository.mark_welcome_popup_displayed

        def failing_mark(self, vars):
            # The flag is flushed, then the write fails before the commit.
            real_mark(self, vars)
            raise RuntimeError("disk full")

        monkeypatch.setattr(
            Startup_Variables_Repository, "mark_welcome_popup_displayed", failing_mark
        )

        response = client.get("/erudi/startup/welcome-popup")

        assert response.status_code == 500
        assert response.json() == {
            "success": False,
            "error": {"type": "DATABASE_ERROR", "message": "Failed to get welcome popup status"},
        }
        test_db_session.expire_all()
        stored = test_db_session.query(StartupVariables).one()
        assert stored.welcome_popup_has_already_displayed is False
