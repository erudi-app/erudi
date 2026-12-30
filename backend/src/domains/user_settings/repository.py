"""Data access layer for the UserSettings singleton (issue #310).

Mirrors ``Startup_Variables_Repository``: get-or-create on a one-row table,
mutations flushed (not committed) so the caller controls the transaction.
"""

from typing import Optional

from sqlalchemy.orm import Session

from src.entities.UserSettings import (
    DEFAULT_IDLE_UNLOAD_MINUTES,
    DEFAULT_INFERENCE_BACKEND,
    DEFAULT_LANGUAGE,
    UserSettings,
)
from src.core.logging import logger


class User_Settings_Repository:
    """Repository for the UserSettings singleton entity.

    Attributes:
        db: SQLAlchemy database session (injected by FastAPI).
    """

    def __init__(self, db: Session):
        """Initialize repository with database session."""
        self.db = db
        logger.debug("Initializing User_Settings_Repository")

    def get_or_create(self) -> UserSettings:
        """Retrieve the singleton UserSettings record, creating if absent.

        Returns:
            UserSettings: The singleton settings entity (defaults applied on
            first creation: web_search_enabled=False, language="en",
            auto_update_enabled=True, auto_download_updates=False,
            auto_install_updates=False, inference_backend="auto",
            idle_unload_minutes=5, system_notifications_enabled=True,
            catalog_refresh_enabled=True, agent_memory_enabled=True,
            cloud_memory_enabled=False).
        """
        settings = self.db.query(UserSettings).first()
        if not settings:
            logger.info("UserSettings not found, creating singleton with defaults")
            settings = UserSettings(web_search_enabled=False, language=DEFAULT_LANGUAGE)
            self.db.add(settings)
            self.db.flush()
            self.db.refresh(settings)
        return settings

    def get(self) -> Optional[UserSettings]:
        """The singleton row, or None when it does not exist yet.

        Read-only: conversation creation resolves its
        defaults from it (``src.domains.llms.conversation_defaults``) and must
        not write; a missing row means every setting is at its default.
        """
        return self.db.query(UserSettings).first()

    def set_web_search_enabled(self, settings: UserSettings, value: bool) -> UserSettings:
        """Update the global web-search default (flushed, not committed).

        Args:
            settings: The singleton entity to update.
            value: New Boolean value.

        Returns:
            UserSettings: Updated entity.
        """
        logger.info(f"Updating UserSettings.web_search_enabled = {value}")
        settings.web_search_enabled = value
        self.db.flush()
        self.db.refresh(settings)
        return settings

    def set_default_reasoning_effort(self, settings: UserSettings, value: str) -> UserSettings:
        """Update the global default reasoning effort (flushed, not committed).

        Args:
            settings: The singleton entity to update.
            value: One of REASONING_EFFORT_LEVELS (validated by the entity).

        Returns:
            UserSettings: Updated entity.

        Note:
            Existing conversations keep the level they started at -- this
            only changes what the NEXT conversation starts at on a model without a saved level.
        """
        logger.info(f"Updating UserSettings.default_reasoning_effort = {value}")
        settings.default_reasoning_effort = value
        self.db.flush()
        self.db.refresh(settings)
        return settings

    def set_default_compaction_threshold(self, settings: UserSettings, value: int) -> UserSettings:
        """Update the global default compaction threshold (flushed, not committed).

        Args:
            settings: The singleton entity to update.
            value: One of COMPACTION_THRESHOLDS (validated by the entity).

        Returns:
            UserSettings: Updated entity.

        Note:
            Existing conversations keep the threshold they copied at
            creation -- this only changes what the NEXT conversation inherits.
        """
        logger.info(f"Updating UserSettings.default_compaction_threshold = {value}")
        settings.default_compaction_threshold = value
        self.db.flush()
        self.db.refresh(settings)
        return settings

    def set_auto_update_enabled(self, settings: UserSettings, value: bool) -> UserSettings:
        """Update the automatic-update preference (flushed, not committed).

        Args:
            settings: The singleton entity to update.
            value: New Boolean value (False refuses the automatic check entirely).

        Returns:
            UserSettings: Updated entity.
        """
        logger.info(f"Updating UserSettings.auto_update_enabled = {value}")
        settings.auto_update_enabled = value
        self.db.flush()
        self.db.refresh(settings)
        return settings

    def set_auto_download_updates(self, settings: UserSettings, value: bool) -> UserSettings:
        """Update the "Download updates automatically" opt-in (flushed, not committed).

        Args:
            settings: The singleton entity to update.
            value: New Boolean value (True lets a found version download on its own).

        Returns:
            UserSettings: Updated entity.
        """
        logger.info(f"Updating UserSettings.auto_download_updates = {value}")
        settings.auto_download_updates = value
        self.db.flush()
        self.db.refresh(settings)
        return settings

    def set_auto_install_updates(self, settings: UserSettings, value: bool) -> UserSettings:
        """Update the "Install downloaded updates when I quit" opt-in (flushed, not committed).

        Args:
            settings: The singleton entity to update.
            value: New Boolean value (True installs a downloaded version at quit).

        Returns:
            UserSettings: Updated entity.
        """
        logger.info(f"Updating UserSettings.auto_install_updates = {value}")
        settings.auto_install_updates = value
        self.db.flush()
        self.db.refresh(settings)
        return settings

    def set_inference_backend(self, settings: UserSettings, value: str) -> UserSettings:
        """Update the inference-backend preference (flushed, not committed).

        Args:
            settings: The singleton entity to update.
            value: One of INFERENCE_BACKENDS (validated by the entity).

        Returns:
            UserSettings: Updated entity.

        Note:
            The engine is a process-level singleton read once per boot, so a
            change here only takes effect on the next backend start.
        """
        logger.info(f"Updating UserSettings.inference_backend = {value}")
        settings.inference_backend = value
        self.db.flush()
        self.db.refresh(settings)
        return settings

    def set_idle_unload_minutes(self, settings: UserSettings, value: int) -> UserSettings:
        """Update the idle unload delay (flushed, not committed).

        Args:
            settings: The singleton entity to update.
            value: One of IDLE_UNLOAD_MINUTES, 0 for never (validated by the
                entity).

        Returns:
            UserSettings: Updated entity.

        Note:
            Only the stored value: the endpoint applies it to the running
            engine once the transaction is committed.
        """
        logger.info(f"Updating UserSettings.idle_unload_minutes = {value}")
        settings.idle_unload_minutes = value
        self.db.flush()
        self.db.refresh(settings)
        return settings

    def set_system_notifications_enabled(self, settings: UserSettings, value: bool) -> UserSettings:
        """Update the system notifications switch (flushed, not committed).

        Args:
            settings: The singleton entity to update.
            value: New Boolean value (False stops the system notifications;
                the badges are not affected).

        Returns:
            UserSettings: Updated entity.
        """
        logger.info(f"Updating UserSettings.system_notifications_enabled = {value}")
        settings.system_notifications_enabled = value
        self.db.flush()
        self.db.refresh(settings)
        return settings

    def set_catalog_refresh_enabled(self, settings: UserSettings, value: bool) -> UserSettings:
        """Update the catalog refresh switch (flushed, not committed).

        Args:
            settings: The singleton entity to update.
            value: New Boolean value (False: the backend asks for no catalog).

        Returns:
            UserSettings: Updated entity.

        Note:
            The refresh reads it before each check (``catalog_refresh._run``),
            so it applies without a relaunch.
        """
        logger.info(f"Updating UserSettings.catalog_refresh_enabled = {value}")
        settings.catalog_refresh_enabled = value
        self.db.flush()
        self.db.refresh(settings)
        return settings

    def set_agent_memory_enabled(self, settings: UserSettings, value: bool) -> UserSettings:
        """Update the agent memory's general switch (flushed, not committed).

        Args:
            settings: The singleton entity to update.
            value: New Boolean value (False: no memory read nor written; the
                files stay).

        Returns:
            UserSettings: Updated entity.
        """
        logger.info(f"Updating UserSettings.agent_memory_enabled = {value}")
        settings.agent_memory_enabled = value
        self.db.flush()
        self.db.refresh(settings)
        return settings

    def set_cloud_memory_enabled(self, settings: UserSettings, value: bool) -> UserSettings:
        """Update the global memory's switch for cloud models (flushed, not committed).

        Args:
            settings: The singleton entity to update.
            value: New Boolean value (False: a cloud model neither reads nor
                writes the global memory).

        Returns:
            UserSettings: Updated entity.
        """
        logger.info(f"Updating UserSettings.cloud_memory_enabled = {value}")
        settings.cloud_memory_enabled = value
        self.db.flush()
        self.db.refresh(settings)
        return settings

    def set_language(self, settings: UserSettings, value: str) -> UserSettings:
        """Update the interface language (flushed, not committed).

        Args:
            settings: The singleton entity to update.
            value: One of the supported language codes (validated by the entity).

        Returns:
            UserSettings: Updated entity.
        """
        logger.info(f"Updating UserSettings.language = {value}")
        settings.language = value
        self.db.flush()
        self.db.refresh(settings)
        return settings


def read_inference_backend() -> str:
    """The persisted inference-backend preference, on a session of its own.

    Used by the FastAPI lifespan, which has no request-scoped session and runs
    BEFORE the app serves anything. A missing row or an empty value means
    "auto"; a failed read raises, and the lifespan step
    (``apply_inference_backend_preference``) keeps the detected engine.
    """
    from src.database.core import SessionLocal

    db = SessionLocal()
    try:
        settings = db.query(UserSettings).first()
        value = settings.inference_backend if settings else None
        return value or DEFAULT_INFERENCE_BACKEND
    finally:
        db.close()


def read_idle_unload_minutes() -> int:
    """The persisted idle unload delay in minutes (0: never), on a session of
    its own.

    Used by the FastAPI lifespan, which has no request-scoped session. A
    missing row or a database that cannot be read means the default (five
    minutes), the delay the app had before the setting existed.
    """
    from src.database.core import SessionLocal

    try:
        db = SessionLocal()
        try:
            settings = db.query(UserSettings).first()
        finally:
            db.close()
    except Exception as e:
        logger.warning(f"Could not read the idle unload delay, using the default: {e}")
        return DEFAULT_IDLE_UNLOAD_MINUTES
    return settings.idle_unload_minutes if settings else DEFAULT_IDLE_UNLOAD_MINUTES
