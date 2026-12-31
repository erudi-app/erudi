"""SQLAlchemy entity for global user settings.

Singleton table (one row) holding app-wide user preferences, mirroring the
``StartupVariables`` singleton pattern. First occupant: the global web-search
toggle (issue #310) — the DEFAULT for new conversations on a model without a
saved value (#609). Each conversation takes its value at creation and owns its
flag afterwards; changing the global setting never retro-affects existing
conversations. It also carries the interface language, the three update
switches (check, download, install), the inference backend the app runs models
on, the other defaults new conversations start from (reasoning effort,
compaction threshold), how long an unused model stays loaded, and whether an
answer that ends out of sight is announced by a system notification, whether
the model catalog is refreshed, whether the agent has a memory, and the permission mode of the agent's tools.

Example:
    from src.entities.UserSettings import UserSettings

    settings = UserSettings(web_search_enabled=False)
"""

from sqlalchemy import Column, Integer, Boolean, SmallInteger, String
from sqlalchemy.orm import validates
from src.agents.reasoning_effort import (
    DEFAULT_REASONING_EFFORT,
    REASONING_EFFORT_LEVELS,
)
from src.engines.working_window import (
    COMPACTION_THRESHOLDS,
    DEFAULT_COMPACTION_THRESHOLD,
    is_compaction_threshold,
)
from src.agents.permissions import DEFAULT_PERMISSION_MODE, PERMISSION_MODES
from src.database.core import Base

# The four interface languages the frontend ships translations for (#385).
# The list is the single source of truth for the schema Literal and the
# entity validator; the frontend mirrors it in src/i18n/languages.js.
SUPPORTED_LANGUAGES = ("en", "fr", "es", "zh")
DEFAULT_LANGUAGE = "en"

# Which backend inference runs on. "auto" keeps the hardware detection of
# ``BaseEngine.get_engine()``; "cpu" pins the CPU build on a machine whose GPU
# the bundled CUDA binary cannot drive. The fallback is never applied on the
# app's own initiative -- the user opts in here, or reinstalls the CPU build.
INFERENCE_BACKENDS = ("auto", "cpu")
DEFAULT_INFERENCE_BACKEND = "auto"

# How long an unused chat model stays loaded, in minutes (#619); 0 is "Never".
# Nothing below five minutes: the memory brake's timings (the MLX release at
# 3 minutes, the llama.cpp unload after the brake's own idle samples) are
# calibrated against a reap at five minutes or later.
IDLE_UNLOAD_MINUTES = (0, 5, 15, 30, 60)
DEFAULT_IDLE_UNLOAD_MINUTES = 5


class UserSettings(Base):
    """SQLAlchemy model for the user-settings singleton.

    Attributes:
        id: Primary key (singleton - only one row).
        web_search_enabled: Boolean - global default for the web_search agent
            tool (#310). False by default: a web search egresses the user's
            query, so the local-first product keeps it strictly opt-in.
        language: Interface language code (#385), one of SUPPORTED_LANGUAGES.
            "en" by default; the frontend derives the first value from the OS
            locale and persists it here so it survives restarts.
        auto_update_enabled: Boolean - "Check for updates": whether the
            Electron main process asks the update feed for a new version on its
            own (at launch, then every 4 hours) and shows a banner when there is
            one. True by default; off stops the update traffic entirely, and
            makes the two opt-ins below inert.
        auto_download_updates: Boolean - "Download updates automatically":
            whether a version the check finds is downloaded without asking
            (#563). False by default, and false for an install updated from a
            version that downloaded on its own.
        auto_install_updates: Boolean - "Install downloaded updates when I
            quit": whether a downloaded version is installed when the app
            quits (#563). False by default, like the download opt-in.
        inference_backend: One of INFERENCE_BACKENDS. "auto" by default, so
            hardware detection decides; "cpu" makes the app run models on the
            CPU build even when an NVIDIA GPU is present. Read once per boot,
            after the migrations, so the choice needs an app restart to apply.
        default_reasoning_effort: One of REASONING_EFFORT_LEVELS, the GLOBAL
            default new conversations start at on a model without a saved
            level (#609). "medium" by default: the level at which a model that
            reasons naturally behaves exactly as it did before the setting
            existed.
        default_compaction_threshold: One of COMPACTION_THRESHOLDS (50-90,
            step 5), the GLOBAL share of the working window, in percent, at
            which new conversations on a model without a saved threshold
            compact; each copies it at creation. 80
            by default, the value every row that predates the column holds.
        idle_unload_minutes: One of IDLE_UNLOAD_MINUTES: how long the chat
            model stays loaded once unused before it is unloaded, 0 for never
            (#619). 5 by default, the delay every row that predates the column
            holds. Applied to the running engine at boot and on every change,
            without a relaunch. The knowledge-base embedder ignores it: its
            dedicated child is released after a fixed 5 minutes unused (#594).
        system_notifications_enabled: Boolean - "System notifications":
            whether the app shows a system notification when an answer ends
            in a conversation the user is not looking at. True by default,
            the value every row that predates the column holds. The renderer
            hands it to the Electron main process, which shows them; the
            badges (sidebar, Dock, taskbar) ignore it.
        catalog_refresh_enabled: Boolean - "Refresh the model catalog":
            whether the backend looks for a newer catalog on its own (after
            the start, then once a day, ``src.database.catalog_refresh``).
            True by default, the value every row that predates the column
            holds; off, the app keeps the catalog it has and asks nothing.
        agent_memory_enabled: Boolean - the agent's memory (#578,
            ``src.memory``): off, no conversation reads or writes a memory,
            its own notes included. True by default, the value every row that
            predates the column holds.
        cloud_memory_enabled: Boolean - whether a conversation on a cloud
            model may use the global memory (#901). False by default: what
            the agent remembers leaves the computer only if the user says so.
        permission_mode: One of PERMISSION_MODES (``src.agents.permissions``):
            the GLOBAL permission mode of the agent's tools (#902), which a
            conversation follows unless it set its own. "ask" by default, the
            value every row that predates the column holds.

    Constraints:
        - web_search_enabled must be a Boolean (enforced by validator).
        - auto_update_enabled, auto_download_updates, auto_install_updates,
          system_notifications_enabled, catalog_refresh_enabled, agent_memory_enabled and
          cloud_memory_enabled must be Booleans (enforced by validator).
        - language must be one of SUPPORTED_LANGUAGES (enforced by validator).
        - inference_backend must be one of INFERENCE_BACKENDS (validator).
        - default_reasoning_effort must be one of REASONING_EFFORT_LEVELS.
        - default_compaction_threshold must be one of COMPACTION_THRESHOLDS.
        - idle_unload_minutes must be one of IDLE_UNLOAD_MINUTES.
        - permission_mode must be one of PERMISSION_MODES.
    """

    __tablename__ = "user_settings"

    id = Column(Integer, primary_key=True, index=True)
    web_search_enabled = Column(Boolean, default=False, nullable=False)
    language = Column(String(8), default=DEFAULT_LANGUAGE, nullable=False)
    auto_update_enabled = Column(Boolean, default=True, nullable=False)
    auto_download_updates = Column(Boolean, default=False, nullable=False)
    auto_install_updates = Column(Boolean, default=False, nullable=False)
    inference_backend = Column(String(8), default=DEFAULT_INFERENCE_BACKEND, nullable=False)
    default_reasoning_effort = Column(String(8), default=DEFAULT_REASONING_EFFORT, nullable=False)
    default_compaction_threshold = Column(
        SmallInteger, default=DEFAULT_COMPACTION_THRESHOLD, nullable=False
    )
    idle_unload_minutes = Column(SmallInteger, default=DEFAULT_IDLE_UNLOAD_MINUTES, nullable=False)
    system_notifications_enabled = Column(Boolean, default=True, nullable=False)
    catalog_refresh_enabled = Column(Boolean, default=True, nullable=False)
    agent_memory_enabled = Column(Boolean, default=True, nullable=False)
    cloud_memory_enabled = Column(Boolean, default=False, nullable=False)
    permission_mode = Column(String(12), default=DEFAULT_PERMISSION_MODE, nullable=False)

    @validates("permission_mode")
    def validate_permission_mode(self, key, value):
        """Ensure the permission mode is one of the three modes.

        Raises:
            ValueError: If value is not in PERMISSION_MODES.
        """
        if value not in PERMISSION_MODES:
            raise ValueError(f"{key} must be one of {PERMISSION_MODES}, got {value!r}")
        return value

    @validates("language")
    def validate_language(self, key, value):
        """Ensure the language is one of the supported interface languages.

        Raises:
            ValueError: If value is not in SUPPORTED_LANGUAGES.
        """
        if value not in SUPPORTED_LANGUAGES:
            raise ValueError(f"{key} must be one of {SUPPORTED_LANGUAGES}, got {value!r}")
        return value

    @validates("inference_backend")
    def validate_inference_backend(self, key, value):
        """Ensure the inference backend is one of the supported values.

        Raises:
            ValueError: If value is not in INFERENCE_BACKENDS.
        """
        if value not in INFERENCE_BACKENDS:
            raise ValueError(f"{key} must be one of {INFERENCE_BACKENDS}, got {value!r}")
        return value

    @validates("default_reasoning_effort")
    def validate_default_reasoning_effort(self, key, value):
        """Ensure the global reasoning effort is one of the five levels.

        Raises:
            ValueError: If value is not in REASONING_EFFORT_LEVELS.
        """
        if value not in REASONING_EFFORT_LEVELS:
            raise ValueError(f"{key} must be one of {REASONING_EFFORT_LEVELS}, got {value!r}")
        return value

    @validates("default_compaction_threshold")
    def validate_default_compaction_threshold(self, key, value):
        """Ensure the global compaction threshold is a whole percent on the scale.

        Raises:
            ValueError: If value is not an int in COMPACTION_THRESHOLDS (a
                bool, a float or a string is rejected).
        """
        if not is_compaction_threshold(value):
            raise ValueError(f"{key} must be one of {COMPACTION_THRESHOLDS}, got {value!r}")
        return value

    @validates("idle_unload_minutes")
    def validate_idle_unload_minutes(self, key, value):
        """Ensure the idle delay is one of the offered choices.

        Raises:
            ValueError: If value is not an int in IDLE_UNLOAD_MINUTES (a
                bool, a float, a string or None is rejected).
        """
        if type(value) is not int or value not in IDLE_UNLOAD_MINUTES:
            raise ValueError(f"{key} must be one of {IDLE_UNLOAD_MINUTES}, got {value!r}")
        return value

    @validates(
        "web_search_enabled",
        "auto_update_enabled",
        "auto_download_updates",
        "auto_install_updates",
        "system_notifications_enabled",
        "catalog_refresh_enabled",
        "agent_memory_enabled",
        "cloud_memory_enabled",
    )
    def validate_boolean_flags(self, key, value):
        """Ensure boolean flags are actually Boolean type.

        Args:
            key: Column name being validated.
            value: Proposed Boolean value.

        Returns:
            bool: The validated Boolean value.

        Raises:
            ValueError: If value is not a Boolean.
        """
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be a Boolean, got {type(value)}")
        return value
