"""FastAPI endpoints for the user-settings singleton (issue #310).

GET/PUT ``/erudi/user_settings/``: the app-wide settings the frontend's
Settings page binds to: the global web-search default (#310), the
interface language (#385), the three update switches (check, download,
install, #563), the inference backend, the defaults new conversations copy
(reasoning effort, compaction threshold), the idle unload delay (#619), the
system notifications switch, the catalog refresh switch (#403) and the agent
memory's (#578).
Follows the startup domain's layering (endpoints -> repository) — the resource is a
one-row singleton with no business logic beyond get-or-create. The inference
backend rides here too: it is read once per boot by the lifespan, so changing
it needs a backend restart, which the frontend triggers explicitly. The idle
unload delay is read at boot too, and a PUT that carries it also applies it to
the running engine, so it needs no restart.
"""

from fastapi import Depends, APIRouter
from sqlalchemy.orm import Session

from src.core import config
from src.database.core import get_db
from src.domains.user_settings.repository import User_Settings_Repository
from src.domains.user_settings.schemas import UserSettingsResponse, UserSettingsUpdate
from src.core.logging import logger
from src.core.exceptions import DatabaseException

router = APIRouter(prefix="/user_settings", tags=["user_settings"])


def get_user_settings_repository(
    db: Session = Depends(get_db),
) -> User_Settings_Repository:
    """FastAPI dependency injection factory for User_Settings_Repository."""
    return User_Settings_Repository(db)


@router.get("/", response_model=UserSettingsResponse)
async def get_user_settings(
    settings_repo: User_Settings_Repository = Depends(get_user_settings_repository),
    db: Session = Depends(get_db),
):
    """Fetch the user-settings singleton (created with defaults on first read).

    Example:
        GET /erudi/user_settings/
        -> {"web_search_enabled": false, "language": "en", "auto_update_enabled": true,
            "auto_download_updates": false, "auto_install_updates": false,
            "inference_backend": "auto", "default_reasoning_effort": "medium",
            "default_compaction_threshold": 80, "idle_unload_minutes": 5,
            "system_notifications_enabled": true, "catalog_refresh_enabled": true,
            "agent_memory_enabled": true, "cloud_memory_enabled": false}
    """
    try:
        settings = settings_repo.get_or_create()
        db.commit()
        return settings
    except Exception as e:
        db.rollback()
        raise DatabaseException("Failed to get user settings", trace=str(e))


@router.put("/", response_model=UserSettingsResponse)
async def update_user_settings(
    payload: UserSettingsUpdate,
    settings_repo: User_Settings_Repository = Depends(get_user_settings_repository),
    db: Session = Depends(get_db),
):
    """Update the user-settings singleton (partial: omitted fields are kept).

    Example:
        PUT /erudi/user_settings/ {"language": "fr"}
        -> {"web_search_enabled": false, "language": "fr", "auto_update_enabled": true,
            "auto_download_updates": false, "auto_install_updates": false,
            "inference_backend": "auto", "default_reasoning_effort": "medium",
            "default_compaction_threshold": 80, "idle_unload_minutes": 5,
            "system_notifications_enabled": true, "catalog_refresh_enabled": true,
            "agent_memory_enabled": true, "cloud_memory_enabled": false}
    """
    try:
        settings = settings_repo.get_or_create()
        if payload.web_search_enabled is not None:
            settings_repo.set_web_search_enabled(settings, payload.web_search_enabled)
        if payload.language is not None:
            settings_repo.set_language(settings, payload.language)
        if payload.auto_update_enabled is not None:
            settings_repo.set_auto_update_enabled(settings, payload.auto_update_enabled)
        if payload.auto_download_updates is not None:
            settings_repo.set_auto_download_updates(settings, payload.auto_download_updates)
        if payload.auto_install_updates is not None:
            settings_repo.set_auto_install_updates(settings, payload.auto_install_updates)
        if payload.inference_backend is not None:
            settings_repo.set_inference_backend(settings, payload.inference_backend)
        if payload.default_reasoning_effort is not None:
            settings_repo.set_default_reasoning_effort(settings, payload.default_reasoning_effort)
        if payload.default_compaction_threshold is not None:
            settings_repo.set_default_compaction_threshold(
                settings, payload.default_compaction_threshold
            )
        if payload.idle_unload_minutes is not None:
            settings_repo.set_idle_unload_minutes(settings, payload.idle_unload_minutes)
        if payload.system_notifications_enabled is not None:
            settings_repo.set_system_notifications_enabled(
                settings, payload.system_notifications_enabled
            )
        if payload.catalog_refresh_enabled is not None:
            settings_repo.set_catalog_refresh_enabled(settings, payload.catalog_refresh_enabled)
        if payload.agent_memory_enabled is not None:
            settings_repo.set_agent_memory_enabled(settings, payload.agent_memory_enabled)
        if payload.cloud_memory_enabled is not None:
            settings_repo.set_cloud_memory_enabled(settings, payload.cloud_memory_enabled)
        db.commit()
        logger.info(
            "User settings updated: "
            f"web_search_enabled={settings.web_search_enabled} language={settings.language} "
            f"auto_update_enabled={settings.auto_update_enabled} "
            f"auto_download_updates={settings.auto_download_updates} "
            f"auto_install_updates={settings.auto_install_updates} "
            f"inference_backend={settings.inference_backend} "
            f"default_reasoning_effort={settings.default_reasoning_effort} "
            f"default_compaction_threshold={settings.default_compaction_threshold} "
            f"idle_unload_minutes={settings.idle_unload_minutes} "
            f"system_notifications_enabled={settings.system_notifications_enabled} "
            f"catalog_refresh_enabled={settings.catalog_refresh_enabled} "
            f"agent_memory_enabled={settings.agent_memory_enabled} "
            f"cloud_memory_enabled={settings.cloud_memory_enabled}"
        )
        if payload.idle_unload_minutes is not None:
            # The running engine takes the delay at once (its next idle tick
            # reads it): no relaunch, whichever engine won at boot.
            config.LLM_Engine.set_idle_unload_minutes(settings.idle_unload_minutes)
        return settings
    except Exception as e:
        db.rollback()
        raise DatabaseException("Failed to update user settings", trace=str(e))
