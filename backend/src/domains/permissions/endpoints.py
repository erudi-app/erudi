"""Routes of the global permissions of the agent's tools (#902), mounted
under ``/erudi/permissions``. A conversation's own mode and rules, and the
approval cards, are routes of ``/erudi/conversations``."""

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from src.database.core import get_db
from src.domains.permissions.schemas import PermissionsResponse, PermissionsUpdate
from src.domains.permissions.services import global_permissions, update_global_permissions

router = APIRouter(prefix="/permissions", tags=["permissions"])


@router.get("/", response_model=PermissionsResponse)
async def get_permissions(db: Session = Depends(get_db)):
    """The global permission mode and every rule in effect, one per
    registered tool key in the registry's order (a key with no stored rule
    shows its default), then the stored keys of tools the registry does not
    know.

    Example:
        GET /erudi/permissions/
        -> {"mode": "ask", "rules": [{"tool_key": "web_search", "group": "search",
            "decision": "allow"}, ...]}
    """
    return await run_in_threadpool(global_permissions, db)


@router.put("/", response_model=PermissionsResponse)
async def put_permissions(payload: PermissionsUpdate, db: Session = Depends(get_db)):
    """Set the global mode and rules (partial: omitted fields are kept; a
    rule with a null decision puts the key back on its default). 400 for an
    invalid tool key."""
    return await run_in_threadpool(update_global_permissions, db, payload)
