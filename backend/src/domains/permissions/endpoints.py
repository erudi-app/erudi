"""Routes of the global permissions of the agent's tools (#902), mounted
under ``/erudi/permissions``. A conversation's own mode and rules, and the
approval cards, are routes of ``/erudi/conversations``."""

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from src.agents.checkpoint import get_checkpointer
from src.core.logging import logger
from src.database.core import get_db
from src.domains.permissions.repository import PermissionRepository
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
async def put_permissions(
    payload: PermissionsUpdate,
    db: Session = Depends(get_db),
    checkpointer=Depends(get_checkpointer),
):
    """Set the global mode and rules (partial: omitted fields are kept; a
    rule with a null decision puts the key back on its default). 400 for an
    invalid tool key. A change of the global mode refuses, once committed,
    the approval card waiting in every conversation that follows the global
    mode: it was asked under the old one (a conversation with a mode of its
    own keeps its card)."""
    from src.domains.conversations import approvals
    from src.domains.conversations.services import ConversationService

    before = await run_in_threadpool(PermissionRepository(db).global_mode)
    response = await run_in_threadpool(update_global_permissions, db, payload)
    if response.mode != before:
        inheriting = await run_in_threadpool(PermissionRepository(db).pending_following_global_mode)
        service = ConversationService(db, checkpointer)
        for conversation_id in sorted(inheriting):
            try:
                await service.settle_approval_for(conversation_id, approvals.CAUSE_MODE_CHANGE)
            except Exception:
                # The mode is saved; this card still waits, and its next
                # gesture (Stop, an answer, a new message) settles it.
                logger.exception(
                    f"Could not refuse the approval card of conversation {conversation_id} "
                    f"after the global mode changed"
                )
    return response
