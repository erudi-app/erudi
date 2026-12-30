"""The permission settings as the routes read and write them (#902).

Synchronous, on the request's session (callers run them in the threadpool);
each write commits. A global rule set back to its key's default is stored
as any other: the screens never show where a rule comes from.
"""

from __future__ import annotations

from src.agents.permissions import effective_mode, rules_listing
from src.core.logging import logger
from src.domains.conversations.repository import ConversationRepository
from src.domains.mcp.repository import McpRepository
from src.domains.permissions.repository import PermissionRepository
from src.domains.permissions.schemas import (
    ConversationPermissionsResponse,
    ConversationPermissionsUpdate,
    PermissionsResponse,
    PermissionsUpdate,
)


def global_permissions(db) -> PermissionsResponse:
    repo = PermissionRepository(db)
    stored = repo.global_rules()
    return PermissionsResponse(
        mode=repo.global_mode(),
        rules=rules_listing(
            stored, include_defaults=True, more=McpRepository(db).permission_entries(stored)
        ),
    )


def update_global_permissions(db, payload: PermissionsUpdate) -> PermissionsResponse:
    repo = PermissionRepository(db)
    try:
        if payload.mode is not None:
            repo.set_global_mode(payload.mode)
        for rule in payload.rules or []:
            repo.set_rule(None, rule.tool_key, rule.decision)
        db.commit()
    except Exception:
        db.rollback()
        raise
    response = global_permissions(db)
    logger.info(
        f"Permissions updated: mode={response.mode}, "
        f"rules={ {r.tool_key: r.decision for r in response.rules} }"
    )
    return response


def conversation_permissions(db, conversation_id: int) -> ConversationPermissionsResponse:
    conversation = ConversationRepository(db).get_conversation_by_id(conversation_id)
    repo = PermissionRepository(db)
    pending = repo.pending(conversation_id)
    stored = repo.conversation_rules(conversation_id)
    return ConversationPermissionsResponse(
        mode=conversation.permission_mode,
        effective_mode=effective_mode(conversation.permission_mode, repo.global_mode()),
        rules=rules_listing(
            stored, include_defaults=False, more=McpRepository(db).permission_entries(stored)
        ),
        pending_approval_id=pending[0].approval_id if pending else None,
    )


def update_conversation_permissions(
    db, conversation_id: int, payload: ConversationPermissionsUpdate
) -> ConversationPermissionsResponse:
    conversation = ConversationRepository(db).get_conversation_by_id(conversation_id)
    repo = PermissionRepository(db)
    try:
        if "mode" in payload.model_fields_set:
            repo.set_conversation_mode(conversation, payload.mode)
        for rule in payload.rules or []:
            repo.set_rule(conversation_id, rule.tool_key, rule.decision)
        db.commit()
    except Exception:
        db.rollback()
        raise
    response = conversation_permissions(db, conversation_id)
    logger.info(
        f"Conversation {conversation_id} permissions updated: mode={response.mode}, "
        f"rules={ {r.tool_key: r.decision for r in response.rules} }"
    )
    return response
