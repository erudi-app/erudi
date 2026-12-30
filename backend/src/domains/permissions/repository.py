"""Data access for the permissions of the agent's tools (#902).

Modes (``user_settings.permission_mode``, ``conversations.permission_mode``),
rules (``permission_rules``) and the calls a paused turn holds
(``tool_approvals``). Synchronous, on the caller's session; the caller
commits. The rules a row stores are only what the user changed
(``src.entities.PermissionRule``).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Iterable, Optional

from sqlalchemy import update
from sqlalchemy.orm import Session
from sqlalchemy.sql import func

from src.shell.effects import apply_created_changes
from src.agents.permissions import (
    DEFAULT_PERMISSION_MODE,
    PERMISSION_MODES,
    RULE_ALLOW,
    RULE_DECISIONS,
    RecordedCall,
    always_asks,
    is_tool_key,
    recorded_id,
)
from src.core.exceptions import InvalidInputException
from src.entities.AgentCreatedPath import AgentCreatedPath
from src.entities.Conversation import Conversation
from src.entities.Message import Message
from src.entities.PermissionRule import PermissionRule
from src.entities.ToolApproval import APPROVAL_PENDING, ToolApproval
from src.entities.UserSettings import UserSettings


@dataclass(frozen=True)
class FlippedApproval:
    """A row a decision or a settle took out of ``pending``."""

    approval_id: str
    tool_call_id: str
    tool_key: str
    assistant_message_id: Optional[int]
    user_message_id: Optional[int] = None
    # The keys an "allow" answer writes a rule for: the row's key, or every
    # key a shell command's effects asked under.
    rule_keys: tuple = ()


class PermissionRepository:
    def __init__(self, db: Session):
        self.db = db

    # ------------------------------------------------------------------ modes

    def _settings(self) -> UserSettings:
        settings = self.db.query(UserSettings).first()
        if settings is None:
            settings = UserSettings()
            self.db.add(settings)
            self.db.flush()
        return settings

    def global_mode(self) -> str:
        settings = self.db.query(UserSettings).first()
        mode = getattr(settings, "permission_mode", None)
        return mode if mode in PERMISSION_MODES else DEFAULT_PERMISSION_MODE

    def set_global_mode(self, mode: str) -> None:
        if mode not in PERMISSION_MODES:
            raise InvalidInputException(f"Unknown permission mode: {mode!r}")
        self._settings().permission_mode = mode

    def conversation_mode(self, conversation_id: int) -> Optional[str]:
        return (
            self.db.query(Conversation.permission_mode)
            .filter(Conversation.id == conversation_id)
            .scalar()
        )

    def set_conversation_mode(self, conversation: Conversation, mode: Optional[str]) -> None:
        if mode is not None and mode not in PERMISSION_MODES:
            raise InvalidInputException(f"Unknown permission mode: {mode!r}")
        conversation.permission_mode = mode

    # ------------------------------------------------------------------ rules

    def _rules(self, conversation_id: Optional[int]) -> dict:
        query = self.db.query(PermissionRule.tool_key, PermissionRule.decision)
        if conversation_id is None:
            query = query.filter(PermissionRule.conversation_id.is_(None))
        else:
            query = query.filter(PermissionRule.conversation_id == conversation_id)
        return {key: decision for key, decision in query.all()}

    def global_rules(self) -> dict:
        return self._rules(None)

    def conversation_rules(self, conversation_id: int) -> dict:
        return self._rules(conversation_id)

    def set_rule(
        self, conversation_id: Optional[int], tool_key: str, decision: Optional[str]
    ) -> None:
        """Store ``decision`` for ``tool_key`` at the level (a conversation,
        or the global one for None); ``None`` removes the rule."""
        if not is_tool_key(tool_key):
            raise InvalidInputException(f"Invalid tool key: {tool_key!r}")
        if decision is not None and decision not in RULE_DECISIONS:
            raise InvalidInputException(f"Unknown rule decision: {decision!r}")
        if decision == RULE_ALLOW and always_asks(tool_key):
            raise InvalidInputException(f"{tool_key} cannot be allowed by a rule")
        query = self.db.query(PermissionRule).filter(PermissionRule.tool_key == tool_key)
        if conversation_id is None:
            query = query.filter(PermissionRule.conversation_id.is_(None))
        else:
            query = query.filter(PermissionRule.conversation_id == conversation_id)
        row = query.with_for_update().first()
        if decision is None:
            if row is not None:
                self.db.delete(row)
            return
        if row is None:
            self.db.add(
                PermissionRule(
                    conversation_id=conversation_id, tool_key=tool_key, decision=decision
                )
            )
        else:
            row.decision = decision
            row.updated_at = func.now()
        self.db.flush()

    # -------------------------------------------------------------- approvals

    def approvals_of_message(self, conversation_id: int, message_id: str) -> list:
        """The rows recorded for the step of the thread's AI message
        ``message_id``, in call order of their recording."""
        return (
            self.db.query(ToolApproval)
            .filter(
                ToolApproval.conversation_id == conversation_id,
                ToolApproval.message_id == recorded_id(message_id),
            )
            .order_by(ToolApproval.created_at, ToolApproval.approval_id, ToolApproval.position)
            .all()
        )

    def record_step(
        self, conversation_id: int, message_id: str, calls: Iterable[RecordedCall]
    ) -> str:
        """Record every call of the step of the thread's AI message
        ``message_id`` under one new approval id, returned. The strings a
        model wrote are bounded (``recorded_id``) and a call id is recorded
        once (the step's unique key), so a step never fails to record."""
        approval_id = str(uuid.uuid4())
        seen: set = set()
        for call in calls:
            call_id = recorded_id(call.tool_call_id)
            if call_id in seen:
                continue
            seen.add(call_id)
            self.db.add(
                ToolApproval(
                    id=str(uuid.uuid4()),
                    approval_id=approval_id,
                    conversation_id=conversation_id,
                    message_id=recorded_id(message_id),
                    tool_call_id=call_id,
                    tool_name=recorded_id(call.tool_name),
                    tool_key=call.tool_key[:64],
                    position=call.position,
                    args=call.args,
                    status=call.status,
                    decided_by=call.decided_by,
                    effects=call.effects,
                    decided_at=None if call.status == APPROVAL_PENDING else func.now(),
                )
            )
        self.db.flush()
        return approval_id

    def pending(self, conversation_id: int) -> list:
        """The pending rows of the conversation (one card at most)."""
        return (
            self.db.query(ToolApproval)
            .filter(
                ToolApproval.conversation_id == conversation_id,
                ToolApproval.status == APPROVAL_PENDING,
            )
            .order_by(ToolApproval.created_at, ToolApproval.approval_id, ToolApproval.position)
            .all()
        )

    def approval_rows(self, conversation_id: int, approval_id: str) -> list:
        return (
            self.db.query(ToolApproval)
            .filter(
                ToolApproval.conversation_id == conversation_id,
                ToolApproval.approval_id == approval_id,
            )
            .order_by(ToolApproval.created_at, ToolApproval.approval_id, ToolApproval.position)
            .all()
        )

    def conversations_pending(self, conversation_ids: Optional[Iterable[int]] = None) -> set:
        """The conversations (among ``conversation_ids``, all when None) with
        a pending card."""
        query = self.db.query(ToolApproval.conversation_id).filter(
            ToolApproval.status == APPROVAL_PENDING
        )
        if conversation_ids is not None:
            ids = list(conversation_ids)
            if not ids:
                return set()
            query = query.filter(ToolApproval.conversation_id.in_(ids))
        return {row[0] for row in query.distinct().all()}

    def pending_following_global_mode(self) -> set:
        """The conversations whose card waits and that follow the global
        mode (no mode of their own)."""
        rows = (
            self.db.query(ToolApproval.conversation_id)
            .join(Conversation, Conversation.id == ToolApproval.conversation_id)
            .filter(
                ToolApproval.status == APPROVAL_PENDING,
                Conversation.permission_mode.is_(None),
            )
            .distinct()
            .all()
        )
        return {row[0] for row in rows}

    def may_hold_open_step(self, conversation_id: int) -> bool:
        """A card waits in the conversation, or its last message row is the
        answer row of a card: one query, what a send reads before it pays a
        thread read (``approvals.needs_settle``)."""
        from src.entities.Message import Message

        last = (
            self.db.query(func.max(Message.id))
            .filter(Message.conversation_id == conversation_id)
            .scalar_subquery()
        )
        hit = (
            self.db.query(ToolApproval.id)
            .filter(
                ToolApproval.conversation_id == conversation_id,
                (ToolApproval.status == APPROVAL_PENDING)
                | (ToolApproval.assistant_message_id == last),
            )
            .first()
        )
        return hit is not None

    def flip_pending(
        self,
        conversation_id: int,
        status: str,
        decided_by: str,
        *,
        approval_id: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> list:
        """Take the pending rows of the conversation (of ``approval_id`` when
        given) out of ``pending``, atomically: ``UPDATE ... WHERE status =
        'pending' RETURNING``, so two answers to one card never both win.
        Returns what was flipped (empty: nothing was pending)."""
        statement = (
            update(ToolApproval)
            .where(
                ToolApproval.conversation_id == conversation_id,
                ToolApproval.status == APPROVAL_PENDING,
            )
            .values(status=status, decided_by=decided_by, reason=reason, decided_at=func.now())
            .returning(
                ToolApproval.approval_id,
                ToolApproval.tool_call_id,
                ToolApproval.tool_key,
                ToolApproval.assistant_message_id,
                ToolApproval.user_message_id,
                ToolApproval.effects,
            )
            .execution_options(synchronize_session=False)
        )
        if approval_id is not None:
            statement = statement.where(ToolApproval.approval_id == approval_id)
        rows = self.db.execute(statement).all()
        return [FlippedApproval(r[0], r[1], r[2], r[3], r[4], _rule_keys(r[2], r[5])) for r in rows]

    def call_row(self, conversation_id: int, message_id: str, tool_call_id: str):
        """The row of one call, or None."""
        return (
            self.db.query(ToolApproval)
            .filter(
                ToolApproval.conversation_id == conversation_id,
                ToolApproval.message_id == recorded_id(message_id),
                ToolApproval.tool_call_id == recorded_id(tool_call_id),
            )
            .one_or_none()
        )

    # ---------------------------------------------------- agent-created paths

    def created_paths(self, conversation_id: int) -> dict:
        """The paths the agent created in the conversation's work folder,
        each with the identity of the agent's version."""
        rows = self.db.query(
            AgentCreatedPath.path,
            AgentCreatedPath.ino,
            AgentCreatedPath.size,
            AgentCreatedPath.mtime_ns,
        ).filter(AgentCreatedPath.conversation_id == conversation_id)
        return {row[0]: (row[1], row[2], row[3]) for row in rows}

    def update_created_paths(self, conversation_id: int, add: dict, remove, moves) -> None:
        """Keep the set in step with an applied command
        (``src.shell.effects.apply_created_changes``)."""
        current = self.created_paths(conversation_id)
        after = apply_created_changes(current, add, remove, moves)
        stale = [p for p in current if after.get(p) != current[p]]
        for i in range(0, len(stale), 1000):
            self.db.query(AgentCreatedPath).filter(
                AgentCreatedPath.conversation_id == conversation_id,
                AgentCreatedPath.path.in_(stale[i : i + 1000]),
            ).delete(synchronize_session=False)
        for path, (ino, size, mtime_ns) in after.items():
            if current.get(path) != after[path]:
                self.db.add(
                    AgentCreatedPath(
                        conversation_id=conversation_id,
                        path=path,
                        ino=ino,
                        size=size,
                        mtime_ns=mtime_ns,
                    )
                )
        self.db.flush()

    def attach_answer(
        self,
        conversation_id: int,
        approval_id: str,
        answer_id: int,
        question_id: Optional[int],
    ) -> None:
        """Name the paused turn's answer row and its question on the card's
        rows."""
        self.db.execute(
            update(ToolApproval)
            .where(
                ToolApproval.conversation_id == conversation_id,
                ToolApproval.approval_id == approval_id,
            )
            .values(assistant_message_id=answer_id, user_message_id=question_id)
            .execution_options(synchronize_session=False)
        )

    def user_texts(self, conversation_id: int) -> list:
        """What the user typed in the conversation (its stored questions)."""
        rows = (
            self.db.query(Message.content)
            .filter(Message.conversation_id == conversation_id, Message.sender == "user")
            .order_by(Message.id)
        )
        return [row[0] for row in rows if row[0]]


def _rule_keys(tool_key: str, effects) -> tuple:
    if isinstance(effects, dict) and effects.get("asked_keys"):
        return tuple(effects["asked_keys"])
    return (tool_key,)
