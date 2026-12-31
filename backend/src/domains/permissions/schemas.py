"""Request and response models of the permissions routes (#902)."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

PermissionMode = Literal["ask", "auto", "never_ask"]
RuleDecision = Literal["allow", "ask", "refuse"]
ToolKey = str


class PermissionRuleOrigin(BaseModel):
    """What a rule on an MCP tool is named by: its server and its own name."""

    server: str
    tool: str


class PermissionRuleItem(BaseModel):
    """A rule as a screen lists it. ``origin``: an MCP tool's; any other key
    has a name of the interface's own."""

    tool_key: ToolKey
    group: str
    decision: RuleDecision
    origin: Optional[PermissionRuleOrigin] = None


class PermissionRuleUpdate(BaseModel):
    """A rule to store at a level; ``decision`` None removes a conversation
    rule (``Retirer``) or puts a global key back on its default."""

    tool_key: ToolKey = Field(..., max_length=64)
    decision: Optional[RuleDecision] = None


class PermissionsResponse(BaseModel):
    """The global mode and every rule in effect (a key with no stored rule
    shows its default)."""

    mode: PermissionMode
    rules: List[PermissionRuleItem]


class PermissionsUpdate(BaseModel):
    """A partial update of the global mode and rules."""

    mode: Optional[PermissionMode] = None
    rules: Optional[List[PermissionRuleUpdate]] = Field(default=None, max_length=256)


class ConversationPermissionsResponse(BaseModel):
    """A conversation's own mode (None: it follows the global one), the mode
    in effect, its own rules, and the card waiting in it, if any."""

    mode: Optional[PermissionMode] = None
    effective_mode: PermissionMode
    rules: List[PermissionRuleItem]
    pending_approval_id: Optional[str] = None
    settled: bool = False


class ConversationPermissionsUpdate(BaseModel):
    """A partial update of a conversation's mode (null: follow the global
    one) and rules (a null decision removes the rule)."""

    mode: Optional[PermissionMode] = None
    rules: Optional[List[PermissionRuleUpdate]] = Field(default=None, max_length=256)


class ApprovalExplanation(BaseModel):
    """The card's sentence: the template key and its parameters. A shell
    command's card (``key`` ``shell``) carries one sentence per kind of
    effect instead (``sentences``: ``{key, params}`` each, under
    ``permissions:explain.shell``), the rule keys it asks under when there are
    several, and the memories and the skills it would keep
    (``src.agents.permissions.explanation``)."""

    key: str
    params: dict
    sentences: Optional[List[dict]] = None
    tool_keys: Optional[List[str]] = None
    memories: Optional[List[dict]] = None
    skills: Optional[List[dict]] = None


class ApprovalCallItem(BaseModel):
    """One asked call of a card, exactly as the model wrote it."""

    tool_call_id: str
    tool: str
    tool_key: str
    kind: Literal["tool", "command"] = "tool"
    args: dict
    explanation: ApprovalExplanation


class PendingApproval(BaseModel):
    """The card waiting in a conversation."""

    approval_id: str
    assistant_message_id: Optional[int] = None
    mode: PermissionMode
    calls: List[ApprovalCallItem]


class ApprovalDecision(BaseModel):
    """The answer to a card: once, for this conversation, always, or a
    refusal with the user's reason for the model."""

    decision: Literal["allow_once", "allow_conversation", "allow_always", "refuse"]
    reason: Optional[str] = Field(default=None, max_length=2000)


class ApprovalStopResponse(BaseModel):
    """A card Stop refused."""

    approval_id: str
    status: Literal["refused"]
