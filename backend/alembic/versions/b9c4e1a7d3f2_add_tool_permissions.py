"""add tool permissions: modes, rules and approvals

The permissions of the agent's tools (#902): the global permission mode on
user_settings (NOT NULL, ``ask`` for every existing row, the mode an install
had in effect before: none asked, and ``ask`` changes nothing until a rule
says ``ask``), a conversation's own mode on conversations (NULL: the global
one applies), the rules (``permission_rules``: a NULL conversation for a
global rule; one rule per key and level, two partial unique indexes) and the
calls a paused turn holds (``tool_approvals``, one row per call of a step
that asked, keyed by its conversation, the thread's AI message and the
call's id, with its position in the step). Both tables are created empty,
and both follow their conversation (ON DELETE CASCADE); an approval keeps
its answer row and its turn's question row as SET NULL.

Revision ID: b9c4e1a7d3f2
Revises: d8b3f5a7c2e4
Create Date: 2026-12-29
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "b9c4e1a7d3f2"
down_revision: Union[str, Sequence[str], None] = "d8b3f5a7c2e4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "user_settings",
        sa.Column("permission_mode", sa.String(length=12), nullable=False, server_default="ask"),
    )
    op.add_column(
        "conversations",
        sa.Column("permission_mode", sa.String(length=12), nullable=True),
    )
    op.create_table(
        "permission_rules",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("conversation_id", sa.Integer(), nullable=True),
        sa.Column("tool_key", sa.String(length=64), nullable=False),
        sa.Column("decision", sa.String(length=8), nullable=False),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "uq_permission_rules_global",
        "permission_rules",
        ["tool_key"],
        unique=True,
        postgresql_where=sa.text("conversation_id IS NULL"),
    )
    op.create_index(
        "uq_permission_rules_conversation",
        "permission_rules",
        ["conversation_id", "tool_key"],
        unique=True,
        postgresql_where=sa.text("conversation_id IS NOT NULL"),
    )
    op.create_table(
        "tool_approvals",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("approval_id", sa.String(length=36), nullable=False),
        sa.Column("conversation_id", sa.Integer(), nullable=False),
        sa.Column("assistant_message_id", sa.Integer(), nullable=True),
        sa.Column("user_message_id", sa.Integer(), nullable=True),
        sa.Column("message_id", sa.String(length=128), nullable=False),
        sa.Column("tool_call_id", sa.String(length=128), nullable=False),
        sa.Column("position", sa.Integer(), server_default="0", nullable=False),
        sa.Column("tool_name", sa.String(length=128), nullable=False),
        sa.Column("tool_key", sa.String(length=64), nullable=False),
        sa.Column("args", sa.JSON(), nullable=True),
        sa.Column("status", sa.String(length=12), nullable=False),
        sa.Column("decided_by", sa.String(length=16), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.Column("decided_at", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["assistant_message_id"], ["messages.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["user_message_id"], ["messages.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "uq_tool_approvals_call",
        "tool_approvals",
        ["conversation_id", "message_id", "tool_call_id"],
        unique=True,
    )
    op.create_index(
        "ix_tool_approvals_conversation_id_status",
        "tool_approvals",
        ["conversation_id", "status"],
        unique=False,
    )
    op.create_index(
        "ix_tool_approvals_approval_id", "tool_approvals", ["approval_id"], unique=False
    )
    # The message rows the approvals point to (SET NULL): indexed, so deleting
    # a message never scans the table.
    op.create_index(
        "ix_tool_approvals_assistant_message_id",
        "tool_approvals",
        ["assistant_message_id"],
        unique=False,
    )
    op.create_index(
        "ix_tool_approvals_user_message_id", "tool_approvals", ["user_message_id"], unique=False
    )


def downgrade() -> None:
    op.drop_index("ix_tool_approvals_user_message_id", table_name="tool_approvals")
    op.drop_index("ix_tool_approvals_assistant_message_id", table_name="tool_approvals")
    op.drop_index("ix_tool_approvals_approval_id", table_name="tool_approvals")
    op.drop_index("ix_tool_approvals_conversation_id_status", table_name="tool_approvals")
    op.drop_index("uq_tool_approvals_call", table_name="tool_approvals")
    op.drop_table("tool_approvals")
    op.drop_index("uq_permission_rules_conversation", table_name="permission_rules")
    op.drop_index("uq_permission_rules_global", table_name="permission_rules")
    op.drop_table("permission_rules")
    op.drop_column("conversations", "permission_mode")
    op.drop_column("user_settings", "permission_mode")
