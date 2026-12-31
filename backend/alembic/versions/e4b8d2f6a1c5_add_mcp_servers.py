"""add MCP servers

The MCP servers the user connects (#543), their tools as they last described
them, and the switches a conversation changes for itself. Their keys are in the
system's credential store, never in the database.

Revision ID: e4b8d2f6a1c5
Revises: d3a7c1e9f4b6
Create Date: 2026-12-31
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "e4b8d2f6a1c5"
down_revision: Union[str, Sequence[str], None] = "d3a7c1e9f4b6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _switch(name: str, on: bool) -> sa.Column:
    return sa.Column(
        name, sa.Boolean(), nullable=False, server_default=sa.true() if on else sa.false()
    )


def upgrade() -> None:
    op.create_table(
        "mcp_servers",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(60), nullable=False),
        sa.Column("kind", sa.String(8), nullable=False),
        sa.Column("url", sa.Text(), nullable=True),
        sa.Column("command", sa.Text(), nullable=True),
        sa.Column("env_names", postgresql.JSONB(), nullable=False, server_default="[]"),
        _switch("has_key", False),
        _switch("has_query", False),
        _switch("enabled", True),
        sa.Column("instructions", sa.Text(), nullable=True),
        _switch("discovered", False),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("uq_mcp_servers_name", "mcp_servers", [sa.text("lower(name)")], unique=True)
    op.create_table(
        "mcp_tools",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "server_id",
            sa.Integer(),
            sa.ForeignKey("mcp_servers.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("description", sa.Text(), nullable=False, server_default=""),
        sa.Column("input_schema", postgresql.JSONB(), nullable=False),
        sa.Column("read_only", sa.Boolean(), nullable=True),
        sa.Column("destructive", sa.Boolean(), nullable=True),
        _switch("enabled", False),
        _switch("changed", False),
        _switch("gone", False),
        sa.UniqueConstraint("server_id", "name", name="uq_mcp_tools_server_name"),
    )
    op.create_table(
        "conversation_mcp_choices",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "conversation_id",
            sa.Integer(),
            sa.ForeignKey("conversations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "server_id",
            sa.Integer(),
            sa.ForeignKey("mcp_servers.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "tool_id",
            sa.Integer(),
            sa.ForeignKey("mcp_tools.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("enabled", sa.Boolean(), nullable=False),
    )
    op.create_index(
        "uq_conversation_mcp_choices_server",
        "conversation_mcp_choices",
        ["conversation_id", "server_id"],
        unique=True,
        postgresql_where=sa.text("tool_id IS NULL"),
    )
    op.create_index(
        "uq_conversation_mcp_choices_tool",
        "conversation_mcp_choices",
        ["conversation_id", "tool_id"],
        unique=True,
        postgresql_where=sa.text("tool_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_table("conversation_mcp_choices")
    op.drop_table("mcp_tools")
    op.drop_table("mcp_servers")
