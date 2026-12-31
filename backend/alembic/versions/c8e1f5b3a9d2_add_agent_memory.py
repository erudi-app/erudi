"""add agent memory

The agent's memory (#578): its general switch in Settings
(``user_settings.agent_memory_enabled``) and each conversation's own use of the
global memory (``conversations.global_memory_enabled``), both on for every
existing row as for a new one. The memories themselves are files.

Revision ID: c8e1f5b3a9d2
Revises: c8a4e1f6b2d7
Create Date: 2026-12-30
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "c8e1f5b3a9d2"
down_revision: Union[str, Sequence[str], None] = "c8a4e1f6b2d7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "user_settings",
        sa.Column("agent_memory_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
    )
    op.add_column(
        "conversations",
        sa.Column("global_memory_enabled", sa.Boolean(), nullable=False, server_default=sa.true()),
    )


def downgrade() -> None:
    op.drop_column("conversations", "global_memory_enabled")
    op.drop_column("user_settings", "agent_memory_enabled")
