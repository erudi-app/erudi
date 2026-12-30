"""add shell effects and agent created paths

The shell (#541): a card for a shell command records the command's measured
effects with its row (``tool_approvals.effects``, JSON, NULL for every other
tool and for every existing row), and each conversation keeps the paths the
agent created in its work folder with the identity of the agent's version
(``agent_created_paths``: inode, size, date; created empty, following its
conversation), which Auto mode reads.

Revision ID: d7f1b3e9a5c2
Revises: c4e8a2f6b1d3
Create Date: 2026-12-30
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "d7f1b3e9a5c2"
down_revision: Union[str, Sequence[str], None] = "c4e8a2f6b1d3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("tool_approvals", sa.Column("effects", sa.JSON(), nullable=True))
    op.create_table(
        "agent_created_paths",
        sa.Column("conversation_id", sa.Integer(), nullable=False),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column("ino", sa.BigInteger(), nullable=False),
        sa.Column("size", sa.BigInteger(), nullable=False),
        sa.Column("mtime_ns", sa.BigInteger(), nullable=False),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("conversation_id", "path"),
    )


def downgrade() -> None:
    op.drop_table("agent_created_paths")
    op.drop_column("tool_approvals", "effects")
