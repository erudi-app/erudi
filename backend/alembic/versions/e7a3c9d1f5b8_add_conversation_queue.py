"""add conversation_queue

Revision ID: e7a3c9d1f5b8
Revises: c5e8a1f3d7b2
Create Date: 2026-12-05 18:00:00.000000

The messages a user queues behind an answer are mirrored here by the
renderer, so a reload, a closed window or a quit finds them again: one row per
queued message, named by the client (``queue_id``, a UUID kept in lowercase),
in its conversation's order (``position``). A queued message holds what a
query would carry: its text (``''`` when the attachments carry the message)
and the local paths of its images and documents. A conversation's queued
messages go with it (ON DELETE CASCADE). Created empty: nothing was queued
before this revision.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "e7a3c9d1f5b8"
down_revision: Union[str, Sequence[str], None] = "c5e8a1f3d7b2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "conversation_queue",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("conversation_id", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("question", sa.Text(), server_default="", nullable=False),
        sa.Column("image_paths", sa.JSON(), nullable=True),
        sa.Column("attachments", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_conversation_queue_conversation_id_position",
        "conversation_queue",
        ["conversation_id", "position"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_conversation_queue_conversation_id_position", table_name="conversation_queue")
    op.drop_table("conversation_queue")
