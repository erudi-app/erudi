"""add client_turn_id to messages

Revision ID: c5e8a1f3d7b2
Revises: b2d6f8a4c3e9
Create Date: 2026-12-05 12:00:00.000000

The client names each turn it sends (``client_turn_id`` on
``POST /conversations/{id}/query``, a UUID it generates), and the name is kept
on the turn's user row, as it is on the question's ``HumanMessage`` in the
checkpointer thread: an operation on a turn after it ended finds the turn in
both stores by identity, never by position. Nullable with no default: a
message stored before this revision, an assistant row and a turn sent without
a name have none. The name is a UUID (36 characters, kept in lowercase), and
it names one turn of its conversation: a reused one would replace a question
in place in the thread, so ``(conversation_id, client_turn_id)`` is unique
(the NULLs never collide), which also serves the lookup by name.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c5e8a1f3d7b2"
down_revision: Union[str, Sequence[str], None] = "b2d6f8a4c3e9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("messages", sa.Column("client_turn_id", sa.String(length=36), nullable=True))
    op.create_index(
        "ix_messages_conversation_id_client_turn_id",
        "messages",
        ["conversation_id", "client_turn_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("ix_messages_conversation_id_client_turn_id", table_name="messages")
    op.drop_column("messages", "client_turn_id")
