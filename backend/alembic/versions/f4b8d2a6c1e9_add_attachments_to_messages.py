"""add attachments to messages

Revision ID: f4b8d2a6c1e9
Revises: e7a3c9d1f5b8
Create Date: 2026-12-06 12:00:00.000000

A user row records what its question carried, as the query (or the queue
settle) wrote it: ``{"question": <the words as typed>, "image_paths": [...],
"attachments": [...]}``. Regenerating the answer sends that question again
from this record, never from the displayed content, whose markers a typed
text can imitate. Nullable with no default: a message stored before this
revision, and every assistant row, has none; nothing is guessed for the old
rows.
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "f4b8d2a6c1e9"
down_revision: Union[str, Sequence[str], None] = "e7a3c9d1f5b8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("messages", sa.Column("attachments", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("messages", "attachments")
