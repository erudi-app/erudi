"""add conversation folder

``conversations.folder_path``: the folder of the computer the conversation
works in, resolved, set at creation and never changed. NULL (every existing
conversation): a free conversation, in its own work folder of the agent's
home. ``folder_volume``: the mount point that held the folder at creation,
which tells a disk that is not connected from its empty mount point.

Revision ID: a3f7c1d9e5b2
Revises: d7f1b3e9a5c2
Create Date: 2026-12-30
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "a3f7c1d9e5b2"
down_revision: Union[str, Sequence[str], None] = "d7f1b3e9a5c2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("conversations", sa.Column("folder_path", sa.Text(), nullable=True))
    op.add_column("conversations", sa.Column("folder_volume", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("conversations", "folder_volume")
    op.drop_column("conversations", "folder_path")
