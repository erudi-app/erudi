"""add system_notifications_enabled to user_settings

The "System notifications" switch of the Settings page: whether the app shows
a system notification when an answer ends in a conversation the user is not
looking at. NOT NULL with a server default of true, so an install that
predates this revision announces answers like a fresh one; the switch exists
to let someone turn them off. The badges ignore it.

Revision ID: d8b3f5a7c2e4
Revises: f4b8d2a6c1e9
Create Date: 2026-12-06

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "d8b3f5a7c2e4"
down_revision: Union[str, Sequence[str], None] = "f4b8d2a6c1e9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "user_settings",
        sa.Column(
            "system_notifications_enabled",
            sa.Boolean(),
            nullable=False,
            server_default=sa.true(),
        ),
    )


def downgrade() -> None:
    op.drop_column("user_settings", "system_notifications_enabled")
