"""add conversation workdir id

Every conversation gets the name of its work folder in the agent's home
(``conversations/<workdir_id>``): a UUID, unique, NOT NULL. An existing
conversation gets a fresh one (``gen_random_uuid()``); its folder does not
exist yet and is created at the first file the agent writes, as for a new
conversation. A UUID rather than the conversation's id: ids are reused after
a fresh database, a folder name never is. The server stamps a new row's id
too (``gen_random_uuid()``), so a row inserted by SQL alone gets one.

Revision ID: c4e8a2f6b1d3
Revises: c5e2a8f4b7d1
Create Date: 2026-12-30
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "c4e8a2f6b1d3"
down_revision: Union[str, Sequence[str], None] = "c5e2a8f4b7d1"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "conversations",
        sa.Column(
            "workdir_id",
            sa.String(length=36),
            nullable=False,
            server_default=sa.text("gen_random_uuid()::text"),
        ),
    )
    op.create_unique_constraint("conversations_workdir_id_key", "conversations", ["workdir_id"])


def downgrade() -> None:
    op.drop_constraint("conversations_workdir_id_key", "conversations", type_="unique")
    op.drop_column("conversations", "workdir_id")
