"""add skills state

Whether each of the agent's skills is switched on, and where it came from
(#542), by its folder's name. The skills themselves are files.

Revision ID: d3a7c1e9f4b6
Revises: c8e1f5b3a9d2
Create Date: 2026-12-30
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "d3a7c1e9f4b6"
down_revision: Union[str, Sequence[str], None] = "c8e1f5b3a9d2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "skills_state",
        sa.Column("name", sa.String(length=64), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("origin", sa.String(length=16), nullable=False),
        sa.PrimaryKeyConstraint("name"),
    )


def downgrade() -> None:
    op.drop_table("skills_state")
