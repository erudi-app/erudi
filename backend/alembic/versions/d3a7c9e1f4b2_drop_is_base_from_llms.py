"""drop llms.is_base

The catalog holds the foundation publishers' models only (#560), so the flag says
nothing ``local = 0`` does not say. The community suggestions a database still
holds are not touched here: the catalog reconcile of the same start removes every
suggestion the catalog no longer lists.

Revision ID: d3a7c9e1f4b2
Revises: b6e2d9a4c8f3
Create Date: 2026-12-30
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "d3a7c9e1f4b2"
down_revision: Union[str, Sequence[str], None] = "b6e2d9a4c8f3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_column("llms", "is_base")


def downgrade() -> None:
    """Re-add the column, every row False, as its own upgrade left existing rows."""
    op.add_column(
        "llms",
        sa.Column("is_base", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.alter_column("llms", "is_base", server_default=None)
