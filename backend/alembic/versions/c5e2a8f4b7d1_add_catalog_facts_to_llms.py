"""add catalog_facts to llms

The structured facts of a catalog row (family, line, kind, generation, name
size, total parameters, mixture of experts or dense, release date, downloads,
likes), built with the catalog (``src.database.catalog_facts``) and copied to
an installed row at download. Nullable with no default: the boot reconcile
fills the catalog rows from the bundled snapshot, and the startup backfill
completes the installed rows it can.

Revision ID: c5e2a8f4b7d1
Revises: d8b3f5a7c2e4
Create Date: 2026-12-29

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "c5e2a8f4b7d1"
down_revision: Union[str, Sequence[str], None] = "d8b3f5a7c2e4"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("llms", sa.Column("catalog_facts", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("llms", "catalog_facts")
