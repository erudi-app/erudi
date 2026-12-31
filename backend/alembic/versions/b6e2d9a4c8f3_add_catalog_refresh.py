"""add catalog refresh

The background refresh of the model catalog (#403): its Settings switch
(``user_settings.catalog_refresh_enabled``, on for every existing install as for
a fresh one) and the highest catalog sequence ever applied
(``startup_variables.catalog_sequence``, 0 before the first), which refuses an
older catalog even when the saved one is lost.

Revision ID: b6e2d9a4c8f3
Revises: a3f7c1d9e5b2
Create Date: 2026-12-30
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "b6e2d9a4c8f3"
down_revision: Union[str, Sequence[str], None] = "a3f7c1d9e5b2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "user_settings",
        sa.Column(
            "catalog_refresh_enabled", sa.Boolean(), nullable=False, server_default=sa.true()
        ),
    )
    op.add_column(
        "startup_variables",
        sa.Column("catalog_sequence", sa.BigInteger(), nullable=False, server_default="0"),
    )


def downgrade() -> None:
    op.drop_column("startup_variables", "catalog_sequence")
    op.drop_column("user_settings", "catalog_refresh_enabled")
