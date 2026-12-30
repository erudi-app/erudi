"""add model update to download jobs

A download that updates an installed model says so on its job (#560), so the
move of the old model's conversations and assistants, then the old model's
deletion, are finished by the next start when the app stops in between:
``update_of_llm_id`` (the old model, NULL once it is deleted),
``update_keep_old`` (the user asked to keep it), ``update_state`` (NULL for an
ordinary download) and ``update_error_code`` (why nothing was moved).

Revision ID: c8a4e1f6b2d7
Revises: d3a7c9e1f4b2
Create Date: 2026-12-30
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "c8a4e1f6b2d7"
down_revision: Union[str, Sequence[str], None] = "d3a7c9e1f4b2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_FK = "download_jobs_update_of_llm_id_fkey"


def upgrade() -> None:
    op.add_column("download_jobs", sa.Column("update_of_llm_id", sa.Integer(), nullable=True))
    op.create_foreign_key(
        _FK, "download_jobs", "llms", ["update_of_llm_id"], ["id"], ondelete="SET NULL"
    )
    op.add_column(
        "download_jobs",
        sa.Column("update_keep_old", sa.Boolean(), nullable=False, server_default=sa.false()),
    )
    op.add_column("download_jobs", sa.Column("update_state", sa.String(16), nullable=True))
    op.add_column("download_jobs", sa.Column("update_error_code", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("download_jobs", "update_error_code")
    op.drop_column("download_jobs", "update_state")
    op.drop_column("download_jobs", "update_keep_old")
    op.drop_constraint(_FK, "download_jobs", type_="foreignkey")
    op.drop_column("download_jobs", "update_of_llm_id")
