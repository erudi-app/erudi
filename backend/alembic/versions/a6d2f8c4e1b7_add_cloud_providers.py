"""add cloud providers

The providers of cloud models (#901) and their models: a cloud model is a row
of ``llms`` in the new state ``local = 3``, bound to its provider, with the id
the provider knows it by and whether the model picker shows it; an assistant
made from it names the same provider and id. The global
memory's switch for cloud models is off for every install.

Revision ID: a6d2f8c4e1b7
Revises: e4b8d2f6a1c5
Create Date: 2026-12-31
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "a6d2f8c4e1b7"
down_revision: Union[str, Sequence[str], None] = "e4b8d2f6a1c5"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "providers",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("name", sa.String(length=80), nullable=False),
        sa.Column("protocol", sa.String(length=12), nullable=False),
        sa.Column("base_url", sa.String(length=500), nullable=False),
        sa.Column("key_ref", sa.String(length=32), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("protocol IN ('openai', 'anthropic')", name="ck_providers_protocol"),
    )
    op.add_column("llms", sa.Column("provider_id", sa.Integer(), nullable=True))
    op.add_column("llms", sa.Column("provider_model", sa.String(), nullable=True))
    op.add_column("llms", sa.Column("in_picker", sa.Boolean(), nullable=True))
    op.create_foreign_key(
        "llms_provider_id_fkey", "llms", "providers", ["provider_id"], ["id"], ondelete="CASCADE"
    )
    op.create_index(
        "uq_llms_provider_model",
        "llms",
        ["provider_id", "provider_model"],
        unique=True,
        postgresql_where=sa.text("NOT is_attached_to_kb"),
    )
    op.create_check_constraint(
        "ck_llms_cloud",
        "llms",
        "(local = 3) = (provider_id IS NOT NULL AND provider_model IS NOT NULL "
        "AND in_picker IS NOT NULL)",
    )
    op.add_column(
        "user_settings",
        sa.Column("cloud_memory_enabled", sa.Boolean(), nullable=False, server_default=sa.false()),
    )


def downgrade() -> None:
    op.drop_column("user_settings", "cloud_memory_enabled")
    # The assistants made from a cloud model stay, to be bound to another model.
    op.execute(
        "UPDATE llms SET local = 1, provider_id = NULL, provider_model = NULL, in_picker = NULL "
        "WHERE local = 3 AND is_attached_to_kb"
    )
    op.execute("DELETE FROM llms WHERE local = 3")
    op.drop_constraint("ck_llms_cloud", "llms", type_="check")
    op.drop_index("uq_llms_provider_model", table_name="llms")
    op.drop_constraint("llms_provider_id_fkey", "llms", type_="foreignkey")
    op.drop_column("llms", "in_picker")
    op.drop_column("llms", "provider_model")
    op.drop_column("llms", "provider_id")
    op.drop_table("providers")
