
"""add lead assignment

Revision ID: e004ddd2b374
Revises: 88462ec0f961
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "e004ddd2b374"
down_revision: Union[str, Sequence[str], None] = "88462ec0f961"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "leads",
        sa.Column("assigned_to", sa.UUID(), nullable=True),
    )

    op.create_foreign_key(
        "fk_leads_assigned_to_users",
        "leads",
        "users",
        ["assigned_to"],
        ["id"],
        ondelete="SET NULL",
    )

    op.create_index(
        "ix_leads_assigned_to",
        "leads",
        ["assigned_to"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_leads_assigned_to", table_name="leads")

    op.drop_constraint(
        "fk_leads_assigned_to_users",
        "leads",
        type_="foreignkey",
    )

    op.drop_column("leads", "assigned_to")
