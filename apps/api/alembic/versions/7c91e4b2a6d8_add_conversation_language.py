"""Add persistent conversation language.

Revision ID: 7c91e4b2a6d8
Revises: 2b5504a7ec5a
"""

from alembic import op
import sqlalchemy as sa


revision = "7c91e4b2a6d8"
down_revision = "2b5504a7ec5a"
branch_labels = None
depends_on = None


def upgrade() -> None:

    op.add_column(
        "conversations",
        sa.Column(
            "preferred_language",
            sa.String(length=8),
            nullable=True,
        ),
    )

    op.add_column(
        "conversations",
        sa.Column(
            "language_source",
            sa.String(length=20),
            nullable=True,
        ),
    )

    op.add_column(
        "conversations",
        sa.Column(
            "language_updated_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )

    op.add_column(
        "conversations",
        sa.Column(
            "language_version",
            sa.Integer(),
            server_default=sa.text("0"),
            nullable=False,
        ),
    )

    op.create_check_constraint(
        "ck_conversation_language_version",
        "conversations",
        "language_version >= 0",
    )

    op.create_check_constraint(
        "ck_conversation_language_state",
        "conversations",
        "(preferred_language IS NULL "
        "AND language_source IS NULL "
        "AND language_updated_at IS NULL "
        "AND language_version = 0) OR "
        "(preferred_language IS NOT NULL "
        "AND preferred_language IN ('en', 'te', 'hi') "
        "AND language_source IS NOT NULL "
        "AND language_source IN ('explicit', 'automatic') "
        "AND language_updated_at IS NOT NULL "
        "AND language_version > 0)",
    )


def downgrade() -> None:

    op.drop_constraint(
        "ck_conversation_language_state",
        "conversations",
        type_="check",
    )

    op.drop_constraint(
        "ck_conversation_language_version",
        "conversations",
        type_="check",
    )

    op.drop_column("conversations", "language_version")
    op.drop_column("conversations", "language_updated_at")
    op.drop_column("conversations", "language_source")
    op.drop_column("conversations", "preferred_language")
