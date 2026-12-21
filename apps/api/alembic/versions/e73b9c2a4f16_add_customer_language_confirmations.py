"""Add customer language confirmation challenges."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "e73b9c2a4f16"
down_revision = "d61a8c3e9b42"
branch_labels = None
depends_on = None


def upgrade():

    op.create_table(
        "customer_language_confirmations",

        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "customer_session_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "proposed_language",
            sa.String(8),
            nullable=False,
        ),

        sa.Column(
            "expected_language_version",
            sa.Integer(),
            nullable=False,
        ),

        sa.Column(
            "employee_lifecycle_version",
            sa.BigInteger(),
            nullable=False,
        ),

        sa.Column(
            "conversation_lifecycle_version",
            sa.BigInteger(),
            nullable=False,
        ),

        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),

        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),

        sa.Column(
            "consumed_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),

        sa.PrimaryKeyConstraint("id"),

        sa.ForeignKeyConstraint(
            ["customer_session_id"],
            ["customer_sessions.id"],
            ondelete="CASCADE",
        ),

        sa.CheckConstraint(
            "proposed_language IN ('en', 'te', 'hi')",
            name="ck_customer_confirmation_language",
        ),

        sa.CheckConstraint(
            "expected_language_version >= 0",
            name="ck_customer_confirmation_language_version",
        ),

        sa.CheckConstraint(
            "employee_lifecycle_version >= 0",
            name="ck_customer_confirmation_employee_version",
        ),

        sa.CheckConstraint(
            "conversation_lifecycle_version >= 0",
            name="ck_customer_confirmation_conversation_version",
        ),

        sa.CheckConstraint(
            "expires_at > created_at",
            name="ck_customer_confirmation_expiry",
        ),

        sa.CheckConstraint(
            "consumed_at IS NULL OR "
            "(consumed_at >= created_at "
            "AND consumed_at < expires_at)",
            name="ck_customer_confirmation_consumption",
        ),
    )

    op.create_index(
        "ix_customer_confirmation_session",
        "customer_language_confirmations",
        ["customer_session_id"],
    )

    op.create_index(
        "ix_customer_confirmation_expiry",
        "customer_language_confirmations",
        ["expires_at"],
    )


def downgrade():

    op.drop_index(
        "ix_customer_confirmation_expiry",
        table_name="customer_language_confirmations",
    )

    op.drop_index(
        "ix_customer_confirmation_session",
        table_name="customer_language_confirmations",
    )

    op.drop_table("customer_language_confirmations")
