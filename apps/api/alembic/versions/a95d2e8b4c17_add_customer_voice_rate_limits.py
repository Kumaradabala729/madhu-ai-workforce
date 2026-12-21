"""Add persistent customer voice rate limits."""

from alembic import op

import sqlalchemy as sa

from sqlalchemy.dialects import postgresql


revision = "a95d2e8b4c17"
down_revision = 'f84c1d7a2e95'
branch_labels = None
depends_on = None


def upgrade():

    op.create_table(
        "customer_voice_rate_limits",

        sa.Column(
            "scope",
            sa.String(20),
            nullable=False,
        ),

        sa.Column(
            "scope_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "window_start",
            sa.BigInteger(),
            nullable=False,
        ),

        sa.Column(
            "request_count",
            sa.Integer(),
            nullable=False,
        ),

        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),

        sa.PrimaryKeyConstraint(
            "scope",
            "scope_id",
            "window_start",
        ),

        sa.CheckConstraint(
            "scope IN ('organization', 'session')",
            name="ck_customer_voice_rate_scope",
        ),

        sa.CheckConstraint(
            "window_start >= 0",
            name="ck_customer_voice_rate_window",
        ),

        sa.CheckConstraint(
            "request_count > 0",
            name="ck_customer_voice_rate_count",
        ),
    )

    op.create_index(
        "ix_customer_voice_rate_expiry",
        "customer_voice_rate_limits",
        ["expires_at"],
    )


def downgrade():

    op.drop_index(
        "ix_customer_voice_rate_expiry",
        table_name="customer_voice_rate_limits",
    )

    op.drop_table(
        "customer_voice_rate_limits"
    )
