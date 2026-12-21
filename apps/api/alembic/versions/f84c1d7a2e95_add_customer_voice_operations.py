"""Add persistent customer voice operations."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "f84c1d7a2e95"
down_revision = "e73b9c2a4f16"
branch_labels = None
depends_on = None


def upgrade():

    op.create_table(
        "customer_voice_operations",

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
            "idempotency_key_hash",
            sa.String(64),
            nullable=False,
        ),

        sa.Column(
            "request_fingerprint",
            sa.String(64),
            nullable=False,
        ),

        sa.Column(
            "execution_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "status",
            sa.String(20),
            nullable=False,
        ),

        sa.Column(
            "response",
            postgresql.JSONB(none_as_null=True),
            nullable=True,
        ),

        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),

        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),

        sa.Column(
            "lease_expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),

        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),

        sa.Column(
            "completed_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),

        sa.PrimaryKeyConstraint("id"),

        sa.ForeignKeyConstraint(
            ["customer_session_id"],
            ["customer_sessions.id"],
            ondelete="CASCADE",
        ),

        sa.UniqueConstraint(
            "customer_session_id",
            "idempotency_key_hash",
            name="uq_customer_voice_operation_key",
        ),

        sa.CheckConstraint(
            "idempotency_key_hash ~ '^[0-9a-f]{64}$'",
            name="ck_voice_operation_key_hash",
        ),

        sa.CheckConstraint(
            "request_fingerprint ~ '^[0-9a-f]{64}$'",
            name="ck_voice_operation_fingerprint",
        ),

        sa.CheckConstraint(
            "status IN ('processing', 'completed', 'failed')",
            name="ck_voice_operation_status",
        ),

        sa.CheckConstraint(
            "expires_at > created_at",
            name="ck_voice_operation_expiry",
        ),

        sa.CheckConstraint(
            "lease_expires_at > created_at "
            "AND lease_expires_at <= expires_at",
            name="ck_voice_operation_lease",
        ),

        sa.CheckConstraint(
            "updated_at >= created_at",
            name="ck_voice_operation_updated_at",
        ),

        sa.CheckConstraint(
            "response IS NULL OR "
            "jsonb_typeof(response) = 'object'",
            name="ck_voice_operation_response_object",
        ),

        sa.CheckConstraint(
            "(status = 'processing' "
            "AND response IS NULL "
            "AND completed_at IS NULL) OR "
            "(status = 'completed' "
            "AND response IS NOT NULL "
            "AND completed_at IS NOT NULL) OR "
            "(status = 'failed' "
            "AND response IS NULL "
            "AND completed_at IS NOT NULL)",
            name="ck_voice_operation_state",
        ),

        sa.CheckConstraint(
            "completed_at IS NULL OR "
            "(completed_at >= created_at "
            "AND completed_at <= updated_at "
            "AND completed_at < expires_at)",
            name="ck_voice_operation_completion",
        ),
    )

    op.create_index(
        "ix_voice_operation_expiry",
        "customer_voice_operations",
        ["expires_at"],
    )

    op.create_index(
        "ix_voice_operation_status_lease",
        "customer_voice_operations",
        ["status", "lease_expires_at"],
    )


def downgrade():

    op.drop_index(
        "ix_voice_operation_status_lease",
        table_name="customer_voice_operations",
    )

    op.drop_index(
        "ix_voice_operation_expiry",
        table_name="customer_voice_operations",
    )

    op.drop_table("customer_voice_operations")
