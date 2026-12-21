"""Add scoped customer sessions.

Revision ID: c84f2a719d6e
Revises: 9e42b7c1d5a3
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "c84f2a719d6e"
down_revision = "9e42b7c1d5a3"
branch_labels = None
depends_on = None


def upgrade():

    op.create_table(
        "customer_sessions",

        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "organization_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "ai_employee_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "conversation_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
        ),

        sa.Column(
            "token_hash",
            sa.String(64),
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
            server_default=sa.func.now(),
            nullable=False,
        ),

        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),

        sa.Column(
            "revoked_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),

        sa.PrimaryKeyConstraint("id"),

        sa.ForeignKeyConstraint(
            ["organization_id"],
            ["organizations.id"],
            ondelete="CASCADE",
        ),

        sa.ForeignKeyConstraint(
            ["ai_employee_id"],
            ["ai_employees.id"],
            ondelete="CASCADE",
        ),

        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            ondelete="CASCADE",
        ),

        sa.UniqueConstraint(
            "token_hash",
            name="uq_customer_session_token_hash",
        ),

        sa.CheckConstraint(
            "token_hash ~ '^[0-9a-f]{64}$'",
            name="ck_customer_session_token_hash",
        ),

        sa.CheckConstraint(
            "expires_at > created_at",
            name="ck_customer_session_expiry",
        ),

        sa.CheckConstraint(
            "revoked_at IS NULL OR revoked_at >= created_at",
            name="ck_customer_session_revocation",
        ),

        sa.CheckConstraint(
            "employee_lifecycle_version >= 0",
            name="ck_customer_session_employee_version",
        ),

        sa.CheckConstraint(
            "conversation_lifecycle_version >= 0",
            name="ck_customer_session_conversation_version",
        ),
    )

    op.create_index(
        "ix_customer_session_scope",
        "customer_sessions",
        [
            "organization_id",
            "ai_employee_id",
            "conversation_id",
        ],
    )

    op.create_index(
        "ix_customer_session_expiry",
        "customer_sessions",
        ["expires_at"],
    )


def downgrade():

    op.drop_index(
        "ix_customer_session_expiry",
        table_name="customer_sessions",
    )

    op.drop_index(
        "ix_customer_session_scope",
        table_name="customer_sessions",
    )

    op.drop_table("customer_sessions")
