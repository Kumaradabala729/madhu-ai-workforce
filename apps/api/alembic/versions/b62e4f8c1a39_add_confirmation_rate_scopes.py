
"""Add independent customer confirmation rate scopes."""

from alembic import op


revision = "b62e4f8c1a39"
down_revision = "a95d2e8b4c17"
branch_labels = None
depends_on = None


TABLE = "customer_voice_rate_limits"
CONSTRAINT = "ck_customer_voice_rate_scope"


def upgrade():

    op.drop_constraint(
        CONSTRAINT,
        TABLE,
        type_="check",
    )

    op.create_check_constraint(
        CONSTRAINT,
        TABLE,
        "scope IN ('organization', 'session', "
        "'confirm_org', 'confirm_session')",
    )


def downgrade():

    op.execute(
        "DELETE FROM customer_voice_rate_limits "
        "WHERE scope IN "
        "('confirm_org', 'confirm_session')"
    )

    op.drop_constraint(
        CONSTRAINT,
        TABLE,
        type_="check",
    )

    op.create_check_constraint(
        CONSTRAINT,
        TABLE,
        "scope IN ('organization', 'session')",
    )
