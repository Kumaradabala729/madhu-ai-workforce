"""Enforce composite customer session tenant scope.

Revision ID: d61a8c3e9b42
Revises: c84f2a719d6e
"""

from alembic import op


revision = "d61a8c3e9b42"
down_revision = "c84f2a719d6e"
branch_labels = None
depends_on = None


def upgrade():

    op.create_unique_constraint(
        "uq_ai_employee_org_id",
        "ai_employees",
        ["organization_id", "id"],
    )

    op.create_unique_constraint(
        "uq_conversation_org_employee_id",
        "conversations",
        ["organization_id", "ai_employee_id", "id"],
    )

    op.create_foreign_key(
        "fk_conversation_employee_scope",
        "conversations",
        "ai_employees",
        ["organization_id", "ai_employee_id"],
        ["organization_id", "id"],
    )

    op.create_foreign_key(
        "fk_customer_session_employee_scope",
        "customer_sessions",
        "ai_employees",
        ["organization_id", "ai_employee_id"],
        ["organization_id", "id"],
        ondelete="CASCADE",
    )

    op.create_foreign_key(
        "fk_customer_session_conversation_scope",
        "customer_sessions",
        "conversations",
        ["organization_id", "ai_employee_id", "conversation_id"],
        ["organization_id", "ai_employee_id", "id"],
        ondelete="CASCADE",
    )


def downgrade():

    op.drop_constraint(
        "fk_customer_session_conversation_scope",
        "customer_sessions",
        type_="foreignkey",
    )

    op.drop_constraint(
        "fk_customer_session_employee_scope",
        "customer_sessions",
        type_="foreignkey",
    )

    op.drop_constraint(
        "fk_conversation_employee_scope",
        "conversations",
        type_="foreignkey",
    )

    op.drop_constraint(
        "uq_conversation_org_employee_id",
        "conversations",
        type_="unique",
    )

    op.drop_constraint(
        "uq_ai_employee_org_id",
        "ai_employees",
        type_="unique",
    )
