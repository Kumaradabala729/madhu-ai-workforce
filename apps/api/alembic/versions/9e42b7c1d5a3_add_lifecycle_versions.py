"""Add database-managed lifecycle versions.

Revision ID: 9e42b7c1d5a3
Revises: 7c91e4b2a6d8
"""

from alembic import op
import sqlalchemy as sa


revision = "9e42b7c1d5a3"
down_revision = "7c91e4b2a6d8"
branch_labels = None
depends_on = None


TABLES = (
    ("ai_employees", "ck_ai_employee_lifecycle_version"),
    ("conversations", "ck_conversation_lifecycle_version"),
)


def upgrade():

    for table, constraint in TABLES:

        op.add_column(
            table,
            sa.Column(
                "lifecycle_version",
                sa.BigInteger(),
                nullable=False,
                server_default=sa.text("0"),
            ),
        )

        op.create_check_constraint(
            constraint,
            table,
            "lifecycle_version >= 0",
        )

    op.execute("""
        CREATE FUNCTION madhu_track_lifecycle_version()
        RETURNS trigger
        LANGUAGE plpgsql
        AS $$
        BEGIN
            IF TG_OP = 'INSERT' THEN
                NEW.lifecycle_version := 0;
                RETURN NEW;
            END IF;

            IF NEW.status IS DISTINCT FROM OLD.status THEN
                NEW.lifecycle_version :=
                    OLD.lifecycle_version + 1;
            ELSE
                NEW.lifecycle_version :=
                    OLD.lifecycle_version;
            END IF;

            RETURN NEW;
        END;
        $$;
    """)

    for table, _ in TABLES:

        op.execute(
            f"""
            CREATE TRIGGER trg_{table}_lifecycle_version
            BEFORE INSERT OR UPDATE ON {table}
            FOR EACH ROW
            EXECUTE FUNCTION madhu_track_lifecycle_version();
            """
        )


def downgrade():

    for table, _ in reversed(TABLES):

        op.execute(
            f"""
            DROP TRIGGER trg_{table}_lifecycle_version
            ON {table};
            """
        )

    op.execute(
        "DROP FUNCTION madhu_track_lifecycle_version();"
    )

    for table, constraint in reversed(TABLES):

        op.drop_constraint(
            constraint,
            table,
            type_="check",
        )

        op.drop_column(table, "lifecycle_version")
