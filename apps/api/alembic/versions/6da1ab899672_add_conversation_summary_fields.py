
"""add conversation summary fields

Revision ID: 6da1ab899672
Revises: f7e155647d61
Create Date: 2026-11-18 22:23:33.468055

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "6da1ab899672"
down_revision: Union[str, Sequence[str], None] = "f7e155647d61"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "conversations",
        sa.Column("summary", sa.Text(), nullable=True),
    )

    op.add_column(
        "conversations",
        sa.Column(
            "summary_updated_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("conversations", "summary_updated_at")
    op.drop_column("conversations", "summary")
