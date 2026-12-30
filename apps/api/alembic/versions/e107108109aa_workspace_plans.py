"""Workspace planning only. No delivery workers."""
from alembic import op
import sqlalchemy as sa

revision = "e107108109aa"
down_revision = "b62e4f8c1a39"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("ai_employees", sa.Column("voice_preference", sa.String(24)))
    op.add_column("leads", sa.Column("contact_permission", sa.String(16), nullable=False, server_default="unknown"))
    op.add_column("leads", sa.Column("permission_reference", sa.String(120)))
    op.create_check_constraint("ck_lead_permission", "leads",
        "contact_permission IN ('blocked','unknown') OR (contact_permission IN ('email','whatsapp','call') AND permission_reference IS NOT NULL AND length(trim(permission_reference)) > 0)")
    op.create_table("campaign_plans",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("organization_id", sa.Uuid(), sa.ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("channel", sa.String(16), nullable=False),
        sa.Column("segment", sa.String(16), nullable=False),
        sa.Column("scheduled_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("cancelled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.CheckConstraint("channel IN ('email','whatsapp','call')", name="ck_plan_channel"),
        sa.CheckConstraint("segment IN ('new','contacted','qualified')", name="ck_plan_segment"))
    op.create_index("ix_plan_org_date", "campaign_plans", ["organization_id","scheduled_at"])


def downgrade():
    op.drop_table("campaign_plans")
    op.drop_constraint("ck_lead_permission", "leads", type_="check")
    op.drop_column("leads", "permission_reference")
    op.drop_column("leads", "contact_permission")
    op.drop_column("ai_employees", "voice_preference")
