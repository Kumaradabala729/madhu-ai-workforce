from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, Index, String, false
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class CampaignPlan(Base):
    __tablename__ = "campaign_plans"
    __table_args__ = (
        Index("ix_plan_org_date", "organization_id", "scheduled_at"),
        CheckConstraint("channel IN ('email','whatsapp','call')", name="ck_plan_channel"),
        CheckConstraint("segment IN ('new','contacted','qualified')", name="ck_plan_segment"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    organization_id: Mapped[UUID] = mapped_column(ForeignKey("organizations.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(120))
    channel: Mapped[str] = mapped_column(String(16))
    segment: Mapped[str] = mapped_column(String(16))
    scheduled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    cancelled: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
