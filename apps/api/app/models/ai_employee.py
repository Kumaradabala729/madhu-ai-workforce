
import uuid
from typing import Optional

from sqlalchemy import BigInteger, CheckConstraint, ForeignKey, String, Text, UniqueConstraint, text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class AIEmployee(Base):
    __tablename__ = "ai_employees"
    voice_preference: Mapped[Optional[str]] = mapped_column(String(24))

    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "id",
            name="uq_ai_employee_org_id",
        ),
        CheckConstraint(
            "lifecycle_version >= 0",
            name="ck_ai_employee_lifecycle_version",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    role: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        default="sales",
        server_default="sales",
    )

    description: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    language: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="en",
        server_default="en",
    )

    lifecycle_version: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
        default=0,
        server_default="0",
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="draft",
        server_default="draft",
    )

    # AI Employee configuration

    personality: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
    )

    system_prompt: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    responsibilities: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )
    communication_tone: Mapped[Optional[str]] = mapped_column(
        String(100),
        nullable=True,
    )

    secondary_language: Mapped[Optional[str]] = mapped_column(
        String(20),
        nullable=True,
    )

    behavioral_rules: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )
