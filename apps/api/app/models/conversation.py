
import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    UniqueConstraint,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class Conversation(Base):
    __tablename__ = "conversations"

    __table_args__ = (
        UniqueConstraint(
            "organization_id",
            "ai_employee_id",
            "id",
            name="uq_conversation_org_employee_id",
        ),
        ForeignKeyConstraint(
            ["organization_id", "ai_employee_id"],
            ["ai_employees.organization_id", "ai_employees.id"],
            name="fk_conversation_employee_scope",
        ),
        CheckConstraint(
            "lifecycle_version >= 0",
            name="ck_conversation_lifecycle_version",
        ),
        CheckConstraint(
            "language_version >= 0",
            name="ck_conversation_language_version",
        ),
        CheckConstraint(
            "(preferred_language IS NULL "
            "AND language_source IS NULL "
            "AND language_updated_at IS NULL "
            "AND language_version = 0) OR "
            "(preferred_language IS NOT NULL "
            "AND preferred_language IN ('en', 'te', 'hi') "
            "AND language_source IS NOT NULL "
            "AND language_source IN ('explicit', 'automatic') "
            "AND language_updated_at IS NOT NULL "
            "AND language_version > 0)",
            name="ck_conversation_language_state",
        ),
        Index(
            "ix_conversation_org_employee_created",
            "organization_id",
            "ai_employee_id",
            "created_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("organizations.id"),
        nullable=False,
        index=True,
    )

    ai_employee_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("ai_employees.id"),
        nullable=False,
        index=True,
    )

    lifecycle_version: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
        default=0,
        server_default="0",
    )

    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="active",
        server_default="active",
    )

    channel: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="web",
        server_default="web",
    )

    preferred_language: Mapped[Optional[str]] = mapped_column(
        String(8),
        nullable=True,
    )

    language_source: Mapped[Optional[str]] = mapped_column(
        String(20),
        nullable=True,
    )

    language_updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    language_version: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )

    summary: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    summary_updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
