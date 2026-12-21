"""Single-use customer language confirmation challenges."""

import uuid

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
)

from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class CustomerLanguageConfirmation(Base):

    __tablename__ = "customer_language_confirmations"

    __table_args__ = (
        CheckConstraint(
            "proposed_language IN ('en', 'te', 'hi')",
            name="ck_customer_confirmation_language",
        ),
        CheckConstraint(
            "expected_language_version >= 0",
            name="ck_customer_confirmation_language_version",
        ),
        CheckConstraint(
            "employee_lifecycle_version >= 0",
            name="ck_customer_confirmation_employee_version",
        ),
        CheckConstraint(
            "conversation_lifecycle_version >= 0",
            name="ck_customer_confirmation_conversation_version",
        ),
        CheckConstraint(
            "expires_at > created_at",
            name="ck_customer_confirmation_expiry",
        ),
        CheckConstraint(
            "consumed_at IS NULL OR "
            "(consumed_at >= created_at "
            "AND consumed_at < expires_at)",
            name="ck_customer_confirmation_consumption",
        ),
        Index(
            "ix_customer_confirmation_session",
            "customer_session_id",
        ),
        Index(
            "ix_customer_confirmation_expiry",
            "expires_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    customer_session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "customer_sessions.id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    proposed_language: Mapped[str] = mapped_column(
        String(8),
        nullable=False,
    )

    expected_language_version: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    employee_lifecycle_version: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )

    conversation_lifecycle_version: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    consumed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
