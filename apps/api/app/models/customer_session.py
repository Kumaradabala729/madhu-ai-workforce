import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class CustomerSession(Base):
    """Scoped customer access credential."""

    __tablename__ = "customer_sessions"

    __table_args__ = (
        ForeignKeyConstraint(
            ["organization_id", "ai_employee_id"],
            ["ai_employees.organization_id", "ai_employees.id"],
            name="fk_customer_session_employee_scope",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["organization_id", "ai_employee_id", "conversation_id"],
            [
                "conversations.organization_id",
                "conversations.ai_employee_id",
                "conversations.id",
            ],
            name="fk_customer_session_conversation_scope",
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "token_hash",
            name="uq_customer_session_token_hash",
        ),
        CheckConstraint(
            "token_hash ~ '^[0-9a-f]{64}$'",
            name="ck_customer_session_token_hash",
        ),
        CheckConstraint(
            "expires_at > created_at",
            name="ck_customer_session_expiry",
        ),
        CheckConstraint(
            "revoked_at IS NULL OR revoked_at >= created_at",
            name="ck_customer_session_revocation",
        ),
        CheckConstraint(
            "employee_lifecycle_version >= 0",
            name="ck_customer_session_employee_version",
        ),
        CheckConstraint(
            "conversation_lifecycle_version >= 0",
            name="ck_customer_session_conversation_version",
        ),
        Index(
            "ix_customer_session_scope",
            "organization_id",
            "ai_employee_id",
            "conversation_id",
        ),
        Index(
            "ix_customer_session_expiry",
            "expires_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
    )

    ai_employee_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("ai_employees.id", ondelete="CASCADE"),
        nullable=False,
    )

    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )

    token_hash: Mapped[str] = mapped_column(
        String(64),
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
        server_default=func.now(),
    )

    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    revoked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
