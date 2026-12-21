"""Persistent customer voice operation records."""

import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    UniqueConstraint,
)

from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class CustomerVoiceOperation(Base):

    __tablename__ = "customer_voice_operations"

    __table_args__ = (

        UniqueConstraint(
            "customer_session_id",
            "idempotency_key_hash",
            name="uq_customer_voice_operation_key",
        ),

        CheckConstraint(
            "idempotency_key_hash ~ '^[0-9a-f]{64}$'",
            name="ck_voice_operation_key_hash",
        ),

        CheckConstraint(
            "request_fingerprint ~ '^[0-9a-f]{64}$'",
            name="ck_voice_operation_fingerprint",
        ),

        CheckConstraint(
            "status IN ('processing', 'completed', 'failed')",
            name="ck_voice_operation_status",
        ),

        CheckConstraint(
            "expires_at > created_at",
            name="ck_voice_operation_expiry",
        ),

        CheckConstraint(
            "lease_expires_at > created_at "
            "AND lease_expires_at <= expires_at",
            name="ck_voice_operation_lease",
        ),

        CheckConstraint(
            "updated_at >= created_at",
            name="ck_voice_operation_updated_at",
        ),

        CheckConstraint(
            "response IS NULL OR "
            "jsonb_typeof(response) = 'object'",
            name="ck_voice_operation_response_object",
        ),

        CheckConstraint(
            "(status = 'processing' "
            "AND response IS NULL "
            "AND completed_at IS NULL) OR "
            "(status = 'completed' "
            "AND response IS NOT NULL "
            "AND completed_at IS NOT NULL) OR "
            "(status = 'failed' "
            "AND response IS NULL "
            "AND completed_at IS NOT NULL)",
            name="ck_voice_operation_state",
        ),

        CheckConstraint(
            "completed_at IS NULL OR "
            "(completed_at >= created_at "
            "AND completed_at <= updated_at "
            "AND completed_at < expires_at)",
            name="ck_voice_operation_completion",
        ),

        Index(
            "ix_voice_operation_expiry",
            "expires_at",
        ),

        Index(
            "ix_voice_operation_status_lease",
            "status",
            "lease_expires_at",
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

    idempotency_key_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    request_fingerprint: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    execution_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    response: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSONB(none_as_null=True),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    lease_expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
