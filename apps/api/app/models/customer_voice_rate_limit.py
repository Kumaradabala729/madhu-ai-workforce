"""Persistent customer voice admission counters."""

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    DateTime,
    Index,
    Integer,
    String,
)

from sqlalchemy.dialects.postgresql import UUID

from app.db.base import Base


RATE_SCOPE_PAIRS = (
    ("organization", "session"),
    ("confirm_org", "confirm_session"),
)
RATE_SCOPES = frozenset(scope for pair in RATE_SCOPE_PAIRS for scope in pair)


class CustomerVoiceRateLimit(Base):

    __tablename__ = "customer_voice_rate_limits"

    __table_args__ = (
        CheckConstraint(
            "scope IN ('organization', 'session', 'confirm_org', 'confirm_session')",
            name="ck_customer_voice_rate_scope",
        ),
        CheckConstraint(
            "window_start >= 0",
            name="ck_customer_voice_rate_window",
        ),
        CheckConstraint(
            "request_count > 0",
            name="ck_customer_voice_rate_count",
        ),
        Index(
            "ix_customer_voice_rate_expiry",
            "expires_at",
        ),
    )

    scope = Column(
        String(20),
        primary_key=True,
    )

    scope_id = Column(
        UUID(as_uuid=True),
        primary_key=True,
    )

    window_start = Column(
        BigInteger,
        primary_key=True,
    )

    request_count = Column(
        Integer,
        nullable=False,
    )

    expires_at = Column(
        DateTime(timezone=True),
        nullable=False,
    )
