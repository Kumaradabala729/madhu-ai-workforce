
import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
    text,
)

from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class AIAction(Base):
    """
    Persistent internal AI action execution record.

    Each customer source message can produce at most
    one action record.

    Action records contain internal execution outcomes,
    not confirmation of external business operations.
    """

    __tablename__ = "ai_actions"

    __table_args__ = (

        # ------------------------------------------
        # IDEMPOTENCY CONSTRAINT
        # ------------------------------------------

        UniqueConstraint(
            "source_message_id",
            name="uq_ai_action_source_message",
        ),

        # ------------------------------------------
        # ACTION VALIDATION CONSTRAINTS
        # ------------------------------------------

        CheckConstraint(
            "source IN ('conversation_qualification')",
            name="ck_ai_action_source",
        ),

        CheckConstraint(
            "action_type IN ("
            "'provide_information', "
            "'clarify_requirements', "
            "'nurture_lead', "
            "'schedule_follow_up', "
            "'prioritize_admission', "
            "'recommend_human_assistance', "
            "'no_sales_follow_up'"
            ")",
            name="ck_ai_action_type",
        ),

        CheckConstraint(
            "priority IN ("
            "'low', 'medium', 'high', 'urgent'"
            ")",
            name="ck_ai_action_priority",
        ),

        CheckConstraint(
            "status IN ("
            "'pending', "
            "'completed', "
            "'deferred', "
            "'blocked', "
            "'failed'"
            ")",
            name="ck_ai_action_status",
        ),

        CheckConstraint(
            "qualification_score BETWEEN 0 AND 100",
            name="ck_ai_action_qualification_score",
        ),

        CheckConstraint(
            "("
            "status = 'pending' "
            "AND result IS NULL "
            "AND completed_at IS NULL"
            ") OR ("
            "status IN ("
            "'completed', 'deferred', "
            "'blocked', 'failed'"
            ") "
            "AND result IS NOT NULL "
            "AND completed_at IS NOT NULL"
            ")",
            name="ck_ai_action_completion_state",
        ),

        CheckConstraint(
            "result IS NULL OR "
            "jsonb_typeof(result) = 'object'",
            name="ck_ai_action_result_object",
        ),

        CheckConstraint(
            "updated_at >= created_at",
            name="ck_ai_action_updated_at",
        ),

        CheckConstraint(
            "completed_at IS NULL OR ("
            "completed_at >= created_at "
            "AND completed_at <= updated_at"
            ")",
            name="ck_ai_action_completed_at",
        ),

        # ------------------------------------------
        # QUERY PERFORMANCE INDEXES
        # ------------------------------------------

        Index(
            "ix_ai_action_org_created_id",
            "organization_id",
            "created_at",
            "id",
        ),

        Index(
            "ix_ai_action_org_employee_created",
            "organization_id",
            "ai_employee_id",
            "created_at",
        ),

        Index(
            "ix_ai_action_org_conversation_created",
            "organization_id",
            "conversation_id",
            "created_at",
        ),

        Index(
            "ix_ai_action_org_status_created",
            "organization_id",
            "status",
            "created_at",
        ),
    )

    # ----------------------------------------------
    # PRIMARY IDENTIFIER
    # ----------------------------------------------

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )

    # ----------------------------------------------
    # TENANT AND RESOURCE IDENTIFIERS
    # ----------------------------------------------

    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "organizations.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    ai_employee_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "ai_employees.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "conversations.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    source_message_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey(
            "messages.id",
            ondelete="CASCADE",
        ),
        nullable=False,
    )

    # ----------------------------------------------
    # ACTION CLASSIFICATION
    # ----------------------------------------------

    source: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
        default="conversation_qualification",
        server_default="conversation_qualification",
    )

    action_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    priority: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="pending",
        server_default="pending",
    )

    qualification_score: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    # ----------------------------------------------
    # EXECUTION RESULT
    # ----------------------------------------------

    result: Mapped[Optional[dict[str, Any]]] = (
        mapped_column(
            JSONB(none_as_null=True),
            nullable=True,
        )
    )

    engine_version: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="1.0.0",
        server_default="1.0.0",
    )

    # ----------------------------------------------
    # AUDIT TIMESTAMPS
    # ----------------------------------------------

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    completed_at: Mapped[Optional[datetime]] = (
        mapped_column(
            DateTime(timezone=True),
            nullable=True,
        )
    )
