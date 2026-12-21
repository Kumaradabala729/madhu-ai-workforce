"""Bounded cleanup of expired customer access records."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy import delete, exists, select
from sqlalchemy.orm import Session

from app.models.customer_session import CustomerSession
from app.models.customer_voice_operation import CustomerVoiceOperation
from app.models.customer_language_confirmation import (
    CustomerLanguageConfirmation,
)


RETENTION_GRACE = timedelta(hours=24)
MAX_CLEANUP_BATCH = 100


class CustomerRetentionError(Exception):

    def __init__(self):

        super().__init__("Customer retention cleanup failed.")


@dataclass(frozen=True)
class CustomerRetentionResult:

    deleted_sessions: int
    cutoff: datetime

    deleted_counters: int = 0


def _utc_now() -> datetime:

    return datetime.now(timezone.utc)


def _validate_batch_size(batch_size: int) -> None:

    if (
        type(batch_size) is not int
        or not 1 <= batch_size <= MAX_CLEANUP_BATCH
    ):

        raise CustomerRetentionError()


def _eligible_sessions(now: datetime):

    cutoff = now - RETENTION_GRACE

    active_operation = exists(
        select(CustomerVoiceOperation.id).where(
            CustomerVoiceOperation.customer_session_id
            == CustomerSession.id,
            (
                (CustomerVoiceOperation.expires_at > now)
                | (CustomerVoiceOperation.lease_expires_at > now)
            ),
        )
    )

    active_confirmation = exists(
        select(CustomerLanguageConfirmation.id).where(
            CustomerLanguageConfirmation.customer_session_id
            == CustomerSession.id,
            CustomerLanguageConfirmation.expires_at > now,
        )
    )

    return (
        CustomerSession.expires_at <= cutoff,
        ~active_operation,
        ~active_confirmation,
    )


def cleanup_expired_customer_sessions(
    db: Session,
    *,
    batch_size: int = MAX_CLEANUP_BATCH,
) -> CustomerRetentionResult:

    """Delete expired customer sessions in a bounded transaction.

    Caller owns commit and rollback.
    Conversation history is not targeted.
    """

    _validate_batch_size(batch_size)

    try:

        now = _utc_now()
        cutoff = now - RETENTION_GRACE

        statement = (
            select(CustomerSession.id)
            .where(*_eligible_sessions(now))
            .order_by(
                CustomerSession.expires_at,
                CustomerSession.id,
            )
            .limit(batch_size)
            .with_for_update(
                of=CustomerSession,
                skip_locked=True,
            )
        )

        session_ids = list(
            db.execute(statement).scalars().all()
        )

        if (
            len(session_ids) > batch_size
            or any(
                type(value) is not UUID
                for value in session_ids
            )
            or len(set(session_ids)) != len(session_ids)
        ):

            raise CustomerRetentionError()

        if not session_ids:

            return CustomerRetentionResult(
                deleted_sessions=0,
                cutoff=cutoff,
            )

        deletion = (
            delete(CustomerSession)
            .where(
                CustomerSession.id.in_(session_ids),
                *_eligible_sessions(now),
            )
            .returning(CustomerSession.id)
            .execution_options(
                synchronize_session=False,
            )
        )

        deleted = list(
            db.execute(deletion).scalars().all()
        )

        if (
            any(type(value) is not UUID for value in deleted)
            or len(deleted) != len(set(deleted))
            or not set(deleted).issubset(set(session_ids))
        ):

            raise CustomerRetentionError()

        db.flush()

        return CustomerRetentionResult(
            deleted_sessions=len(deleted),
            cutoff=cutoff,
        )

    except CustomerRetentionError:

        raise

    except Exception:

        raise CustomerRetentionError() from None
