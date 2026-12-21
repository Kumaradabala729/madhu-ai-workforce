"""Atomic PostgreSQL customer voice admission limits."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models.customer_voice_rate_limit import (
    CustomerVoiceRateLimit,
    RATE_SCOPE_PAIRS,
)


WINDOW_SECONDS = 60

DEFAULT_SESSION_LIMIT = 6
DEFAULT_ORGANIZATION_LIMIT = 30

COUNTER_RETENTION = timedelta(hours=24)


class CustomerRateLimitError(Exception):

    def __init__(self, retry_after: int):

        self.retry_after = retry_after

        super().__init__(
            "Customer voice request limit exceeded."
        )


class CustomerRateLimitPersistenceError(Exception):

    def __init__(self):

        super().__init__(
            "Customer voice admission unavailable."
        )


@dataclass(frozen=True)
class CustomerRateLimitAdmission:

    window_start: int
    organization_count: int
    session_count: int


def _validate_limit(value: int) -> None:

    if (
        type(value) is not int
        or not 1 <= value <= 10000
    ):

        raise CustomerRateLimitPersistenceError()


def _database_now(db: Session) -> datetime:

    now = db.execute(
        select(func.clock_timestamp())
    ).scalar_one()

    if (
        not isinstance(now, datetime)
        or now.tzinfo is None
        or now.utcoffset() is None
    ):

        raise CustomerRateLimitPersistenceError()

    return now.astimezone(timezone.utc)


def _increment(
    db: Session,
    *,
    scope: str,
    scope_id: UUID,
    window_start: int,
    expires_at: datetime,
    limit: int,
    retry_after: int,
) -> int:

    model = CustomerVoiceRateLimit

    statement = insert(model).values(
        scope=scope,
        scope_id=scope_id,
        window_start=window_start,
        request_count=1,
        expires_at=expires_at,
    )

    statement = statement.on_conflict_do_update(
        index_elements=[
            model.scope,
            model.scope_id,
            model.window_start,
        ],
        set_={
            "request_count": model.request_count + 1,
        },
        where=model.request_count < limit,
    ).returning(
        model.request_count
    )

    count = db.execute(
        statement
    ).scalar_one_or_none()

    if count is None:

        raise CustomerRateLimitError(retry_after)

    if (
        type(count) is not int
        or not 1 <= count <= limit
    ):

        raise CustomerRateLimitPersistenceError()

    return count


def _admit_customer_request(
    db: Session,
    *,
    organization_id: UUID,
    session_id: UUID,
    session_limit: int = DEFAULT_SESSION_LIMIT,
    organization_limit: int = DEFAULT_ORGANIZATION_LIMIT,
    organization_scope: str = "organization",
    session_scope: str = "session",
) -> CustomerRateLimitAdmission:

    """Internal admission service.

    Requires previously authenticated customer scope.

    Caller must commit on success and roll back on
    every exception. No independent transaction commit.
    """

    if (
        type(organization_id) is not UUID
        or type(session_id) is not UUID
    ):

        raise CustomerRateLimitPersistenceError()

    if (organization_scope, session_scope) not in RATE_SCOPE_PAIRS:
        raise CustomerRateLimitPersistenceError()

    _validate_limit(session_limit)
    _validate_limit(organization_limit)

    try:

        now = _database_now(db)

        epoch = int(now.timestamp())

        if epoch < 0:

            raise CustomerRateLimitPersistenceError()

        window_start = (
            epoch // WINDOW_SECONDS
        ) * WINDOW_SECONDS

        window_end = window_start + WINDOW_SECONDS

        retry_after = max(
            1,
            window_end - epoch,
        )

        expires_at = datetime.fromtimestamp(
            window_end,
            tz=timezone.utc,
        ) + COUNTER_RETENTION

        organization_count = _increment(
            db,
            scope=organization_scope,
            scope_id=organization_id,
            window_start=window_start,
            expires_at=expires_at,
            limit=organization_limit,
            retry_after=retry_after,
        )

        session_count = _increment(
            db,
            scope=session_scope,
            scope_id=session_id,
            window_start=window_start,
            expires_at=expires_at,
            limit=session_limit,
            retry_after=retry_after,
        )

        return CustomerRateLimitAdmission(
            window_start=window_start,
            organization_count=organization_count,
            session_count=session_count,
        )

    except (
        CustomerRateLimitError,
        CustomerRateLimitPersistenceError,
    ):

        raise

    except Exception:

        raise CustomerRateLimitPersistenceError() from None


def admit_customer_voice_request(
    db: Session,
    *,
    organization_id: UUID,
    session_id: UUID,
    session_limit: int = DEFAULT_SESSION_LIMIT,
    organization_limit: int = DEFAULT_ORGANIZATION_LIMIT,
) -> CustomerRateLimitAdmission:

    return _admit_customer_request(
        db,
        organization_id=organization_id,
        session_id=session_id,
        session_limit=session_limit,
        organization_limit=organization_limit,
        organization_scope="organization",
        session_scope="session",
    )


def admit_customer_confirmation_request(
    db: Session,
    *,
    organization_id: UUID,
    session_id: UUID,
    session_limit: int = 10,
    organization_limit: int = 60,
) -> CustomerRateLimitAdmission:

    return _admit_customer_request(
        db,
        organization_id=organization_id,
        session_id=session_id,
        session_limit=session_limit,
        organization_limit=organization_limit,
        organization_scope="confirm_org",
        session_scope="confirm_session",
    )
