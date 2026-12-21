"""Internal customer session authorization service.

Callers must authorize session issuance and administrative
revocation. Callers own transaction commit and rollback.
"""

import secrets

from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.customer_session import CustomerSession

from app.services.customer_credentials import (
    CUSTOMER_SESSION_TTL,
    CustomerAuthenticationError,
    generate_customer_credential,
    hash_customer_token,
)

from app.services.conversation_language_service import (
    ConversationLanguageError,
    ConversationLanguagePersistenceError,
    get_active_conversation_language,
)

from app.services.conversation_voice_service import (
    require_trusted_language_state,
)


MAX_LIFECYCLE_VERSION = 9223372036854775807


class CustomerSessionPersistenceError(Exception):

    def __init__(self):
        super().__init__("Unable to process customer session.")


@dataclass(frozen=True)
class CustomerSessionIdentity:

    session_id: UUID
    organization_id: UUID
    employee_id: UUID
    conversation_id: UUID
    employee_lifecycle_version: int
    conversation_lifecycle_version: int
    expires_at: datetime


@dataclass(frozen=True)
class IssuedCustomerSession:

    identity: CustomerSessionIdentity
    raw_token: str = field(repr=False)


def _validate_ids(*values):

    if any(type(value) is not UUID for value in values):
        raise CustomerAuthenticationError()


def _utc_now():

    return datetime.now(timezone.utc)


def _validate_timestamp(value):

    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise CustomerAuthenticationError()


def _validate_revision(value):

    if (
        type(value) is not int
        or not 0 <= value <= MAX_LIFECYCLE_VERSION
    ):
        raise CustomerAuthenticationError()


def _scope_filters(
    organization_id,
    employee_id,
    conversation_id,
):

    return (
        CustomerSession.organization_id == organization_id,
        CustomerSession.ai_employee_id == employee_id,
        CustomerSession.conversation_id == conversation_id,
    )


def _read_active_state(
    db,
    *,
    organization_id,
    employee_id,
    conversation_id,
):

    state = get_active_conversation_language(
        db,
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        lock=True,
    )

    require_trusted_language_state(state)

    if state.conversation_id != conversation_id:
        raise CustomerAuthenticationError()

    return state


def _validate_row_scope(
    row,
    *,
    organization_id,
    employee_id,
    conversation_id,
):

    if row is None:
        raise CustomerAuthenticationError()

    _validate_ids(
        row.id,
        row.organization_id,
        row.ai_employee_id,
        row.conversation_id,
    )

    if (
        row.organization_id != organization_id
        or row.ai_employee_id != employee_id
        or row.conversation_id != conversation_id
    ):
        raise CustomerAuthenticationError()


def _identity(row):

    _validate_revision(row.employee_lifecycle_version)
    _validate_revision(row.conversation_lifecycle_version)

    _validate_timestamp(row.created_at)
    _validate_timestamp(row.expires_at)

    if row.expires_at <= row.created_at:
        raise CustomerAuthenticationError()

    return CustomerSessionIdentity(
        session_id=row.id,
        organization_id=row.organization_id,
        employee_id=row.ai_employee_id,
        conversation_id=row.conversation_id,
        employee_lifecycle_version=(
            row.employee_lifecycle_version
        ),
        conversation_lifecycle_version=(
            row.conversation_lifecycle_version
        ),
        expires_at=row.expires_at,
    )


def issue_customer_session(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
) -> IssuedCustomerSession:
    """Issue credentials within an already authorized scope."""

    _validate_ids(
        organization_id,
        employee_id,
        conversation_id,
    )

    try:

        state = _read_active_state(
            db,
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
        )

        credential = generate_customer_credential()

        now = _utc_now()

        row = CustomerSession(
            id=uuid4(),
            organization_id=organization_id,
            ai_employee_id=employee_id,
            conversation_id=conversation_id,
            token_hash=credential.token_hash,
            employee_lifecycle_version=(
                state.employee_lifecycle_version
            ),
            conversation_lifecycle_version=(
                state.conversation_lifecycle_version
            ),
            created_at=now,
            expires_at=now + CUSTOMER_SESSION_TTL,
            revoked_at=None,
        )

        db.add(row)
        db.flush()

        return IssuedCustomerSession(
            identity=_identity(row),
            raw_token=credential.raw_token,
        )

    except CustomerAuthenticationError:
        raise

    except ConversationLanguagePersistenceError:
        raise CustomerSessionPersistenceError() from None

    except ConversationLanguageError:
        raise CustomerAuthenticationError() from None

    except Exception:
        raise CustomerSessionPersistenceError() from None


def authenticate_customer_session(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    token: str,
) -> CustomerSessionIdentity:
    """Authenticate and retain locks until transaction ends."""

    _validate_ids(
        organization_id,
        employee_id,
        conversation_id,
    )

    token_hash = hash_customer_token(token)

    try:

        statement = (
            select(CustomerSession)
            .where(
                *_scope_filters(
                    organization_id,
                    employee_id,
                    conversation_id,
                ),
                CustomerSession.token_hash == token_hash,
            )
            .execution_options(populate_existing=True)
        )

        # Preliminary lookup avoids locking tenant resources
        # for credentials that do not exist.

        candidate = db.execute(
            statement
        ).scalar_one_or_none()

        _validate_row_scope(
            candidate,
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
        )

        candidate_id = candidate.id

        # Global lock order:
        # employee -> conversation -> customer session.

        state = _read_active_state(
            db,
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
        )

        row = db.execute(
            statement.with_for_update()
        ).scalar_one_or_none()

        _validate_row_scope(
            row,
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
        )

        if (
            row.id != candidate_id
            or type(row.token_hash) is not str
            or not secrets.compare_digest(
                row.token_hash,
                token_hash,
            )
        ):
            raise CustomerAuthenticationError()

        identity = _identity(row)

        now = _utc_now()

        if (
            row.revoked_at is not None
            or now < row.created_at
            or now >= row.expires_at
            or identity.employee_lifecycle_version
            != state.employee_lifecycle_version
            or identity.conversation_lifecycle_version
            != state.conversation_lifecycle_version
        ):
            raise CustomerAuthenticationError()

        return identity

    except CustomerAuthenticationError:
        raise

    except ConversationLanguagePersistenceError:
        raise CustomerSessionPersistenceError() from None

    except ConversationLanguageError:
        raise CustomerAuthenticationError() from None

    except Exception:
        raise CustomerSessionPersistenceError() from None


def revoke_customer_session(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    session_id: UUID,
) -> bool:
    """Revoke a session within an authorized tenant scope."""

    _validate_ids(
        organization_id,
        employee_id,
        conversation_id,
        session_id,
    )

    try:

        statement = (
            select(CustomerSession)
            .where(
                *_scope_filters(
                    organization_id,
                    employee_id,
                    conversation_id,
                ),
                CustomerSession.id == session_id,
            )
            .execution_options(populate_existing=True)
            .with_for_update()
        )

        row = db.execute(
            statement
        ).scalar_one_or_none()

        _validate_row_scope(
            row,
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
        )

        if row.id != session_id:
            raise CustomerAuthenticationError()

        _identity(row)

        if row.revoked_at is not None:

            _validate_timestamp(row.revoked_at)

            if row.revoked_at < row.created_at:
                raise CustomerAuthenticationError()

            return False

        row.revoked_at = max(
            _utc_now(),
            row.created_at,
        )

        db.flush()

        return True

    except CustomerAuthenticationError:
        raise

    except Exception:
        raise CustomerSessionPersistenceError() from None
