"""Transactional customer language confirmation."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.customer_language_confirmation import (
    CustomerLanguageConfirmation,
)

from app.services.customer_session_service import (
    authenticate_customer_session,
)

from app.services.conversation_language_service import (
    get_active_conversation_language,
    set_explicit_conversation_language,
)

from app.services.conversation_voice_service import (
    ConversationVoiceResult,
    require_trusted_language_state,
)

from app.services.voice_language_confirmation import (
    build_language_confirmation,
)


CONFIRMATION_TTL = timedelta(minutes=5)


class CustomerConfirmationError(Exception):

    def __init__(self):

        super().__init__(
            "Language confirmation unavailable."
        )


@dataclass(frozen=True)
class IssuedLanguageConfirmation:

    confirmation_id: UUID
    proposed_language: str
    expected_version: int
    message: str
    expires_at: datetime


def _utc_now():

    return datetime.now(timezone.utc)


def _authenticate(
    db,
    *,
    organization_id,
    employee_id,
    conversation_id,
    token,
):

    identity = authenticate_customer_session(
        db,
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        token=token,
    )

    state = require_trusted_language_state(
        get_active_conversation_language(
            db,
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
            lock=True,
        )
    )

    if (
        state.conversation_id != conversation_id
        or identity.organization_id != organization_id
        or identity.employee_id != employee_id
        or identity.conversation_id != conversation_id
        or identity.employee_lifecycle_version
        != state.employee_lifecycle_version
        or identity.conversation_lifecycle_version
        != state.conversation_lifecycle_version
    ):
        raise CustomerConfirmationError()

    return identity, state


def issue_language_confirmation(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    token: str,
    voice_result: ConversationVoiceResult,
) -> IssuedLanguageConfirmation:
    """Issue only from trusted server-side voice processing.

    Caller owns the transaction and must commit before
    delivering the confirmation challenge.
    """

    identity, state = _authenticate(
        db,
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        token=token,
    )

    if type(voice_result) is not ConversationVoiceResult:
        raise CustomerConfirmationError()

    if (
        voice_result.organization_id != organization_id
        or voice_result.employee_id != employee_id
        or voice_result.language_state != state
    ):
        raise CustomerConfirmationError()

    prompt = build_language_confirmation(voice_result)

    if (
        prompt.conversation_id != conversation_id
        or prompt.expected_version != state.language_version
        or prompt.proposed_language not in {"en", "te", "hi"}
        or prompt.proposed_language == state.preferred_language
        or state.language_version >= 2147483647
    ):
        raise CustomerConfirmationError()

    now = _utc_now()

    expires_at = min(
        now + CONFIRMATION_TTL,
        identity.expires_at,
    )

    if expires_at <= now:
        raise CustomerConfirmationError()

    row = CustomerLanguageConfirmation(
        id=uuid4(),
        customer_session_id=identity.session_id,
        proposed_language=prompt.proposed_language,
        expected_language_version=state.language_version,
        employee_lifecycle_version=(
            state.employee_lifecycle_version
        ),
        conversation_lifecycle_version=(
            state.conversation_lifecycle_version
        ),
        created_at=now,
        expires_at=expires_at,
        consumed_at=None,
    )

    db.add(row)
    db.flush()

    return IssuedLanguageConfirmation(
        confirmation_id=row.id,
        proposed_language=row.proposed_language,
        expected_version=row.expected_language_version,
        message=prompt.message,
        expires_at=row.expires_at,
    )


def _lock_valid_confirmation(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    token: str,
    confirmation_id: UUID,
):

    """Authenticate and lock a valid confirmation."""

    if type(confirmation_id) is not UUID:
        raise CustomerConfirmationError()

    identity, state = _authenticate(
        db,
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        token=token,
    )

    statement = (
        select(CustomerLanguageConfirmation)
        .where(
            CustomerLanguageConfirmation.id
            == confirmation_id,
            CustomerLanguageConfirmation.customer_session_id
            == identity.session_id,
        )
        .execution_options(populate_existing=True)
        .with_for_update()
    )

    row = db.execute(statement).scalar_one_or_none()

    if row is None:
        raise CustomerConfirmationError()

    if (
        row.id != confirmation_id
        or row.customer_session_id != identity.session_id
        or row.consumed_at is not None
        or row.proposed_language not in {"en", "te", "hi"}
        or row.proposed_language == state.preferred_language
        or type(row.expected_language_version) is not int
        or row.expected_language_version
        != state.language_version
        or type(row.employee_lifecycle_version) is not int
        or row.employee_lifecycle_version
        != state.employee_lifecycle_version
        or type(row.conversation_lifecycle_version) is not int
        or row.conversation_lifecycle_version
        != state.conversation_lifecycle_version
    ):
        raise CustomerConfirmationError()

    for timestamp in (row.created_at, row.expires_at):

        if (
            type(timestamp) is not datetime
            or timestamp.tzinfo is None
            or timestamp.utcoffset() is None
        ):
            raise CustomerConfirmationError()

    now = _utc_now()

    if (
        not row.created_at <= now < row.expires_at
        or row.expires_at > identity.expires_at
        or row.expires_at - row.created_at > CONFIRMATION_TTL
        or now >= identity.expires_at
        or state.language_version >= 2147483647
    ):
        raise CustomerConfirmationError()

    return identity, state, row


def consume_language_confirmation(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    token: str,
    confirmation_id: UUID,
):
    """Consume and update language in one transaction."""

    identity, state, row = _lock_valid_confirmation(
        db,
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        token=token,
        confirmation_id=confirmation_id,
    )

    updated = set_explicit_conversation_language(
        db,
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        language=row.proposed_language,
        expected_version=row.expected_language_version,
    )

    if (
        updated.conversation_id != conversation_id
        or updated.preferred_language != row.proposed_language
        or updated.language_source != "explicit"
        or updated.language_version != state.language_version + 1
    ):
        raise CustomerConfirmationError()

    consumed_at = _utc_now()

    if (
        not row.created_at <= consumed_at < row.expires_at
        or consumed_at >= identity.expires_at
    ):
        raise CustomerConfirmationError()

    row.consumed_at = consumed_at

    db.flush()

    return updated



@dataclass(frozen=True)
class DeclinedLanguageConfirmation:

    confirmation_id: UUID
    conversation_id: UUID
    declined_at: datetime


def decline_language_confirmation(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    token: str,
    confirmation_id: UUID,
) -> DeclinedLanguageConfirmation:
    """Consume a challenge without changing language.

    Caller owns the transaction.
    """

    identity, state, row = _lock_valid_confirmation(
        db,
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        token=token,
        confirmation_id=confirmation_id,
    )

    declined_at = _utc_now()

    if (
        not row.created_at <= declined_at < row.expires_at
        or declined_at >= identity.expires_at
    ):
        raise CustomerConfirmationError()

    row.consumed_at = declined_at

    db.flush()

    return DeclinedLanguageConfirmation(
        confirmation_id=row.id,
        conversation_id=conversation_id,
        declined_at=declined_at,
    )
