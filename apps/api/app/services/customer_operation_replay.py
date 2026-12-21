"""Database-backed customer operation replay validation."""

from datetime import datetime, timezone

from sqlalchemy import select

from app.models.message import Message

from app.models.customer_language_confirmation import (
    CustomerLanguageConfirmation,
)

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)

from app.schemas.customer_language_confirmation import (
    CustomerConfirmationIssuedResponse,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services.conversation_language_service import (
    get_active_conversation_language,
)

from app.services.conversation_voice_service import (
    require_trusted_language_state,
)

from app.services.customer_language_confirmation import (
    CONFIRMATION_TTL,
)


class CustomerReplayValidationError(Exception):

    def __init__(self):
        super().__init__("Stored customer response unavailable.")


def _utc_now():

    return datetime.now(timezone.utc)


def _validate_timestamp(value):

    if (
        type(value) is not datetime
        or value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise CustomerReplayValidationError()


def _validate_message(
    db,
    *,
    identity,
    payload,
    completed_at,
):

    statement = (
        select(Message)
        .where(
            Message.id == payload.message_id,
            Message.conversation_id
            == identity.conversation_id,
        )
        .execution_options(populate_existing=True)
        .with_for_update()
    )

    row = db.execute(
        statement
    ).scalar_one_or_none()

    if row is None:
        raise CustomerReplayValidationError()

    _validate_timestamp(row.created_at)

    if (
        row.id != payload.message_id
        or row.conversation_id != identity.conversation_id
        or row.role != "assistant"
        or row.content != payload.message
        or row.created_at != payload.created_at
        or row.created_at > completed_at
    ):
        raise CustomerReplayValidationError()


def _validate_confirmation(
    db,
    *,
    identity,
    payload,
    completed_at,
):

    state = require_trusted_language_state(
        get_active_conversation_language(
            db,
            organization_id=identity.organization_id,
            employee_id=identity.employee_id,
            conversation_id=identity.conversation_id,
            lock=True,
        )
    )

    if (
        state.conversation_id != identity.conversation_id
        or state.employee_lifecycle_version
        != identity.employee_lifecycle_version
        or state.conversation_lifecycle_version
        != identity.conversation_lifecycle_version
        or state.language_version != payload.expected_version
        or state.preferred_language == payload.proposed_language
        or state.language_version >= 2147483647
    ):
        raise CustomerReplayValidationError()

    statement = (
        select(CustomerLanguageConfirmation)
        .where(
            CustomerLanguageConfirmation.id
            == payload.confirmation_id,
            CustomerLanguageConfirmation.customer_session_id
            == identity.session_id,
        )
        .execution_options(populate_existing=True)
        .with_for_update()
    )

    row = db.execute(
        statement
    ).scalar_one_or_none()

    if row is None:
        raise CustomerReplayValidationError()

    _validate_timestamp(row.created_at)
    _validate_timestamp(row.expires_at)

    now = _utc_now()

    if (
        row.id != payload.confirmation_id
        or row.customer_session_id != identity.session_id
        or row.consumed_at is not None
        or row.proposed_language != payload.proposed_language
        or type(row.expected_language_version) is not int
        or row.expected_language_version
        != payload.expected_version
        or type(row.employee_lifecycle_version) is not int
        or row.employee_lifecycle_version
        != identity.employee_lifecycle_version
        or type(row.conversation_lifecycle_version) is not int
        or row.conversation_lifecycle_version
        != identity.conversation_lifecycle_version
        or row.expires_at != payload.expires_at
        or not row.created_at <= completed_at <= now
        or not now < row.expires_at <= identity.expires_at
        or row.expires_at - row.created_at > CONFIRMATION_TTL
    ):
        raise CustomerReplayValidationError()


def validate_replay_record(
    db,
    *,
    identity: CustomerSessionIdentity,
    payload,
    completed_at: datetime,
):

    """Caller must already hold authenticated parent locks."""

    try:

        if type(identity) is not CustomerSessionIdentity:
            raise CustomerReplayValidationError()

        _validate_timestamp(completed_at)
        _validate_timestamp(identity.expires_at)

        if not completed_at <= _utc_now() < identity.expires_at:
            raise CustomerReplayValidationError()

        if type(payload) is CustomerVoiceGeneratedResponse:

            _validate_message(
                db,
                identity=identity,
                payload=payload,
                completed_at=completed_at,
            )

        elif type(payload) is CustomerConfirmationIssuedResponse:

            _validate_confirmation(
                db,
                identity=identity,
                payload=payload,
                completed_at=completed_at,
            )

        else:

            raise CustomerReplayValidationError()

        if _utc_now() >= identity.expires_at:
            raise CustomerReplayValidationError()

    except Exception:
        raise CustomerReplayValidationError() from None
