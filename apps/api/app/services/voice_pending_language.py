"""Transaction-bound automatic voice language persistence."""

from uuid import UUID

from sqlalchemy.orm import Session

from app.services.conversation_voice_service import (
    ConversationVoiceResult,
    require_pending_automatic_language,
    require_trusted_language_state,
)

from app.services.conversation_language_service import (
    ConversationLanguageState,
    ConversationLanguageConflictError,
    ConversationLanguageValidationError,
    get_active_conversation_language,
    set_automatic_conversation_language,
)


def persist_pending_automatic_language(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    result: ConversationVoiceResult,
) -> ConversationLanguageState:

    """Persist a pending language inside the caller transaction.

    Never commits or rolls back independently.
    """

    if any(
        type(value) is not UUID
        for value in (
            organization_id,
            employee_id,
            conversation_id,
        )
    ):

        raise ConversationLanguageValidationError(
            "Invalid pending language scope"
        )

    response = require_pending_automatic_language(result)

    initial = require_trusted_language_state(
        result.language_state
    )

    if (
        result.organization_id != organization_id
        or result.employee_id != employee_id
        or initial.conversation_id != conversation_id
    ):

        raise ConversationLanguageValidationError(
            "Pending language scope mismatch"
        )

    scope = {
        "organization_id": organization_id,
        "employee_id": employee_id,
        "conversation_id": conversation_id,
    }

    current = get_active_conversation_language(
        db,
        **scope,
        lock=True,
    )

    require_trusted_language_state(current)

    if current != initial:

        raise ConversationLanguageConflictError(
            "Pending language state has changed"
        )

    updated = set_automatic_conversation_language(
        db,
        **scope,
        language=response.language,
        expected_version=initial.language_version,
    )

    if (
        type(updated) is not ConversationLanguageState
        or updated.conversation_id != conversation_id
        or updated.preferred_language != response.language
        or updated.language_source != "automatic"
        or updated.language_version != initial.language_version + 1
    ):

        raise ConversationLanguageConflictError(
            "Pending language persistence mismatch"
        )

    verified = get_active_conversation_language(
        db,
        **scope,
        lock=True,
    )

    require_trusted_language_state(verified)

    if (
        verified.conversation_id != conversation_id
        or verified.preferred_language != response.language
        or verified.language_source != "automatic"
        or verified.language_version != updated.language_version
        or verified.language_updated_at != updated.language_updated_at
        or verified.employee_lifecycle_version
        != initial.employee_lifecycle_version
        or verified.conversation_lifecycle_version
        != initial.conversation_lifecycle_version
    ):

        raise ConversationLanguageConflictError(
            "Pending language verification failed"
        )

    return verified
