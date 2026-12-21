"""Internal trusted voice-to-generation integration."""

from dataclasses import dataclass, field
from typing import Optional
from uuid import UUID

from sqlalchemy.orm import Session

from app.services.conversation_language_service import (
    ConversationLanguageState,
    get_active_conversation_language,
)

from app.services.voice_language_persistence_policy import (
    LanguagePersistenceDecision,
)

from app.schemas.conversation_generation import (
    ConversationGenerationRequest,
    ConversationGenerationResponse,
)

from app.services.conversation_engine import (
    prepare_conversation_generation,
    persist_conversation_generation,
    ConversationConflictError,
    ConversationValidationError,
)

from app.services.conversation_voice_service import (
    ConversationVoiceResult,
    require_actionable_transcription,
    require_pending_automatic_language,
    require_trusted_language_state,
)

from app.services.voice_language_confirmation import (
    LanguageConfirmationPrompt,
    build_language_confirmation,
)


@dataclass(frozen=True)
class VoiceGenerationResult:

    generation: Optional[
        ConversationGenerationResponse
    ] = field(default=None, repr=False)

    confirmation: Optional[
        LanguageConfirmationPrompt
    ] = None


def generate_from_trusted_voice(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    voice_result: ConversationVoiceResult,
    authorize=None,
    validate_response=None,
    allow_pending_automatic_language: bool = False,
) -> VoiceGenerationResult:
    """Process trusted internal voice results.

    Caller must authorize the complete conversation scope.

    Requires a dedicated database session.

    Never expose this function directly to untrusted clients.
    """

    if not all(
        isinstance(value, UUID)
        for value in (
            organization_id,
            employee_id,
            conversation_id,
        )
    ):

        raise ConversationValidationError(
            "Invalid conversation scope"
        )

    if type(voice_result) is not ConversationVoiceResult:

        raise ConversationValidationError(
            "Invalid trusted voice result"
        )

    if (
        type(voice_result.organization_id) is not UUID
        or type(voice_result.employee_id) is not UUID
        or voice_result.organization_id != organization_id
        or voice_result.employee_id != employee_id
    ):

        raise ConversationValidationError(
            "Voice tenant scope mismatch"
        )

    if (
        type(voice_result.language_state)
        is not ConversationLanguageState
        or type(voice_result.language_decision)
        is not LanguagePersistenceDecision
    ):

        raise ConversationValidationError(
            "Invalid voice result state"
        )

    if (
        voice_result.language_state.conversation_id
        != conversation_id
    ):

        raise ConversationValidationError(
            "Voice conversation mismatch"
        )

    require_trusted_language_state(
        voice_result.language_state
    )

    if validate_response is not None:

        if not callable(validate_response):
            raise ConversationValidationError(
                "Invalid response validation callback"
            )

        if voice_result.confirmation_required:
            raise ConversationValidationError(
                "Customer language confirmation required"
            )

    if authorize is not None:

        if not callable(authorize):
            raise ConversationValidationError(
                "Invalid generation authorization"
            )

        if voice_result.confirmation_required:
            raise ConversationValidationError(
                "Customer language confirmation required"
            )

    if voice_result.confirmation_required:

        prompt = build_language_confirmation(
            voice_result
        )

        try:

            current = get_active_conversation_language(
                db,
                organization_id=organization_id,
                employee_id=employee_id,
                conversation_id=conversation_id,
                lock=True,
            )

            require_trusted_language_state(current)

            if current != voice_result.language_state:

                raise ConversationConflictError(
                    "Language confirmation state has changed"
                )

        finally:

            db.rollback()

        return VoiceGenerationResult(
            confirmation=prompt
        )

    if type(allow_pending_automatic_language) is not bool:

        raise ConversationValidationError(
            "Invalid pending language authorization"
        )

    if allow_pending_automatic_language:

        if (
            not callable(authorize)
            or not callable(validate_response)
        ):

            raise ConversationValidationError(
                "Pending language requires transaction authorization"
            )

        transcription = require_pending_automatic_language(
            voice_result
        )

    else:

        transcription = require_actionable_transcription(
            voice_result
        )

    try:

        request = ConversationGenerationRequest(
            content=transcription.text,
            include_knowledge=True,
        )

    except ValueError:

        raise ConversationValidationError(
            "Invalid voice generation content"
        ) from None

    try:

        if authorize is not None:

            # Authenticate before invoking the LLM.
            authorize(db)

            # Release authentication locks before inference.
            db.rollback()

        prepared = prepare_conversation_generation(
            db,
            organization_id,
            employee_id,
            conversation_id,
            request,
            enable_context_resolution=True,
            expected_language_version=(
                voice_result.language_state.language_version
            ),
            expected_employee_lifecycle_version=(
                voice_result.language_state.employee_lifecycle_version
            ),
            expected_conversation_lifecycle_version=(
                voice_result.language_state.conversation_lifecycle_version
            ),
        )

        if (
            prepared.organization_id != organization_id
            or prepared.employee_id != employee_id
            or prepared.conversation_id != conversation_id
            or prepared.user_content != request.content
            or prepared.expected_language_version
            != voice_result.language_state.language_version
            or type(prepared.expected_employee_lifecycle_version)
            is not int
            or prepared.expected_employee_lifecycle_version
            != voice_result.language_state.employee_lifecycle_version
            or type(prepared.expected_conversation_lifecycle_version)
            is not int
            or prepared.expected_conversation_lifecycle_version
            != voice_result.language_state.conversation_lifecycle_version
        ):

            raise ConversationConflictError(
                "Prepared voice generation mismatch"
            )

    finally:

        # Release the preparation transaction before
        # acquiring persistence locks.

        db.rollback()

    persistence_options = {}

    if authorize is not None:
        persistence_options["authorize"] = authorize

    if validate_response is not None:
        persistence_options["validate_response"] = (
            validate_response
        )

    generation = persist_conversation_generation(
        db,
        prepared,
        **persistence_options,
    )

    return VoiceGenerationResult(
        generation=generation
    )
