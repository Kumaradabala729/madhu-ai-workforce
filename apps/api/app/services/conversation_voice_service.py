"""Internal conversation-aware voice orchestration."""

from dataclasses import dataclass, field, replace
from typing import Callable, Optional
from uuid import UUID

from pydantic import ValidationError

from app.db.session import SessionLocal
from app.schemas.voice import STTRequest, STTResponse

from app.services.transcription_service import (
    TranscriptionService,
)

from app.services.conversation_language_service import (
    ConversationLanguageState,
    ConversationLanguageError,
    ConversationLanguageValidationError,
    ConversationLanguageConflictError,
    ConversationLanguageConfirmationRequiredError,
    ConversationLanguagePersistenceError,
    get_active_conversation_language,
    set_automatic_conversation_language,
)

from app.services.voice_language_persistence_policy import (
    LanguagePersistenceDecision,
    resolve_language_persistence,
)


@dataclass(frozen=True)
class ConversationVoiceResult:

    transcription: STTResponse = field(repr=False)

    language_state: ConversationLanguageState

    language_decision: LanguagePersistenceDecision

    organization_id: Optional[UUID] = None

    employee_id: Optional[UUID] = None

    automatic_language_pending: bool = False

    @property
    def confirmation_required(self) -> bool:

        return self.language_decision.action == "confirm"


from app.services.voice_providers.conversation_language_policy import (
    SHORT_SPEECH_MAX_SAMPLES,
)


def require_trusted_language_state(state):
    """Validate internal language and lifecycle state."""

    from datetime import datetime

    require_lifecycle_snapshot(state)

    if type(state.conversation_id) is not UUID:

        raise ConversationLanguageValidationError(
            "Invalid conversation identity"
        )

    version = state.language_version

    if (
        type(version) is not int
        or not 0 <= version <= 2147483647
    ):

        raise ConversationLanguageValidationError(
            "Invalid language version"
        )

    if version == 0:

        if any(
            value is not None
            for value in (
                state.preferred_language,
                state.language_source,
                state.language_updated_at,
            )
        ):

            raise ConversationLanguageValidationError(
                "Invalid initial language state"
            )

        return state

    timestamp = state.language_updated_at

    if (
        type(state.preferred_language) is not str
        or state.preferred_language not in ("en", "te", "hi")
        or type(state.language_source) is not str
        or state.language_source not in ("explicit", "automatic")
        or not isinstance(timestamp, datetime)
        or timestamp.tzinfo is None
        or timestamp.utcoffset() is None
    ):

        raise ConversationLanguageValidationError(
            "Invalid persisted language state"
        )

    return state


def require_actionable_transcription(
    result: ConversationVoiceResult,
) -> STTResponse:
    """Internal gate before downstream business processing.

    Only accepts trusted orchestration results.
    Does not replace caller authorization or fresh
    conversation-state validation.
    """

    if type(result) is not ConversationVoiceResult:

        raise ConversationLanguageValidationError(
            "Invalid conversation voice result"
        )

    if type(result.language_decision) is not LanguagePersistenceDecision:

        raise ConversationLanguageValidationError(
            "Invalid language decision"
        )

    if type(result.language_state) is not ConversationLanguageState:

        raise ConversationLanguageValidationError(
            "Invalid conversation language state"
        )

    require_trusted_language_state(
        result.language_state
    )

    if result.automatic_language_pending is not False:

        raise ConversationLanguageValidationError(
            "Automatic language persistence is pending"
        )

    action = result.language_decision.action

    if action == "confirm":

        raise ConversationLanguageConfirmationRequiredError(
            "Language confirmation required"
        )

    if action not in ("preserve", "persist"):

        raise ConversationLanguageValidationError(
            "Invalid language decision"
        )

    try:

        response = STTResponse.model_validate(
            result.transcription
        )

    except ValidationError:

        raise ConversationLanguageValidationError(
            "Invalid transcription result"
        ) from None

    if (
        response.language != result.language_decision.language
        or response.language != result.language_state.preferred_language
        or type(result.language_state.language_version) is not int
        or result.language_state.language_version <= 0
    ):

        raise ConversationLanguageValidationError(
            "Inconsistent conversation language"
        )

    if action == "persist" and (
        response.language_source != "automatic"
        or result.language_state.language_source != "automatic"
        or result.language_state.language_version != 1
        or type(response.speech_samples) is not int
        or response.speech_samples <= SHORT_SPEECH_MAX_SAMPLES
    ):

        raise ConversationLanguageValidationError(
            "Invalid automatic persistence result"
        )

    if (
        response.language_source == "conversation"
        and result.language_state.language_source != "explicit"
    ):

        raise ConversationLanguageValidationError(
            "Unconfirmed conversation language"
        )

    decision = resolve_language_persistence(
        existing_language=result.language_state.preferred_language,
        response=response,
    )

    if decision.action != "preserve":

        raise ConversationLanguageValidationError(
            "Transcription requires language review"
        )

    return response


def require_lifecycle_snapshot(state):

    if type(state) is not ConversationLanguageState:

        raise ConversationLanguageValidationError(
            "Invalid lifecycle snapshot"
        )

    for version in (
        state.employee_lifecycle_version,
        state.conversation_lifecycle_version,
    ):

        if (
            type(version) is not int
            or not 0 <= version <= 9223372036854775807
        ):

            raise ConversationLanguageValidationError(
                "Invalid lifecycle revision"
            )

    return state


from app.services.customer_credentials import CustomerAuthenticationError


class ConversationVoiceService:
    """Orchestrate voice within an already authorized scope.

    Session factories and transcription services are trusted
    application dependencies, never public request parameters.
    """

    def __init__(
        self,
        *,
        transcription_service: Optional[
            TranscriptionService
        ] = None,
        session_factory: Optional[Callable] = None,
    ):

        if (
            transcription_service is not None
            and not isinstance(
                transcription_service,
                TranscriptionService,
            )
        ):

            raise ConversationLanguageValidationError(
                "Invalid transcription service"
            )

        if (
            session_factory is not None
            and not callable(session_factory)
        ):

            raise ConversationLanguageValidationError(
                "Invalid session factory"
            )

        self._transcription = (
            transcription_service
            if transcription_service is not None
            else TranscriptionService()
        )

        self._session_factory = (
            session_factory
            if session_factory is not None
            else SessionLocal
        )

    def _read_language(self, scope):

        try:

            with self._session_factory() as db:

                return get_active_conversation_language(
                    db,
                    **scope,
                )

        except ConversationLanguageError:
            raise

        except Exception:

            raise ConversationLanguagePersistenceError(
                "Unable to read conversation language"
            ) from None

    def _finalize_language(
        self,
        *,
        scope,
        initial,
        decision,
        authorize=None,
        defer_automatic_language: bool = False,
    ):

        try:

            with self._session_factory() as db:

                with db.begin():

                    if authorize is not None:
                        authorize(db)

                    current = (
                        get_active_conversation_language(
                            db,
                            **scope,
                            lock=True,
                        )
                    )

                    require_lifecycle_snapshot(current)

                    if (
                        current.employee_lifecycle_version
                        != initial.employee_lifecycle_version
                        or current.conversation_lifecycle_version
                        != initial.conversation_lifecycle_version
                    ):

                        raise ConversationLanguageConflictError(
                            "Voice execution lifecycle has changed"
                        )

                    if current != initial:

                        raise ConversationLanguageConflictError(
                            "Conversation language has changed"
                        )

                    if (
                        decision.action == "persist"
                        and defer_automatic_language
                    ):

                        return current

                    if decision.action == "persist":

                        current = (
                            set_automatic_conversation_language(
                                db,
                                **scope,
                                language=decision.language,
                                expected_version=(
                                    initial.language_version
                                ),
                            )
                        )

                        current = replace(
                            current,
                            employee_lifecycle_version=(
                                initial.employee_lifecycle_version
                            ),
                            conversation_lifecycle_version=(
                                initial.conversation_lifecycle_version
                            ),
                        )

                    elif decision.action not in {
                        "preserve",
                        "confirm",
                    }:

                        raise ConversationLanguageValidationError(
                            "Invalid language decision"
                        )

                return current

        except (
            ConversationLanguageError,
            CustomerAuthenticationError,
        ):
            raise

        except Exception:

            raise ConversationLanguagePersistenceError(
                "Unable to finalize conversation language"
            ) from None

    def transcribe(
        self,
        *,
        organization_id: UUID,
        employee_id: UUID,
        conversation_id: UUID,
        request: STTRequest,
        authorize: Optional[Callable] = None,
        defer_automatic_language: bool = False,
    ) -> ConversationVoiceResult:

        scope = {
            "organization_id": organization_id,
            "employee_id": employee_id,
            "conversation_id": conversation_id,
        }

        if any(
            not isinstance(value, UUID)
            for value in scope.values()
        ):

            raise ConversationLanguageValidationError(
                "Invalid conversation scope"
            )

        if (
            type(defer_automatic_language) is not bool
            or (
                defer_automatic_language
                and not callable(authorize)
            )
        ):

            raise ConversationLanguageValidationError(
                "Invalid deferred language persistence"
            )

        if not isinstance(request, STTRequest):

            raise ConversationLanguageValidationError(
                "Invalid transcription request"
            )

        try:

            request = STTRequest.model_validate(request)

        except ValidationError:

            raise ConversationLanguageValidationError(
                "Invalid transcription request"
            ) from None

        if request.conversation_language is not None:

            raise ConversationLanguageValidationError(
                "External conversation language is forbidden"
            )

        if authorize is not None:

            if not callable(authorize):
                raise ConversationLanguageValidationError(
                    "Invalid voice authorization dependency"
                )

            with self._session_factory() as db:

                with db.begin():

                    authorize(db)

                    initial = require_trusted_language_state(
                        get_active_conversation_language(
                            db,
                            **scope,
                            lock=True,
                        )
                    )

        else:

            initial = require_lifecycle_snapshot(
                self._read_language(scope)
            )

        trusted_request = STTRequest(
            audio_data=request.audio_data,
            audio_format=request.audio_format,
            language=request.language,
            conversation_language=(
                initial.preferred_language
                if initial.language_source == "explicit"
                else None
            ),
            include_timestamps=request.include_timestamps,
        )

        # No database session is held during native inference.
        response = self._transcription.transcribe(
            trusted_request
        )

        decision = resolve_language_persistence(
            existing_language=initial.preferred_language,
            response=response,
        )

        finalize_options = {}

        if defer_automatic_language:
            finalize_options["defer_automatic_language"] = True

        final_state = self._finalize_language(
            scope=scope,
            initial=initial,
            decision=decision,
            authorize=authorize,
            **finalize_options,
        )

        return ConversationVoiceResult(
            transcription=response,
            language_state=final_state,
            language_decision=decision,
            organization_id=organization_id,
            employee_id=employee_id,
            automatic_language_pending=(
                defer_automatic_language
                and decision.action == "persist"
            ),
        )

def require_pending_automatic_language(
    result: ConversationVoiceResult,
) -> STTResponse:

    """Validate a deferred automatic language decision."""

    if (
        type(result) is not ConversationVoiceResult
        or result.automatic_language_pending is not True
        or type(result.language_decision)
        is not LanguagePersistenceDecision
        or type(result.organization_id) is not UUID
        or type(result.employee_id) is not UUID
    ):

        raise ConversationLanguageValidationError(
            "Invalid pending automatic language"
        )

    state = require_trusted_language_state(
        result.language_state
    )

    if (
        state.language_version != 0
        or state.preferred_language is not None
        or result.language_decision.action != "persist"
    ):

        raise ConversationLanguageValidationError(
            "Invalid initial automatic language state"
        )

    try:

        response = STTResponse.model_validate(
            result.transcription
        )

    except ValidationError:

        raise ConversationLanguageValidationError(
            "Invalid pending transcription"
        ) from None

    decision = resolve_language_persistence(
        existing_language=None,
        response=response,
    )

    if (
        decision != result.language_decision
        or decision.action != "persist"
        or response.language != decision.language
        or response.language_source != "automatic"
        or type(response.speech_samples) is not int
        or response.speech_samples <= SHORT_SPEECH_MAX_SAMPLES
    ):

        raise ConversationLanguageValidationError(
            "Invalid pending language decision"
        )

    return response
