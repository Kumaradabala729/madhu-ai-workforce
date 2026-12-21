"""Deterministic language confirmation messages."""

from dataclasses import dataclass
from uuid import UUID

from app.services.conversation_voice_service import (
    ConversationVoiceResult,
    require_trusted_language_state,
)

from app.services.conversation_language_service import (
    ConversationLanguageValidationError,
    ConversationLanguageState,
)

from app.services.voice_language_persistence_policy import (
    LanguagePersistenceDecision,
    resolve_language_persistence,
)


MESSAGES = {
    "en": "Would you like to continue in English?",
    "te": "\u0c2e\u0c40\u0c30\u0c41 \u0c24\u0c46\u0c32\u0c41\u0c17\u0c41\u0c32\u0c4b \u0c15\u0c4a\u0c28\u0c38\u0c3e\u0c17\u0c3e\u0c32\u0c28\u0c41\u0c15\u0c41\u0c02\u0c1f\u0c41\u0c28\u0c4d\u0c28\u0c3e\u0c30\u0c3e?",
    "hi": "\u0915\u094d\u092f\u093e \u0906\u092a \u0939\u093f\u0902\u0926\u0940 \u092e\u0947\u0902 \u092c\u093e\u0924\u091a\u0940\u0924 \u091c\u093e\u0930\u0940 \u0930\u0916\u0928\u093e \u091a\u093e\u0939\u0924\u0947 \u0939\u0948\u0902?",
}


@dataclass(frozen=True)
class LanguageConfirmationPrompt:

    conversation_id: UUID

    proposed_language: str

    expected_version: int

    message: str


def build_language_confirmation(
    result: ConversationVoiceResult,
) -> LanguageConfirmationPrompt:
    """Build a prompt from a trusted orchestration result.

    This is a display object, not an authorization token.
    It must never independently authorize a database update.
    """

    if type(result) is not ConversationVoiceResult:

        raise ConversationLanguageValidationError(
            "Invalid voice result"
        )

    if (
        type(result.language_decision)
        is not LanguagePersistenceDecision
        or type(result.language_state)
        is not ConversationLanguageState
    ):

        raise ConversationLanguageValidationError(
            "Invalid confirmation state"
        )

    state = require_trusted_language_state(
        result.language_state
    )

    decision = resolve_language_persistence(
        existing_language=state.preferred_language,
        response=result.transcription,
    )

    if (
        decision.action != "confirm"
        or decision != result.language_decision
    ):

        raise ConversationLanguageValidationError(
            "Language confirmation is not required"
        )

    if (
        not isinstance(state.conversation_id, UUID)
        or type(state.language_version) is not int
        or not 0 <= state.language_version <= 2147483647
    ):

        raise ConversationLanguageValidationError(
            "Invalid confirmation version"
        )

    language = decision.language

    return LanguageConfirmationPrompt(
        conversation_id=state.conversation_id,
        proposed_language=language,
        expected_version=state.language_version,
        message=MESSAGES[language],
    )
