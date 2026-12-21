from dataclasses import dataclass
from typing import Optional

from app.core.voice_exceptions import VoiceRequestError

from app.services.voice_activity_detection import (
    SAMPLE_RATE,
    MIN_SPEECH_SAMPLES,
    MAX_AUDIO_SAMPLES,
)

from app.services.voice_providers.language_routing import (
    resolve_explicit_language_route,
)


SHORT_SPEECH_MAX_SAMPLES = SAMPLE_RATE * 3 // 2


@dataclass(frozen=True)
class ConversationLanguageDecision:

    language: Optional[str]

    source: str


def _validate_language(language):

    if language is None:
        return

    resolve_explicit_language_route(language)


def resolve_conversation_language(
    *,
    explicit_language: Optional[str],
    conversation_language: Optional[str],
    speech_samples: int,
) -> ConversationLanguageDecision:

    # The conversation language must originate from
    # an authorized, conversation-scoped service.

    _validate_language(explicit_language)

    _validate_language(conversation_language)

    if (
        type(speech_samples) is not int
        or speech_samples < MIN_SPEECH_SAMPLES
        or speech_samples > MAX_AUDIO_SAMPLES
    ):
        raise VoiceRequestError()

    if explicit_language is not None:

        return ConversationLanguageDecision(
            language=explicit_language,
            source="explicit",
        )

    if (
        conversation_language is not None
        and speech_samples <= SHORT_SPEECH_MAX_SAMPLES
    ):

        return ConversationLanguageDecision(
            language=conversation_language,
            source="conversation",
        )

    return ConversationLanguageDecision(
        language=None,
        source="automatic",
    )
