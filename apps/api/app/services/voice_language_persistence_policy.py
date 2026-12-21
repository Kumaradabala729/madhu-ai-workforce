"""Language persistence decisions for validated STT results."""

from dataclasses import dataclass
from typing import Literal, Optional

from pydantic import ValidationError

from app.schemas.voice import STTResponse

from app.services.voice_providers.language_detection_policy import (
    MIN_LANGUAGE_CONFIDENCE,
)

from app.services.conversation_language_service import (
    ConversationLanguageValidationError,
)

from app.services.voice_providers.conversation_language_policy import (
    SHORT_SPEECH_MAX_SAMPLES,
)


@dataclass(frozen=True)
class LanguagePersistenceDecision:

    action: Literal[
        "preserve",
        "persist",
        "confirm",
    ]

    language: str


def resolve_language_persistence(
    *,
    existing_language: Optional[str],
    response: STTResponse,
) -> LanguagePersistenceDecision:
    """Evaluate an already trusted transcription result.

    This policy does not authenticate the caller or
    independently establish transcription provenance.
    """

    if existing_language is not None and (
        type(existing_language) is not str
        or existing_language not in {"en", "te", "hi"}
    ):

        raise ConversationLanguageValidationError(
            "Invalid existing language"
        )

    if not isinstance(response, STTResponse):

        raise ConversationLanguageValidationError(
            "Invalid transcription result"
        )

    try:

        response = STTResponse.model_validate(response)

    except ValidationError:

        raise ConversationLanguageValidationError(
            "Invalid transcription result"
        ) from None

    if (
        response.provider != "multilingual"
        or response.model != "multilingual-v1"
    ):

        raise ConversationLanguageValidationError(
            "Multilingual transcription required"
        )

    source = response.language_source
    probability = response.language_probability
    language = response.language
    speech_samples = response.speech_samples

    if (
        type(speech_samples) is not int
        or speech_samples < 4000
        or speech_samples > response.audio_metadata.frame_count
        or response.audio_metadata.sample_rate != 16000
    ):

        raise ConversationLanguageValidationError(
            "Invalid speech measurement"
        )

    if source == "conversation":

        if (
            existing_language != language
            or probability is not None
            or speech_samples > SHORT_SPEECH_MAX_SAMPLES
        ):

            raise ConversationLanguageValidationError(
                "Invalid conversation language result"
            )

        return LanguagePersistenceDecision(
            action="preserve",
            language=language,
        )

    if source == "explicit":

        if probability is not None:

            raise ConversationLanguageValidationError(
                "Invalid explicit language result"
            )

        return LanguagePersistenceDecision(
            action=(
                "confirm"
                if existing_language != language
                else "preserve"
            ),
            language=language,
        )

    if source != "automatic":

        raise ConversationLanguageValidationError(
            "Missing language provenance"
        )

    if (
        probability is None
        or probability < MIN_LANGUAGE_CONFIDENCE
    ):

        raise ConversationLanguageValidationError(
            "Insufficient language confidence"
        )

    if existing_language == language:

        return LanguagePersistenceDecision(
            action="preserve",
            language=language,
        )

    if (
        existing_language is not None
        or speech_samples <= SHORT_SPEECH_MAX_SAMPLES
    ):

        return LanguagePersistenceDecision(
            action="confirm",
            language=language,
        )

    return LanguagePersistenceDecision(
        action="persist",
        language=language,
    )
