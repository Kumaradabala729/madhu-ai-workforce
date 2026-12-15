"""
Unicode-aware transcription content validation for MADHU.

Rejects transcription output containing no Unicode letters
or numbers.

Supports multilingual and mixed-language speech without
modifying the original transcription.

This validation does not establish speech recognition
accuracy or language correctness.

Transcription content must not be logged or persisted.
"""

import unicodedata

from app.core.voice_exceptions import (
    VoiceNoSpeechError,
    VoiceResponseError,
)


def has_meaningful_speech_text(text: str) -> bool:
    """
    Return whether text contains at least one Unicode
    letter or number.

    Punctuation, whitespace, symbols, invisible characters
    and standalone combining marks do not qualify.

    Supports English, Telugu, Hindi and mixed-language
    transcription.
    """

    if type(text) is not str:

        return False

    return any(
        unicodedata.category(character).startswith(
            ("L", "N")
        )
        for character in text
    )


def validate_meaningful_speech_text(
    text: str,
) -> None:
    """
    Validate transcription content without changing it.

    Raises:
        VoiceResponseError:
            When the transcription has an invalid type.

        VoiceNoSpeechError:
            When no meaningful letters or numbers exist.
    """

    if type(text) is not str:

        raise VoiceResponseError() from None

    if not has_meaningful_speech_text(text):

        raise VoiceNoSpeechError() from None