"""
Deterministic transcription quality assessment for MADHU.

Detects excessive repetition and unexpected writing scripts.

Quality assessment does not establish semantic accuracy.
Original transcription content is never modified or logged.
"""

import re
import unicodedata

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

from app.services.voice_text_validation import (
    validate_meaningful_speech_text,
)

from app.core.voice_exceptions import VoiceResponseError
from app.schemas.voice import MAX_TRANSCRIPTION_LENGTH


QualityStatus = Literal[
    "accepted",
    "review_required",
    "rejected",
]

SUPPORTED_LANGUAGES = frozenset({
    "en",
    "te",
    "hi",
})

MIN_CHARACTER_REPETITIONS = 12
MIN_WORD_REPETITIONS = 6
MIN_PHRASE_REPETITIONS = 4
MAX_CHARACTER_PATTERN = 8
MAX_PHRASE_WORDS = 12
MIN_SCRIPT_LETTERS = 8
MIN_FOREIGN_SCRIPT_LETTERS = 3
MIN_NUMERIC_PATTERN_LENGTH = 24
MIN_NUMERIC_REPETITIONS = 6


@dataclass(frozen=True)
class VoiceQualityAssessment:

    status: QualityStatus
    reasons: Tuple[str, ...]

    @property
    def accepted(self) -> bool:
        return self.status == "accepted"


def _normalize(text: str) -> str:

    return unicodedata.normalize(
        "NFC",
        text,
    ).casefold()


def _extract_words(text: str) -> list:

    normalized = _normalize(text)

    cleaned = "".join(
        character
        if unicodedata.category(character).startswith(
            ("L", "M", "N")
        )
        else " "
        for character in normalized
    )

    return cleaned.split()


def _has_repeated_pattern(
    sequence,
    pattern_size: int,
    minimum_repetitions: int,
) -> bool:

    required_length = (
        pattern_size * minimum_repetitions
    )

    if len(sequence) < required_length:
        return False

    for start in range(
        len(sequence) - required_length + 1
    ):

        pattern = sequence[
            start:start + pattern_size
        ]

        candidate = sequence[
            start:start + required_length
        ]

        if candidate == pattern * minimum_repetitions:
            return True

    return False


def _has_character_repetition(text: str) -> bool:

    compact = "".join(
        character
        for character in _normalize(text)
        if unicodedata.category(character).startswith(
            ("L", "M")
        )
    )

    for pattern_size in range(
        1,
        MAX_CHARACTER_PATTERN + 1,
    ):

        if _has_repeated_pattern(
            compact,
            pattern_size,
            MIN_CHARACTER_REPETITIONS,
        ):
            return True

    return False


def _has_word_repetition(words: list) -> bool:

    return _has_repeated_pattern(
        words,
        1,
        MIN_WORD_REPETITIONS,
    )


def _has_phrase_repetition(words: list) -> bool:

    for pattern_size in range(
        2,
        MAX_PHRASE_WORDS + 1,
    ):

        if _has_repeated_pattern(
            words,
            pattern_size,
            MIN_PHRASE_REPETITIONS,
        ):
            return True

    return False


def _count_scripts(text: str) -> dict:

    counts = {
        "latin": 0,
        "telugu": 0,
        "devanagari": 0,
        "other": 0,
    }

    for character in _normalize(text):

        if not unicodedata.category(
            character
        ).startswith("L"):
            continue

        name = unicodedata.name(
            character,
            "",
        )

        if name.startswith("LATIN"):
            counts["latin"] += 1

        elif name.startswith("TELUGU"):
            counts["telugu"] += 1

        elif name.startswith("DEVANAGARI"):
            counts["devanagari"] += 1

        else:
            counts["other"] += 1

    return counts


def _has_script_mismatch(
    text: str,
    language: Optional[str],
) -> bool:

    if language is None:
        return False

    counts = _count_scripts(text)
    total = sum(counts.values())

    expected_script = {
        "en": "latin",
        "te": "telugu",
        "hi": "devanagari",
    }[language]

    expected_count = counts[expected_script]

    # Detect conflicting Indic scripts without
    # penalizing ordinary English code switching.
    if language in ("te", "hi"):

        conflicting_script = (
            "devanagari"
            if language == "te"
            else "telugu"
        )

        conflicting_count = counts[conflicting_script]

        if (
            conflicting_count >= MIN_FOREIGN_SCRIPT_LETTERS
            and conflicting_count > expected_count * 2
        ):
            return True

    if total < MIN_SCRIPT_LETTERS:
        return False

    if expected_count >= 2:
        return False

    unexpected_count = total - expected_count

    return unexpected_count / total >= 0.8


def _has_numeric_repetition(text: str) -> bool:

    for token in re.findall(r"\d+", _normalize(text)):

        if len(token) < MIN_NUMERIC_PATTERN_LENGTH:
            continue

        for pattern_size in range(1, 9):

            if _has_repeated_pattern(
                token,
                pattern_size,
                MIN_NUMERIC_REPETITIONS,
            ):
                return True

    return False


def assess_voice_quality(
    text: str,
    *,
    language: Optional[str] = None,
) -> VoiceQualityAssessment:

    """
    Assess structural transcription quality.

    Existing content validation errors are preserved.
    Script mismatch is a review signal, not proof
    of incorrect speech recognition.
    """

    validate_meaningful_speech_text(text)

    if len(text) > MAX_TRANSCRIPTION_LENGTH:
        raise VoiceResponseError() from None

    if language is not None:

        if (
            type(language) is not str
            or language not in SUPPORTED_LANGUAGES
        ):
            raise VoiceResponseError() from None

    words = _extract_words(text)

    reasons = []

    if _has_character_repetition(text):
        reasons.append(
            "excessive_character_repetition"
        )

    if _has_word_repetition(words):
        reasons.append(
            "excessive_word_repetition"
        )

    if _has_phrase_repetition(words):
        reasons.append(
            "excessive_phrase_repetition"
        )

    if reasons:

        return VoiceQualityAssessment(
            status="rejected",
            reasons=tuple(reasons),
        )

    if _has_numeric_repetition(text):

        return VoiceQualityAssessment(
            status="review_required",
            reasons=("excessive_numeric_repetition",),
        )

    if _has_script_mismatch(text, language):

        return VoiceQualityAssessment(
            status="review_required",
            reasons=("unexpected_writing_script",),
        )

    return VoiceQualityAssessment(
        status="accepted",
        reasons=(),
    )
