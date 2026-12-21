"""Conservative validation of automatic language detection."""

import math

from dataclasses import dataclass

from app.core.voice_exceptions import (
    VoiceResponseError,
    VoiceQualityReviewRequiredError,
)

from app.services.voice_providers.language_routing import (
    resolve_explicit_language_route,
)


MIN_LANGUAGE_CONFIDENCE = 0.75
MIN_LANGUAGE_MARGIN = 0.20

SUPPORTED_LANGUAGES = frozenset({
    "en",
    "te",
    "hi",
})

MAX_LANGUAGE_CANDIDATES = 256


@dataclass(frozen=True)
class LanguageDetectionResult:

    language: str
    probability: float
    margin: float


def validate_probability(value):

    if type(value) not in (int, float):

        raise VoiceResponseError()

    if not 0 <= value <= 1:

        raise VoiceResponseError()

    if not math.isfinite(value):

        raise VoiceResponseError()

    return float(value)


def validate_language_code(value):

    if type(value) is not str:

        raise VoiceResponseError()

    if not (
        2 <= len(value) <= 8
        and value.isascii()
        and value.isalpha()
        and value.islower()
    ):

        raise VoiceResponseError()

    return value


def assess_language_detection(
    language,
    probability,
    alternatives,
) -> LanguageDetectionResult:
    """Accept only consistent, supported and confident results."""

    language = validate_language_code(language)

    probability = validate_probability(probability)

    if type(alternatives) not in (list, tuple):

        raise VoiceResponseError()

    if not 2 <= len(alternatives) <= MAX_LANGUAGE_CANDIDATES:

        raise VoiceResponseError()

    candidates = {}

    for item in alternatives:

        if type(item) not in (list, tuple):

            raise VoiceResponseError()

        if len(item) != 2:

            raise VoiceResponseError()

        name = validate_language_code(item[0])

        score = validate_probability(item[1])

        if name in candidates:

            raise VoiceResponseError()

        candidates[name] = score

    if not math.isclose(
        sum(candidates.values()),
        1.0,
        rel_tol=0.01,
        abs_tol=0.01,
    ):

        raise VoiceResponseError()

    ranked = sorted(
        candidates.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    best_language, best_probability = ranked[0]

    if best_language != language:

        raise VoiceResponseError()

    if not math.isclose(
        best_probability,
        probability,
        rel_tol=0.0,
        abs_tol=1e-6,
    ):

        raise VoiceResponseError()

    margin = probability - ranked[1][1]

    if language not in SUPPORTED_LANGUAGES:

        raise VoiceQualityReviewRequiredError()

    if probability < MIN_LANGUAGE_CONFIDENCE:

        raise VoiceQualityReviewRequiredError()

    if margin < MIN_LANGUAGE_MARGIN:

        raise VoiceQualityReviewRequiredError()

    resolve_explicit_language_route(language)

    return LanguageDetectionResult(
        language=language,
        probability=probability,
        margin=margin,
    )
