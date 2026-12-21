"""Persistent tests for conservative language detection."""

import pytest

from app.core.voice_exceptions import (
    VoiceResponseError,
    VoiceQualityReviewRequiredError,
)

from app.services.voice_providers.language_detection_policy import (
    assess_language_detection,
    LanguageDetectionResult,
)


@pytest.mark.parametrize(
    "language,probability,alternatives",
    [
        ("en", 0.90, [("en", 0.90), ("te", 0.10)]),
        ("te", 0.83, [("te", 0.83), ("ml", 0.17)]),
        ("hi", 0.90, [("hi", 0.90), ("ur", 0.10)]),
        ("te", 0.75, [("te", 0.75), ("kn", 0.25)]),
        ("en", 0.90, [("te", 0.10), ("en", 0.90)]),
        ("hi", 1.0, [("hi", 1.0), ("en", 0.0)]),
    ],
)
def test_confident_detection(
    language,
    probability,
    alternatives,
):

    result = assess_language_detection(
        language,
        probability,
        alternatives,
    )

    assert isinstance(
        result,
        LanguageDetectionResult,
    )

    assert result.language == language
    assert result.probability == probability

    ranked = sorted(
        alternatives,
        key=lambda item: item[1],
        reverse=True,
    )

    assert result.margin == pytest.approx(
        ranked[0][1] - ranked[1][1]
    )


@pytest.mark.parametrize(
    "language,probability,alternatives",
    [
        (
            "en",
            0.4089,
            [
                ("en", 0.4089),
                ("te", 0.3470),
                ("sa", 0.2441),
            ],
        ),
        (
            "cy",
            0.3321,
            [
                ("cy", 0.3321),
                ("en", 0.3291),
                ("te", 0.1694),
                ("hi", 0.1694),
            ],
        ),
        ("fr", 0.95, [("fr", 0.95), ("en", 0.05)]),
        ("te", 0.74, [("te", 0.74), ("en", 0.26)]),
        ("en", 0.50, [("en", 0.50), ("te", 0.50)]),
        ("hi", 0.749999, [
            ("hi", 0.749999),
            ("en", 0.250001),
        ]),
        ("ta", 1.0, [("ta", 1.0), ("te", 0.0)]),
    ],
)
def test_uncertain_detection_requires_review(
    language,
    probability,
    alternatives,
):

    with pytest.raises(
        VoiceQualityReviewRequiredError
    ):

        assess_language_detection(
            language,
            probability,
            alternatives,
        )


@pytest.mark.parametrize(
    "arguments",
    [
        ("en", float("nan"), [("en", 0.9), ("te", 0.1)]),
        ("en", float("inf"), [("en", 0.9), ("te", 0.1)]),
        ("en", True, [("en", 0.9), ("te", 0.1)]),
        ("en", -0.1, [("en", 0.9), ("te", 0.1)]),
        ("en", 1.1, [("en", 0.9), ("te", 0.1)]),
        ("en", 0.9, []),
        ("en", 0.9, [("en", 0.9)]),
        ("en", 0.9, [("en", 0.9), ("en", 0.1)]),
        ("en", 0.9, [("en", 0.8), ("te", 0.2)]),
        ("en", 0.1, [("en", 0.1), ("te", 0.9)]),
        ("en", 0.9, [("en", 0.9), ("te", 0.9)]),
        ("EN", 0.9, [("EN", 0.9), ("te", 0.1)]),
        ("en", 0.9, None),
        (None, 0.9, [("en", 0.9), ("te", 0.1)]),
        ("", 0.9, [("en", 0.9), ("te", 0.1)]),
        (" en", 0.9, [("en", 0.9), ("te", 0.1)]),
        ("en", "0.9", [("en", 0.9), ("te", 0.1)]),
        ("en", 0.9, {"en": 0.9, "te": 0.1}),
        ("en", 0.9, [("en", 0.9), ("te",)]),
        ("en", 0.9, [("en", 0.9), ("te", True)]),
        ("en", 0.9, [("en", 0.9), ("te", float("nan"))]),
        ("en", 0.9, [("en", 0.9), ("te", -0.1)]),
        ("en", 0.9, [("en", 0.9), ("te", 1.1)]),
        ("en", 0.9, [("en", 0.9), ("T1", 0.1)]),
        ("en", 0.9, [("en", 0.9), None]),
        ("en", 0.9, [("en", 0.9)] * 257),
        ("en", 0.9, [("te", 0.9), ("hi", 0.1)]),
    ],
)
def test_invalid_detector_response(arguments):

    with pytest.raises(VoiceResponseError) as captured:

        assess_language_detection(*arguments)

    assert type(captured.value) is VoiceResponseError


def test_input_distribution_not_modified():

    alternatives = [
        ("te", 0.1),
        ("en", 0.9),
    ]

    original = list(alternatives)

    assess_language_detection(
        "en",
        0.9,
        alternatives,
    )

    assert alternatives == original


def test_detection_result_is_immutable():

    result = assess_language_detection(
        "en",
        0.9,
        [("en", 0.9), ("te", 0.1)],
    )

    with pytest.raises(AttributeError):

        result.language = "hi"
