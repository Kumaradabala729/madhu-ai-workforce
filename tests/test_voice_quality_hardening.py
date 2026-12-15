import pytest

from app.core.voice_exceptions import VoiceResponseError

from app.schemas.voice import MAX_TRANSCRIPTION_LENGTH

from app.services.voice_quality_validation import (
    assess_voice_quality,
)


TELUGU = "\u0c28\u0c2e\u0c38\u0c4d\u0c15\u0c3e\u0c30\u0c02"
HINDI = "\u0928\u092e\u0938\u094d\u0924\u0947"


@pytest.mark.parametrize(
    "text,language",
    [
        ("\u0c28\u0c2e " + HINDI * 10, "te"),
        ("\u0928\u092e " + TELUGU * 10, "hi"),
        (HINDI, "te"),
        (TELUGU, "hi"),
    ],
)
def test_conflicting_indic_scripts_require_review(
    text,
    language,
):
    result = assess_voice_quality(
        text,
        language=language,
    )

    assert result.status == "review_required"
    assert result.reasons == (
        "unexpected_writing_script",
    )


@pytest.mark.parametrize(
    "text",
    [
        "1234" * 30,
        "0" * 24,
        "12345678" * 6,
    ],
)
def test_continuous_numeric_repetition_requires_review(text):
    result = assess_voice_quality(
        text,
        language="en",
    )

    assert result.status == "review_required"
    assert result.reasons == (
        "excessive_numeric_repetition",
    )


@pytest.mark.parametrize(
    "text",
    [
        "8000",
        "9876543210",
        "000000",
        "STUDENT-2027-000001",
        "My number ends with 000000",
    ],
)
def test_legitimate_numeric_content_is_preserved(text):
    assert assess_voice_quality(
        text,
        language="en",
    ).accepted


@pytest.mark.parametrize(
    "text",
    [
        "I want to join your Python course today " * 10,
        "one two three four five six seven " * 4,
        "one two three four five six seven eight nine ten eleven twelve " * 4,
    ],
)
def test_long_repeated_phrases_are_rejected(text):
    result = assess_voice_quality(
        text,
        language="en",
    )

    assert result.status == "rejected"
    assert "excessive_phrase_repetition" in result.reasons


@pytest.mark.parametrize(
    "text,language",
    [
        (TELUGU + " Python course fee 8000", "te"),
        (HINDI + " Python course fee 8000", "hi"),
        ("Hello " + TELUGU, "en"),
        ("Hello " + HINDI, "en"),
        ("Yes, yes, yes, I am interested.", "en"),
        ("Python", "te"),
    ],
)
def test_legitimate_multilingual_content_is_preserved(
    text,
    language,
):
    assert assess_voice_quality(
        text,
        language=language,
    ).accepted


def test_oversized_transcription_is_rejected():

    with pytest.raises(VoiceResponseError):

        assess_voice_quality(
            "a" * (MAX_TRANSCRIPTION_LENGTH + 1),
            language="en",
        )
