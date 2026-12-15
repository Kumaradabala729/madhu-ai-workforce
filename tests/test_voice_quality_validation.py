import pytest

from dataclasses import FrozenInstanceError

from app.core.voice_exceptions import (
    VoiceNoSpeechError,
    VoiceResponseError,
)

from app.services.voice_quality_validation import (
    VoiceQualityAssessment,
    assess_voice_quality,
)


TELUGU = (
    "\u0c28\u0c2e\u0c38\u0c4d"
    "\u0c15\u0c3e\u0c30\u0c02"
)

HINDI = "\u0928\u092e\u0938\u094d\u0924\u0947"

DEVANAGARI = (
    "\u0928\u092e\u0938\u094d"
    "\u0915\u093e\u0930\u0902"
)


@pytest.mark.parametrize(
    "text,language",
    [
        ("Hello, I want to join Python.", "en"),
        ("What is the course fee?", "en"),
        (TELUGU, "te"),
        (HINDI, "hi"),
        ("Yes, yes, I am interested.", "en"),
        ("No, no, thank you.", "en"),
        ("Python Python course", "en"),
        ("8000", "en"),
        ("8000", "te"),
        ("8000", "hi"),
        ("10 January 2027", "en"),
        ("Hello!", None),
        (TELUGU, None),
        (HINDI, None),
        ("A", "en"),
        ("OK", "en"),
        ("I", "en"),
        ("Yes", "en"),
        ("C++", "en"),
        ("Python 3.11", "en"),
    ],
)
def test_valid_transcriptions_are_accepted(
    text,
    language,
):
    result = assess_voice_quality(
        text,
        language=language,
    )

    assert isinstance(
        result,
        VoiceQualityAssessment,
    )
    assert result.status == "accepted"
    assert result.accepted is True
    assert result.reasons == ()


@pytest.mark.parametrize(
    "text,language",
    [
        (TELUGU + " Python course", "te"),
        ("Python " + TELUGU, "te"),
        (HINDI + " Python course", "hi"),
        ("Python " + HINDI, "hi"),
        (TELUGU + " 8000", "te"),
        (HINDI + " 8000", "hi"),
        ("Hello " + TELUGU, "en"),
        ("Hello " + HINDI, "en"),
    ],
)
def test_mixed_language_content_is_preserved(
    text,
    language,
):
    result = assess_voice_quality(
        text,
        language=language,
    )

    assert result.accepted is True


@pytest.mark.parametrize(
    "text,language,reason",
    [
        (
            "a" * 100,
            "en",
            "excessive_character_repetition",
        ),
        (
            "ab" * 20,
            "en",
            "excessive_character_repetition",
        ),
        (
            "\u0c28\u0c3f" * 60,
            "te",
            "excessive_character_repetition",
        ),
        (
            "hello " * 40,
            "en",
            "excessive_word_repetition",
        ),
        (
            "join the course " * 8,
            "en",
            "excessive_phrase_repetition",
        ),
        (
            "yes no " * 10,
            "en",
            "excessive_phrase_repetition",
        ),
        (
            "Hello HELLO hello HELLO hello HELLO",
            "en",
            "excessive_word_repetition",
        ),
        (
            "hello, hello! hello? hello. hello; hello",
            "en",
            "excessive_word_repetition",
        ),
        (
            "start the course now please " * 4,
            "en",
            "excessive_phrase_repetition",
        ),
    ],
)
def test_excessive_repetition_is_rejected(
    text,
    language,
    reason,
):
    result = assess_voice_quality(
        text,
        language=language,
    )

    assert result.status == "rejected"
    assert result.accepted is False
    assert reason in result.reasons


@pytest.mark.parametrize(
    "text,language",
    [
        (
            "na mgaas karam na kapaitan kooslo "
            "chairala ni undi koos fizyanta",
            "te",
        ),
        (DEVANAGARI * 3, "te"),
        ("Hello I want to join the course", "hi"),
        ("Hello I want to join the course", "te"),
        (TELUGU * 3, "hi"),
        (TELUGU * 3, "en"),
        (HINDI * 3, "te"),
        (HINDI * 3, "en"),
    ],
)
def test_unexpected_script_requires_review(
    text,
    language,
):
    result = assess_voice_quality(
        text,
        language=language,
    )

    assert result.status == "review_required"
    assert result.accepted is False
    assert result.reasons == (
        "unexpected_writing_script",
    )


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "\t\n",
        "...!!!???",
        "---",
        "\u200b",
        "\u0301",
    ],
)
def test_meaningless_text_preserves_validation_error(
    text,
):
    with pytest.raises(VoiceNoSpeechError):
        assess_voice_quality(
            text,
            language="en",
        )


@pytest.mark.parametrize(
    "text",
    [
        None,
        123,
        True,
        [],
        {},
        b"hello",
    ],
)
def test_invalid_text_types_are_rejected(text):
    with pytest.raises(VoiceResponseError):
        assess_voice_quality(
            text,
            language="en",
        )


@pytest.mark.parametrize(
    "language",
    [
        "",
        "EN",
        "en-US",
        "fr",
        "unknown",
        123,
        True,
        [],
        {},
    ],
)
def test_invalid_languages_are_rejected(language):
    with pytest.raises(VoiceResponseError):
        assess_voice_quality(
            "Hello",
            language=language,
        )


@pytest.mark.parametrize(
    "count,expected",
    [
        (10, "accepted"),
        (11, "accepted"),
        (12, "rejected"),
        (13, "rejected"),
    ],
)
def test_character_repetition_boundary(
    count,
    expected,
):
    result = assess_voice_quality(
        "a" * count,
        language="en",
    )

    assert result.status == expected


@pytest.mark.parametrize(
    "count,expected",
    [
        (3, "accepted"),
        (4, "accepted"),
        (5, "accepted"),
        (6, "rejected"),
        (7, "rejected"),
    ],
)
def test_word_repetition_boundary(
    count,
    expected,
):
    result = assess_voice_quality(
        "hello " * count,
        language="en",
    )

    assert result.status == expected


@pytest.mark.parametrize(
    "count,expected",
    [
        (2, "accepted"),
        (3, "accepted"),
        (4, "rejected"),
        (5, "rejected"),
    ],
)
def test_phrase_repetition_boundary(
    count,
    expected,
):
    result = assess_voice_quality(
        "join the course " * count,
        language="en",
    )

    assert result.status == expected


@pytest.mark.parametrize(
    "text",
    [
        "OK",
        "Yes",
        "Python",
        "8000",
    ],
)
def test_short_responses_are_not_script_rejected(text):
    result = assess_voice_quality(
        text,
        language="te",
    )

    assert result.accepted is True


def test_missing_language_skips_script_assessment():
    result = assess_voice_quality(
        DEVANAGARI * 3,
        language=None,
    )

    assert result.accepted is True


def test_repetition_has_priority_over_script_review():
    result = assess_voice_quality(
        "hello " * 40,
        language="te",
    )

    assert result.status == "rejected"
    assert "excessive_word_repetition" in result.reasons
    assert "unexpected_writing_script" not in result.reasons


def test_unicode_normalization_preserves_repetition_detection():
    result = assess_voice_quality(
        "e\u0301" * 20,
        language="en",
    )

    assert result.status == "rejected"
    assert "excessive_character_repetition" in result.reasons


def test_assessment_is_immutable():
    result = assess_voice_quality(
        "Hello",
        language="en",
    )

    with pytest.raises(FrozenInstanceError):
        result.status = "rejected"


def test_assessment_does_not_expose_original_text():
    text = "Private customer transcription"

    result = assess_voice_quality(
        text,
        language="en",
    )

    assert text not in repr(result)
    assert not hasattr(result, "text")


def test_assessment_is_deterministic():
    text = "hello " * 40

    first = assess_voice_quality(
        text,
        language="en",
    )

    second = assess_voice_quality(
        text,
        language="en",
    )

    assert first == second


def test_assessment_does_not_log_customer_text(caplog):
    text = "Private customer transcription"

    assess_voice_quality(
        text,
        language="en",
    )

    assert text not in caplog.text
