import pytest

from app.core.voice_exceptions import VoiceRequestError

from app.services.voice_providers.conversation_language_policy import (
    resolve_conversation_language,
    SHORT_SPEECH_MAX_SAMPLES,
)


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_explicit_language_priority(language):

    result = resolve_conversation_language(
        explicit_language=language,
        conversation_language="te",
        speech_samples=8000,
    )

    assert result.language == language
    assert result.source == "explicit"


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
@pytest.mark.parametrize(
    "samples",
    [4000, 8000, 23999, 24000],
)
def test_short_speech_reuses_context(language, samples):

    result = resolve_conversation_language(
        explicit_language=None,
        conversation_language=language,
        speech_samples=samples,
    )

    assert result.language == language
    assert result.source == "conversation"


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
@pytest.mark.parametrize(
    "samples",
    [24001, 32000, 160000],
)
def test_long_speech_uses_detection(language, samples):

    result = resolve_conversation_language(
        explicit_language=None,
        conversation_language=language,
        speech_samples=samples,
    )

    assert result.language is None
    assert result.source == "automatic"


@pytest.mark.parametrize(
    "samples",
    [4000, 8000, 24000, 24001, 160000],
)
def test_missing_context_uses_detection(samples):

    result = resolve_conversation_language(
        explicit_language=None,
        conversation_language=None,
        speech_samples=samples,
    )

    assert result.language is None
    assert result.source == "automatic"


@pytest.mark.parametrize(
    "language",
    ["fr", "pt", "EN", "", " en", True, 123, [], {}],
)
def test_invalid_explicit_language(language):

    with pytest.raises(VoiceRequestError):

        resolve_conversation_language(
            explicit_language=language,
            conversation_language="en",
            speech_samples=8000,
        )


@pytest.mark.parametrize(
    "language",
    ["fr", "pt", "TE", "", " hi", True, 123, [], {}],
)
def test_invalid_conversation_language(language):

    with pytest.raises(VoiceRequestError):

        resolve_conversation_language(
            explicit_language=None,
            conversation_language=language,
            speech_samples=8000,
        )


@pytest.mark.parametrize(
    "samples",
    [
        0,
        -1,
        3999,
        4800001,
        True,
        False,
        8000.0,
        "8000",
        None,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_speech_samples(samples):

    with pytest.raises(VoiceRequestError):

        resolve_conversation_language(
            explicit_language=None,
            conversation_language="te",
            speech_samples=samples,
        )


def test_explicit_language_switch():

    result = resolve_conversation_language(
        explicit_language="hi",
        conversation_language="te",
        speech_samples=8000,
    )

    assert result.language == "hi"
    assert result.source == "explicit"


def test_no_language_state_between_requests():

    first = resolve_conversation_language(
        explicit_language=None,
        conversation_language="te",
        speech_samples=8000,
    )

    second = resolve_conversation_language(
        explicit_language=None,
        conversation_language="hi",
        speech_samples=8000,
    )

    third = resolve_conversation_language(
        explicit_language=None,
        conversation_language=None,
        speech_samples=8000,
    )

    assert first.language == "te"
    assert second.language == "hi"
    assert third.language is None


def test_decision_is_immutable():

    result = resolve_conversation_language(
        explicit_language=None,
        conversation_language="en",
        speech_samples=8000,
    )

    with pytest.raises(AttributeError):

        result.language = "hi"


def test_short_speech_policy_boundary():

    assert SHORT_SPEECH_MAX_SAMPLES == 24000


def test_maximum_supported_speech():

    result = resolve_conversation_language(
        explicit_language=None,
        conversation_language="en",
        speech_samples=4800000,
    )

    assert result.language is None
    assert result.source == "automatic"
