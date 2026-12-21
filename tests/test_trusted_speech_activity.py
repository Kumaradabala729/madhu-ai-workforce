import pytest

from app.core.voice_exceptions import (
    VoiceRequestError,
    VoiceResponseError,
    VoiceNoSpeechError,
)

from app.services.voice_activity_detection import (
    SpeechActivityResult,
    validate_speech_activity_result,
)


@pytest.mark.parametrize(
    "samples",
    [4000, 4001, 16000],
)
def test_valid_speech_measurement(samples):

    result = SpeechActivityResult(
        16000,
        samples,
        1,
    )

    validated = validate_speech_activity_result(
        result,
        audio_samples=16000,
    )

    assert validated is result


@pytest.mark.parametrize(
    "samples",
    [0, 1, 3999],
)
def test_insufficient_speech_measurement(samples):

    result = SpeechActivityResult(
        16000,
        samples,
        1,
    )

    with pytest.raises(VoiceNoSpeechError):

        validate_speech_activity_result(
            result,
            audio_samples=16000,
        )


@pytest.mark.parametrize(
    "result",
    [
        None,
        {},
        [],
        SpeechActivityResult(15999, 8000, 1),
        SpeechActivityResult(16001, 8000, 1),
        SpeechActivityResult(16000, -1, 1),
        SpeechActivityResult(16000, 16001, 1),
        SpeechActivityResult(16000, 8000, 0),
        SpeechActivityResult(16000, 8000, -1),
        SpeechActivityResult(16000, 8000, 2001),
        SpeechActivityResult(16000, True, 1),
        SpeechActivityResult(16000, 8000.0, 1),
        SpeechActivityResult(16000, "8000", 1),
        SpeechActivityResult(16000, 8000, True),
        SpeechActivityResult(16000, 8000, 1.0),
        SpeechActivityResult(16000.0, 8000, 1),
    ],
)
def test_invalid_speech_measurement(result):

    with pytest.raises(VoiceResponseError):

        validate_speech_activity_result(
            result,
            audio_samples=16000,
        )


@pytest.mark.parametrize(
    "audio_samples",
    [
        0,
        -1,
        4800001,
        True,
        False,
        16000.0,
        "16000",
        None,
    ],
)
def test_invalid_audio_sample_count(audio_samples):

    result = SpeechActivityResult(
        16000,
        8000,
        1,
    )

    with pytest.raises(VoiceRequestError):

        validate_speech_activity_result(
            result,
            audio_samples=audio_samples,
        )


def test_measurement_is_immutable():

    result = SpeechActivityResult(
        16000,
        8000,
        1,
    )

    validated = validate_speech_activity_result(
        result,
        audio_samples=16000,
    )

    with pytest.raises(AttributeError):

        validated.speech_samples = 16000


def test_maximum_audio_measurement():

    result = SpeechActivityResult(
        4800000,
        4800000,
        2000,
    )

    assert validate_speech_activity_result(
        result,
        audio_samples=4800000,
    ) is result
