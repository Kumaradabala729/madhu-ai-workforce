"""Speech activity validation and safety tests."""

import pytest

from app.core.voice_exceptions import (
    VoiceRequestError,
    VoiceResponseError,
    VoiceNoSpeechError,
    VoiceProviderError,
    VoiceConfigurationError,
)

from app.services.voice_activity_detection import (
    require_speech,
    validate_speech_segments,
)


@pytest.mark.parametrize(
    "segments,expected",
    [
        ([{"start": 0, "end": 8000}], 8000),
        ([{"start": 0, "end": 16000}], 16000),
        ([
            {"start": 0, "end": 4000},
            {"start": 8000, "end": 12000},
        ], 8000),
        ([{"start": 1000, "end": 10000}], 9000),
    ],
)
def test_valid_speech(segments, expected):

    result = validate_speech_segments(
        segments,
        16000,
    )

    assert result.speech_samples == expected
    assert result.segment_count == len(segments)

    assert result.speech_seconds == pytest.approx(
        expected / 16000
    )

    assert result.speech_ratio == pytest.approx(
        expected / 16000
    )


@pytest.mark.parametrize(
    "segments",
    [
        [],
        [{"start": 0, "end": 1}],
        [{"start": 0, "end": 3999}],
    ],
)
def test_insufficient_speech(segments):

    with pytest.raises(VoiceNoSpeechError):

        validate_speech_segments(
            segments,
            16000,
        )


@pytest.mark.parametrize(
    "segments",
    [
        None,
        {},
        (),
        [None],
        [{"start": 0}],
        [{"end": 8000}],
        [{"start": 0, "end": 8000, "extra": 1}],
        [{"start": -1, "end": 8000}],
        [{"start": 8000, "end": 1000}],
        [{"start": 0, "end": 16001}],
        [{"start": 0, "end": 0}],
        [{"start": True, "end": 8000}],
        [{"start": 0, "end": False}],
        [{"start": 0.0, "end": 8000}],
        [{"start": 0, "end": "8000"}],
        [
            {"start": 0, "end": 9000},
            {"start": 8000, "end": 16000},
        ],
        [
            {"start": 9000, "end": 16000},
            {"start": 0, "end": 8000},
        ],
        [{"start": 0, "end": 1}] * 2001,
    ],
)
def test_invalid_segments(segments):

    with pytest.raises(VoiceResponseError):

        validate_speech_segments(
            segments,
            16000,
        )


@pytest.mark.parametrize(
    "audio_samples",
    [
        0,
        -1,
        True,
        16000.0,
        "16000",
        4800001,
    ],
)
def test_invalid_audio_length(audio_samples):

    with pytest.raises(VoiceRequestError):

        validate_speech_segments(
            [],
            audio_samples,
        )


@pytest.fixture
def samples():

    np = pytest.importorskip("numpy")

    return np.full(
        16000,
        0.25,
        dtype=np.float32,
    )


def test_injected_detector(samples):

    calls = []

    def detector(audio):

        calls.append(audio)

        return [
            {"start": 0, "end": 12000},
        ]

    result = require_speech(
        samples,
        detector=detector,
    )

    assert len(calls) == 1
    assert calls[0] is samples
    assert result.speech_samples == 12000


def test_silence_rejected_before_detector(samples):

    samples[:] = 0

    def detector(_):

        pytest.fail("Detector must not execute")

    with pytest.raises(VoiceNoSpeechError):

        require_speech(
            samples,
            detector=detector,
        )


def test_detector_no_speech(samples):

    with pytest.raises(VoiceNoSpeechError):

        require_speech(
            samples,
            detector=lambda _: [],
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
        1.1,
        -1.1,
    ],
)
def test_invalid_sample_values(samples, value):

    samples[0] = value

    with pytest.raises(VoiceRequestError):

        require_speech(samples)


@pytest.mark.parametrize(
    "kind",
    [
        "float64",
        "int16",
        "matrix",
        "empty",
        "list",
    ],
)
def test_invalid_sample_structure(samples, kind):

    if kind == "float64":
        samples = samples.astype("float64")

    elif kind == "int16":
        samples = samples.astype("int16")

    elif kind == "matrix":
        samples = samples.reshape(2, 8000)

    elif kind == "empty":
        samples = samples[:0]

    else:
        samples = samples.tolist()

    with pytest.raises(VoiceRequestError):

        require_speech(samples)


def test_detector_failure_sanitized(samples):

    def detector(_):

        raise RuntimeError("private-native-details")

    with pytest.raises(VoiceProviderError) as captured:

        require_speech(
            samples,
            detector=detector,
        )

    assert "private-native-details" not in str(
        captured.value
    )


def test_invalid_detector(samples):

    with pytest.raises(VoiceConfigurationError):

        require_speech(
            samples,
            detector=123,
        )


def test_result_immutable():

    result = validate_speech_segments(
        [{"start": 0, "end": 8000}],
        16000,
    )

    with pytest.raises(AttributeError):

        result.speech_samples = 0


@pytest.mark.parametrize(
    "speech_samples",
    [4000, 4001],
)
def test_calibrated_speech_boundary(speech_samples):

    result = validate_speech_segments(
        [{"start": 0, "end": speech_samples}],
        16000,
    )

    assert result.speech_samples == speech_samples

    assert result.speech_seconds == pytest.approx(
        speech_samples / 16000
    )


def test_calibrated_policy_constant():

    from app.services.voice_activity_detection import (
        MIN_SPEECH_SAMPLES,
        SAMPLE_RATE,
    )

    assert SAMPLE_RATE == 16000
    assert MIN_SPEECH_SAMPLES == 4000

    assert MIN_SPEECH_SAMPLES / SAMPLE_RATE == 0.25


def test_combined_short_segments_at_boundary():

    result = validate_speech_segments(
        [
            {"start": 0, "end": 2000},
            {"start": 6000, "end": 8000},
        ],
        16000,
    )

    assert result.speech_samples == 4000
    assert result.segment_count == 2


def test_combined_short_segments_below_boundary():

    with pytest.raises(VoiceNoSpeechError):

        validate_speech_segments(
            [
                {"start": 0, "end": 1999},
                {"start": 6000, "end": 8000},
            ],
            16000,
        )
