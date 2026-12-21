"""Shared PCM16 audio preparation tests."""

import io
import wave
import struct

import pytest

from app.core.config import settings

from app.core.voice_exceptions import (
    VoiceRequestError,
)

from app.schemas.voice import (
    STTRequest,
)

from app.services.audio_validation import (
    validate_wav_audio,
)

from app.services.voice_audio_preparation import (
    prepare_pcm16_samples,
)


def make_audio(
    values,
    rate=16000,
    channels=1,
    width=2,
):

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:

        audio.setnchannels(channels)
        audio.setsampwidth(width)
        audio.setframerate(rate)

        if width == 2:

            pcm = struct.pack(
                "<" + "h" * len(values),
                *values,
            )

        else:

            pcm = bytes(values)

        audio.writeframes(pcm)

    return buffer.getvalue()


@pytest.fixture
def audio_data():

    return make_audio(
        [8192] * 16000
    )


@pytest.fixture
def request_and_metadata(audio_data):

    return (
        STTRequest(audio_data=audio_data),
        validate_wav_audio(
            audio_data,
            configuration=settings,
        ),
    )


def test_normalization(request_and_metadata):

    np = pytest.importorskip("numpy")

    request, metadata = request_and_metadata

    samples = prepare_pcm16_samples(
        request,
        metadata,
    )

    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert samples.size == 16000
    assert np.all(samples == 0.25)


def test_pcm16_boundaries():

    np = pytest.importorskip("numpy")

    values = [
        -32768,
        -16384,
        0,
        16384,
        32767,
    ] * 3200

    data = make_audio(values)

    samples = prepare_pcm16_samples(
        STTRequest(audio_data=data),
        validate_wav_audio(
            data,
            configuration=settings,
        ),
    )

    expected = (
        np.asarray(values, dtype=np.float32)
        / 32768.0
    )

    np.testing.assert_array_equal(
        samples,
        expected,
    )


def test_original_audio_preserved(
    request_and_metadata,
    audio_data,
):

    pytest.importorskip("numpy")

    request, metadata = request_and_metadata

    samples = prepare_pcm16_samples(
        request,
        metadata,
    )

    samples[:] = 0

    assert request.audio_data == audio_data


def test_repeated_preparation_is_independent(
    request_and_metadata,
):

    np = pytest.importorskip("numpy")

    request, metadata = request_and_metadata

    first = prepare_pcm16_samples(
        request,
        metadata,
    )

    second = prepare_pcm16_samples(
        request,
        metadata,
    )

    assert not np.shares_memory(
        first,
        second,
    )

    np.testing.assert_array_equal(
        first,
        second,
    )


@pytest.mark.parametrize(
    "invalid",
    [None, {}, b"audio", 123],
)
def test_invalid_request(
    request_and_metadata,
    invalid,
):

    _, metadata = request_and_metadata

    with pytest.raises(VoiceRequestError):

        prepare_pcm16_samples(
            invalid,
            metadata,
        )


@pytest.mark.parametrize(
    "invalid",
    [None, {}, "metadata", 123],
)
def test_invalid_metadata(
    request_and_metadata,
    invalid,
):

    request, _ = request_and_metadata

    with pytest.raises(VoiceRequestError):

        prepare_pcm16_samples(
            request,
            invalid,
        )


@pytest.mark.parametrize(
    "rate,channels,width",
    [
        (8000, 1, 2),
        (48000, 1, 2),
        (16000, 2, 2),
        (16000, 1, 1),
    ],
)
def test_unsupported_pcm_format(
    rate,
    channels,
    width,
):

    data = make_audio(
        [64] * (rate * channels),
        rate=rate,
        channels=channels,
        width=width,
    )

    metadata = validate_wav_audio(
        data,
        configuration=settings,
    )

    with pytest.raises(VoiceRequestError):

        prepare_pcm16_samples(
            STTRequest(audio_data=data),
            metadata,
        )


def test_mismatched_frame_count(
    request_and_metadata,
):

    pytest.importorskip("numpy")

    request, metadata = request_and_metadata

    different_audio = make_audio(
        [8192] * 8000
    )

    with pytest.raises(VoiceRequestError):

        prepare_pcm16_samples(
            STTRequest(
                audio_data=different_audio
            ),
            metadata,
        )


def test_invalid_wav(request_and_metadata):

    pytest.importorskip("numpy")

    _, metadata = request_and_metadata

    with pytest.raises(VoiceRequestError):

        prepare_pcm16_samples(
            STTRequest(
                audio_data=b"invalid-wave-data"
            ),
            metadata,
        )


def test_truncated_audio(
    request_and_metadata,
    audio_data,
):

    pytest.importorskip("numpy")

    _, metadata = request_and_metadata

    with pytest.raises(VoiceRequestError):

        prepare_pcm16_samples(
            STTRequest(
                audio_data=audio_data[:-20]
            ),
            metadata,
        )


def test_digital_silence_preserved():

    np = pytest.importorskip("numpy")

    data = make_audio(
        [0] * 16000
    )

    samples = prepare_pcm16_samples(
        STTRequest(audio_data=data),
        validate_wav_audio(
            data,
            configuration=settings,
        ),
    )

    assert not np.any(samples)
