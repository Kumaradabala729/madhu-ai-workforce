"""Tests for native Whisper language detection."""

import io
import struct
import wave

from unittest.mock import Mock

import pytest

from app.core.config import Settings

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceDisabledError,
    VoiceNoSpeechError,
    VoiceProviderError,
    VoiceQualityReviewRequiredError,
    VoiceRequestError,
    VoiceResourceBusyError,
    VoiceResponseError,
)

from app.schemas.voice import STTRequest

from app.services.audio_validation import validate_wav_audio

from app.services.voice_providers.faster_whisper_provider import (
    FasterWhisperSTTProvider,
)


def configuration(**changes):

    values = {
        "voice_enabled": True,
        "voice_stt_enabled": True,
        "voice_stt_provider": "faster_whisper",
        "voice_stt_model": "base",
        "voice_stt_device": "cpu",
        "voice_stt_compute_type": "int8",
        "voice_sample_rate": 16000,
        "voice_max_concurrent_requests": 1,
        "voice_stt_timeout_seconds": 60,
    }

    values.update(changes)

    return Settings(**values)


def make_audio(
    *,
    amplitude=8192,
    rate=16000,
    channels=1,
    width=2,
):

    output = io.BytesIO()

    with wave.open(output, "wb") as audio:

        audio.setnchannels(channels)
        audio.setsampwidth(width)
        audio.setframerate(rate)

        if width == 2:
            frame = struct.pack("<h", amplitude)
        else:
            frame = bytes([128])

        audio.writeframes(
            frame * rate * channels
        )

    return output.getvalue()


def make_request(
    config,
    *,
    language=None,
    **audio_options,
):

    data = make_audio(**audio_options)

    request = STTRequest(
        audio_data=data,
        language=language,
    )

    metadata = validate_wav_audio(
        data,
        configuration=config,
    )

    return request, metadata


def make_provider(config):

    provider = FasterWhisperSTTProvider(
        configuration=config,
    )

    model = Mock()

    model.detect_language.return_value = (
        "en",
        0.9,
        [("en", 0.9), ("te", 0.1)],
    )

    provider._get_model = Mock(
        return_value=model
    )

    return provider, model


@pytest.fixture
def native_setup():

    pytest.importorskip("numpy")

    config = configuration()

    provider, model = make_provider(config)

    request, metadata = make_request(config)

    return config, provider, model, request, metadata


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_supported_language(native_setup, language):

    _, provider, model, request, metadata = native_setup

    model.detect_language.return_value = (
        language,
        0.9,
        [(language, 0.9), ("fr", 0.1)],
    )

    result = provider.detect_language(
        request,
        audio_metadata=metadata,
    )

    assert result.language == language
    assert result.probability == 0.9
    assert result.margin == pytest.approx(0.8)


def test_normalized_audio(native_setup):

    import numpy as np

    _, provider, model, request, metadata = native_setup

    provider.detect_language(
        request,
        audio_metadata=metadata,
    )

    arguments = model.detect_language.call_args.kwargs

    samples = arguments["audio"]

    assert samples.dtype == np.float32
    assert samples.shape == (16000,)
    assert np.allclose(samples, 0.25)

    assert arguments["vad_filter"] is False
    assert arguments["language_detection_segments"] == 1


@pytest.mark.parametrize(
    "output",
    [
        ("en", 0.4, [
            ("en", 0.4),
            ("te", 0.35),
            ("hi", 0.25),
        ]),
        ("fr", 0.95, [
            ("fr", 0.95),
            ("en", 0.05),
        ]),
    ],
)
def test_clarification(native_setup, output):

    _, provider, model, request, metadata = native_setup

    model.detect_language.return_value = output

    with pytest.raises(
        VoiceQualityReviewRequiredError
    ):

        provider.detect_language(
            request,
            audio_metadata=metadata,
        )


@pytest.mark.parametrize(
    "output",
    [
        None,
        (),
        ("en", 0.9),
        ("en", 0.9, []),
        ("en", float("nan"), [
            ("en", 0.9),
            ("te", 0.1),
        ]),
        ("en", 0.9, [
            ("te", 0.9),
            ("en", 0.1),
        ]),
    ],
)
def test_invalid_native_output(native_setup, output):

    _, provider, model, request, metadata = native_setup

    model.detect_language.return_value = output

    with pytest.raises(VoiceResponseError) as captured:

        provider.detect_language(
            request,
            audio_metadata=metadata,
        )

    assert type(captured.value) is VoiceResponseError


def test_silence_rejected_before_loading(native_setup):

    config, provider, model, _, _ = native_setup

    request, metadata = make_request(
        config,
        amplitude=0,
    )

    with pytest.raises(VoiceNoSpeechError):

        provider.detect_language(
            request,
            audio_metadata=metadata,
        )

    provider._get_model.assert_not_called()
    model.detect_language.assert_not_called()


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_explicit_language_rejected_by_detector(language):

    config = configuration()

    provider, model = make_provider(config)

    request, metadata = make_request(
        config,
        language=language,
    )

    with pytest.raises(VoiceRequestError):

        provider.detect_language(
            request,
            audio_metadata=metadata,
        )

    provider._get_model.assert_not_called()


@pytest.mark.parametrize(
    "options",
    [
        {"rate": 8000},
        {"rate": 48000},
        {"channels": 2},
        {"width": 1},
    ],
)
def test_unsupported_audio(options):

    config = configuration()

    provider, model = make_provider(config)

    request, metadata = make_request(
        config,
        **options,
    )

    with pytest.raises(VoiceRequestError):

        provider.detect_language(
            request,
            audio_metadata=metadata,
        )

    provider._get_model.assert_not_called()


def test_metadata_mismatch():

    config = configuration()

    provider, model = make_provider(config)

    request, _ = make_request(config)

    _, wrong_metadata = make_request(
        config,
        rate=8000,
    )

    with pytest.raises(VoiceRequestError):

        provider.detect_language(
            request,
            audio_metadata=wrong_metadata,
        )

    provider._get_model.assert_not_called()


def test_missing_native_method(native_setup):

    _, provider, model, request, metadata = native_setup

    model.detect_language = None

    with pytest.raises(VoiceConfigurationError):

        provider.detect_language(
            request,
            audio_metadata=metadata,
        )


def test_native_failure_sanitized_and_recovers(native_setup):

    _, provider, model, request, metadata = native_setup

    model.detect_language.side_effect = RuntimeError(
        "private-provider-details"
    )

    with pytest.raises(VoiceProviderError) as captured:

        provider.detect_language(
            request,
            audio_metadata=metadata,
        )

    assert "private-provider-details" not in str(
        captured.value
    )

    model.detect_language.side_effect = None

    result = provider.detect_language(
        request,
        audio_metadata=metadata,
    )

    assert result.language == "en"


def test_request_lock_protection():

    config = configuration()

    provider, model = make_provider(config)

    request, metadata = make_request(config)

    assert provider._request_lock.acquire(
        blocking=False
    )

    try:

        with pytest.raises(VoiceResourceBusyError):

            provider.detect_language(
                request,
                audio_metadata=metadata,
            )

    finally:

        provider._request_lock.release()

    provider._get_model.assert_not_called()


def test_disabled_feature():

    config = configuration()

    provider, model = make_provider(config)

    request, metadata = make_request(config)

    provider._configuration = configuration(
        voice_enabled=False,
        voice_stt_enabled=False,
    )

    with pytest.raises(VoiceDisabledError):

        provider.detect_language(
            request,
            audio_metadata=metadata,
        )

    provider._get_model.assert_not_called()


def test_repeated_detection_uses_existing_loader(native_setup):

    _, provider, model, request, metadata = native_setup

    for _ in range(3):

        result = provider.detect_language(
            request,
            audio_metadata=metadata,
        )

        assert result.language == "en"

    assert provider._get_model.call_count == 3
    assert model.detect_language.call_count == 3
