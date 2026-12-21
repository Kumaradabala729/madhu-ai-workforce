"""Multilingual speech gate integration tests."""

import io
import wave
import struct
import time

import pytest

from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceNoSpeechError,
    VoiceProviderError,
    VoiceResponseError,
    VoiceTimeoutError,
)

from app.schemas.voice import STTRequest

from app.services.audio_validation import (
    validate_wav_audio,
)

from app.services.voice_activity_detection import (
    SpeechActivityResult,
)

from app.services.voice_deadline_context import (
    voice_deadline_context,
)

from app.services.voice_providers.multilingual_provider import (
    MultilingualSTTProvider,
)


@pytest.fixture
def configuration():

    return Settings.model_validate({
        **settings.model_dump(),
        "voice_enabled": True,
        "voice_stt_enabled": True,
        "voice_tts_enabled": False,
        "voice_stt_provider": "multilingual",
        "voice_stt_model": "multilingual-v1",
        "voice_stt_device": "cpu",
        "voice_stt_compute_type": "int8",
        "voice_sample_rate": 16000,
        "voice_max_concurrent_requests": 1,
        "voice_stt_timeout_seconds": 60,
    })


@pytest.fixture
def audio_data():

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:

        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)

        audio.writeframes(
            struct.pack("<h", 8192) * 16000
        )

    return buffer.getvalue()


def forbidden_builder(_):

    pytest.fail(
        "STT provider must not initialize"
    )


def reject_speech(request, metadata):

    raise VoiceNoSpeechError()


@pytest.mark.parametrize(
    "language",
    [None, "en", "te", "hi"],
)
def test_no_speech_blocks_all_routes(
    configuration,
    audio_data,
    language,
):

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=forbidden_builder,
        speech_gate=reject_speech,
    )

    request = STTRequest(
        audio_data=audio_data,
        language=language,
    )

    metadata = validate_wav_audio(
        audio_data,
        configuration=configuration,
    )

    with pytest.raises(VoiceNoSpeechError):

        router.transcribe(
            request,
            audio_metadata=metadata,
        )

    assert router._active_provider is None


@pytest.mark.parametrize(
    "result",
    [
        None,
        {},
        SpeechActivityResult(15999, 8000, 1),
        SpeechActivityResult(16000, 16001, 1),
        SpeechActivityResult(16000, -1, 1),
        SpeechActivityResult(16000, 8000, 0),
        SpeechActivityResult(16000, 8000, -1),
        SpeechActivityResult(16000, 8000, 2001),
        SpeechActivityResult(16000, True, 1),
        SpeechActivityResult(16000, 8000.0, 1),
        SpeechActivityResult(16000, 8000, True),
    ],
)
def test_invalid_speech_result_blocks_inference(
    configuration,
    audio_data,
    result,
):

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=forbidden_builder,
        speech_gate=lambda request, metadata: result,
    )

    with pytest.raises(VoiceResponseError):

        router.transcribe(
            STTRequest(audio_data=audio_data),
            audio_metadata=validate_wav_audio(
                audio_data,
                configuration=configuration,
            ),
        )


def test_insufficient_speech(
    configuration,
    audio_data,
):

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=forbidden_builder,
        speech_gate=lambda request, metadata: (
            SpeechActivityResult(16000, 3999, 1)
        ),
    )

    with pytest.raises(VoiceNoSpeechError):

        router.transcribe(
            STTRequest(audio_data=audio_data),
            audio_metadata=validate_wav_audio(
                audio_data,
                configuration=configuration,
            ),
        )


def test_invalid_gate_configuration(configuration):

    with pytest.raises(VoiceConfigurationError):

        MultilingualSTTProvider(
            configuration,
            speech_gate=123,
        )


def test_gate_failure_sanitized(
    configuration,
    audio_data,
):

    def broken_gate(request, metadata):

        raise RuntimeError(
            "PRIVATE_VAD_DETAILS"
        )

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=forbidden_builder,
        speech_gate=broken_gate,
    )

    with pytest.raises(VoiceProviderError) as captured:

        router.transcribe(
            STTRequest(audio_data=audio_data),
            audio_metadata=validate_wav_audio(
                audio_data,
                configuration=configuration,
            ),
        )

    assert "PRIVATE_VAD_DETAILS" not in str(
        captured.value
    )


def test_default_gate_is_used(
    configuration,
    audio_data,
    monkeypatch,
):

    from app.services import voice_activity_detection

    calls = []

    def default_gate(request, metadata):

        calls.append(True)

        raise VoiceNoSpeechError()

    monkeypatch.setattr(
        voice_activity_detection,
        "require_wav_speech",
        default_gate,
    )

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=forbidden_builder,
    )

    with pytest.raises(VoiceNoSpeechError):

        router.transcribe(
            STTRequest(audio_data=audio_data),
            audio_metadata=validate_wav_audio(
                audio_data,
                configuration=configuration,
            ),
        )

    assert calls == [True]


def test_gate_inherits_deadline(
    configuration,
    audio_data,
):

    def slow_gate(request, metadata):

        time.sleep(0.15)

        return SpeechActivityResult(
            16000,
            16000,
            1,
        )

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=forbidden_builder,
        speech_gate=slow_gate,
    )

    request = STTRequest(
        audio_data=audio_data,
    )

    metadata = validate_wav_audio(
        audio_data,
        configuration=configuration,
    )

    with pytest.raises(VoiceTimeoutError):

        with voice_deadline_context.activate(
            timeout_seconds=0.05,
        ):

            router.transcribe(
                request,
                audio_metadata=metadata,
            )


def test_request_lock_released_after_rejection(
    configuration,
    audio_data,
):

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=forbidden_builder,
        speech_gate=reject_speech,
    )

    request = STTRequest(
        audio_data=audio_data,
    )

    metadata = validate_wav_audio(
        audio_data,
        configuration=configuration,
    )

    for _ in range(2):

        with pytest.raises(VoiceNoSpeechError):

            router.transcribe(
                request,
                audio_metadata=metadata,
            )

        assert not router._request_lock.locked()


@pytest.mark.parametrize(
    "speech_samples",
    [4000, 4001],
)
def test_router_accepts_calibrated_boundary(
    configuration,
    audio_data,
    speech_samples,
):

    calls = []

    def builder(child_configuration):

        calls.append(True)

        raise VoiceConfigurationError()

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=builder,
        speech_gate=lambda request, metadata: (
            SpeechActivityResult(
                16000,
                speech_samples,
                1,
            )
        ),
    )

    with pytest.raises(VoiceConfigurationError):

        router.transcribe(
            STTRequest(
                audio_data=audio_data,
                language="en",
            ),
            audio_metadata=validate_wav_audio(
                audio_data,
                configuration=configuration,
            ),
        )

    assert calls == [True]
    assert not router._request_lock.locked()
