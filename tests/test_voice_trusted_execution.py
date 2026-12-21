import io
import struct
import wave

from unittest.mock import Mock

import pytest

from app.core.config import settings

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceResponseError,
    VoiceNoSpeechError,
)

from app.schemas.voice import (
    STTRequest,
    STTResponse,
)

from app.services.audio_validation import (
    validate_wav_audio,
)

from app.services.voice_activity_detection import (
    SpeechActivityResult,
)

from app.services.voice_speech_context import (
    get_speech_measurement,
)

from app.services.voice_trusted_execution import (
    execute_trusted_multilingual,
)


@pytest.fixture
def execution():

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:

        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)

        audio.writeframes(
            struct.pack("<h", 8192) * 16000
        )

    data = buffer.getvalue()

    request = STTRequest(
        audio_data=data,
        language="en",
    )

    metadata = validate_wav_audio(
        data,
        configuration=settings,
    )

    activity = SpeechActivityResult(
        16000,
        8000,
        1,
    )

    response = STTResponse(
        text="Yes",
        language="en",
        language_source="explicit",
        speech_samples=8000,
        language_probability=None,
        provider="multilingual",
        model="multilingual-v1",
        audio_metadata=metadata,
        processing_seconds=0.1,
    )

    gate = Mock(return_value=activity)

    provider = Mock()

    provider.transcribe.return_value = response

    return request, metadata, gate, provider


def test_trusted_execution_success(execution):

    request, metadata, gate, provider = execution

    response = execute_trusted_multilingual(
        provider,
        request,
        metadata,
        speech_gate=gate,
    )

    assert response.speech_samples == 8000

    gate.assert_called_once_with(
        request,
        metadata,
    )

    provider.transcribe.assert_called_once_with(
        request,
        audio_metadata=metadata,
    )

    assert get_speech_measurement(
        request,
        metadata,
    ) is None


def test_provider_receives_trusted_context(execution):

    request, metadata, gate, provider = execution

    response = provider.transcribe.return_value

    def transcribe(request, *, audio_metadata):

        trusted = get_speech_measurement(
            request,
            audio_metadata,
        )

        assert trusted is gate.return_value

        return response

    provider.transcribe.side_effect = transcribe

    execute_trusted_multilingual(
        provider,
        request,
        metadata,
        speech_gate=gate,
    )

    assert gate.call_count == 1


@pytest.mark.parametrize(
    "samples",
    [None, 3999, 4000, 7999, 8001, 16000, True, 8000.0],
)
def test_forged_measurement_rejected(
    execution,
    samples,
):

    request, metadata, gate, provider = execution

    provider.transcribe.return_value = (
        provider.transcribe.return_value.model_copy(
            update={"speech_samples": samples}
        )
    )

    with pytest.raises(VoiceResponseError):

        execute_trusted_multilingual(
            provider,
            request,
            metadata,
            speech_gate=gate,
        )

    assert get_speech_measurement(
        request,
        metadata,
    ) is None


def test_no_speech_blocks_provider(execution):

    request, metadata, gate, provider = execution

    gate.side_effect = VoiceNoSpeechError()

    with pytest.raises(VoiceNoSpeechError):

        execute_trusted_multilingual(
            provider,
            request,
            metadata,
            speech_gate=gate,
        )

    provider.transcribe.assert_not_called()


def test_invalid_measurement_blocks_provider(execution):

    request, metadata, gate, provider = execution

    gate.return_value = SpeechActivityResult(
        16000,
        16001,
        1,
    )

    with pytest.raises(VoiceResponseError):

        execute_trusted_multilingual(
            provider,
            request,
            metadata,
            speech_gate=gate,
        )

    provider.transcribe.assert_not_called()


@pytest.mark.parametrize(
    "response",
    [None, {}, "Yes"],
)
def test_invalid_provider_response(execution, response):

    request, metadata, gate, provider = execution

    provider.transcribe.return_value = response

    with pytest.raises(VoiceResponseError):

        execute_trusted_multilingual(
            provider,
            request,
            metadata,
            speech_gate=gate,
        )


def test_provider_failure_clears_context(execution):

    request, metadata, gate, provider = execution

    provider.transcribe.side_effect = RuntimeError(
        "Test failure"
    )

    with pytest.raises(RuntimeError):

        execute_trusted_multilingual(
            provider,
            request,
            metadata,
            speech_gate=gate,
        )

    assert get_speech_measurement(
        request,
        metadata,
    ) is None


def test_invalid_gate_rejected(execution):

    request, metadata, _, provider = execution

    with pytest.raises(VoiceConfigurationError):

        execute_trusted_multilingual(
            provider,
            request,
            metadata,
            speech_gate="invalid",
        )

    provider.transcribe.assert_not_called()
