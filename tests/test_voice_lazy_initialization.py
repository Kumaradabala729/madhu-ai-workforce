
from unittest.mock import Mock

import pytest

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceNoSpeechError,
    VoiceProviderError,
    VoiceResponseError,
    VoiceError,
)

from app.schemas.voice import (
    AudioMetadata,
    STTRequest,
    STTResponse,
)

from app.services.voice_activity_detection import (
    SpeechActivityResult,
)

from app.services.voice_trusted_execution import (
    execute_trusted_multilingual,
)

from app.services.voice_providers.factory import (
    _initialize_provider,
)

from app.services.voice_providers.stt_base import (
    BaseSTTProvider,
)

from app.core.config import settings


@pytest.fixture
def context():

    request = STTRequest(
        audio_data=b"synthetic-test",
        language="en",
    )

    metadata = AudioMetadata(
        size_bytes=32044,
        duration_seconds=1.0,
        sample_rate=16000,
        channels=1,
        sample_width_bytes=2,
        frame_count=16000,
    )

    activity = SpeechActivityResult(
        audio_samples=16000,
        speech_samples=8000,
        segment_count=1,
    )

    response = STTResponse(
        text="Hello",
        language="en",
        provider="multilingual",
        model="multilingual-v1",
        audio_metadata=metadata,
        processing_seconds=0.1,
        language_source="explicit",
        speech_samples=8000,
        segments=[],
    )

    provider = Mock()
    provider.transcribe.return_value = response

    return request, metadata, activity, provider


def test_silence_blocks_provider_initialization(context):

    request, metadata, activity, provider = context

    factory = Mock(return_value=provider)
    gate = Mock(side_effect=VoiceNoSpeechError())

    with pytest.raises(VoiceNoSpeechError):

        execute_trusted_multilingual(
            None,
            request,
            metadata,
            speech_gate=gate,
            provider_factory=factory,
        )

    gate.assert_called_once()
    factory.assert_not_called()
    provider.transcribe.assert_not_called()


def test_invalid_measurement_blocks_initialization(context):

    request, metadata, activity, provider = context

    factory = Mock(return_value=provider)

    with pytest.raises(VoiceResponseError):

        execute_trusted_multilingual(
            None,
            request,
            metadata,
            speech_gate=Mock(return_value=object()),
            provider_factory=factory,
        )

    factory.assert_not_called()
    provider.transcribe.assert_not_called()


def test_valid_speech_initializes_provider_once(context):

    request, metadata, activity, provider = context

    events = []

    def gate(*args):

        events.append("speech_validated")
        return activity

    def factory():

        events.append("provider_initialized")
        return provider

    response = execute_trusted_multilingual(
        None,
        request,
        metadata,
        speech_gate=gate,
        provider_factory=factory,
    )

    assert events == [
        "speech_validated",
        "provider_initialized",
    ]

    assert response.speech_samples == 8000

    provider.transcribe.assert_called_once_with(
        request,
        audio_metadata=metadata,
    )


def test_ambiguous_provider_configuration_rejected(context):

    request, metadata, activity, provider = context

    gate = Mock(return_value=activity)
    factory = Mock(return_value=provider)

    with pytest.raises(VoiceConfigurationError):

        execute_trusted_multilingual(
            provider,
            request,
            metadata,
            speech_gate=gate,
            provider_factory=factory,
        )

    gate.assert_not_called()
    factory.assert_not_called()


def test_missing_provider_rejected(context):

    request, metadata, activity, provider = context

    gate = Mock(return_value=activity)

    with pytest.raises(VoiceConfigurationError):

        execute_trusted_multilingual(
            None,
            request,
            metadata,
            speech_gate=gate,
        )

    gate.assert_not_called()


def test_factory_rejects_forged_voice_exception():

    class ForgedError(VoiceError):
        pass

    ForgedError.__module__ = VoiceError.__module__

    builder = Mock(side_effect=ForgedError())

    with pytest.raises(VoiceProviderError) as error:

        _initialize_provider(
            configuration=settings,
            builder=builder,
            expected_type=BaseSTTProvider,
        )

    assert type(error.value) is VoiceProviderError


def test_factory_removes_private_error_arguments():

    original = VoiceConfigurationError()
    original.args = ("private-provider-information",)

    builder = Mock(side_effect=original)

    with pytest.raises(VoiceConfigurationError) as error:

        _initialize_provider(
            configuration=settings,
            builder=builder,
            expected_type=BaseSTTProvider,
        )

    assert error.value is not original
    assert "private-provider" not in str(error.value)
