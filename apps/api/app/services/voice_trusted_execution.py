from typing import Callable, Optional

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceResponseError,
)

from app.schemas.voice import (
    STTRequest,
    STTResponse,
    AudioMetadata,
)

from app.services.voice_activity_detection import (
    require_wav_speech,
    validate_speech_activity_result,
)

from app.services.voice_speech_context import (
    activate_speech_measurement,
)

from app.services.voice_deadline_context import (
    voice_deadline_context,
)


def execute_trusted_multilingual(
    provider,
    request: STTRequest,
    metadata: AudioMetadata,
    *,
    speech_gate: Optional[Callable] = None,
    provider_factory: Optional[Callable] = None,
) -> STTResponse:

    voice_deadline_context.checkpoint()

    if speech_gate is not None and not callable(speech_gate):
        raise VoiceConfigurationError()

    if provider_factory is not None:

        if provider is not None or not callable(provider_factory):
            raise VoiceConfigurationError()

    elif provider is None:

        raise VoiceConfigurationError()

    gate = (
        speech_gate
        if speech_gate is not None
        else require_wav_speech
    )

    activity = gate(request, metadata)

    voice_deadline_context.checkpoint()

    activity = validate_speech_activity_result(
        activity,
        audio_samples=metadata.frame_count,
    )

    expected_samples = activity.speech_samples


    if provider_factory is not None:

        voice_deadline_context.checkpoint()

        provider = provider_factory()

        voice_deadline_context.checkpoint()

    if provider is None:
        raise VoiceConfigurationError()

    with activate_speech_measurement(
        request,
        metadata,
        activity,
    ):

        response = provider.transcribe(
            request,
            audio_metadata=metadata,
        )

        voice_deadline_context.checkpoint()

        if not isinstance(response, STTResponse):
            raise VoiceResponseError()

        if (
            type(response.speech_samples) is not int
            or response.speech_samples != expected_samples
        ):
            raise VoiceResponseError()

    voice_deadline_context.checkpoint()

    return response
