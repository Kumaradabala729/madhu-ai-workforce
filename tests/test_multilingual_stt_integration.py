"""Factory and transcription service integration tests."""

import io
import wave

import pytest

from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    VoiceDisabledError,
    VoiceRequestError,
    VoiceResponseError,
    VoiceQualityReviewRequiredError,
    VoiceQualityRejectedError,
)

from app.schemas.voice import STTRequest, STTResponse

from app.services.transcription_service import (
    TranscriptionService,
)

from app.services.voice_providers.factory import (
    create_stt_provider,
)

from app.services.voice_providers.stt_base import (
    BaseSTTProvider,
)

from app.services.voice_providers.multilingual_provider import (
    MultilingualSTTProvider,
)


MODELS = {
    "faster_whisper": "base",
    "indicconformer": "indicconformer-int8",
    "multilingual": "multilingual-v1",
}


TEXTS = {
    "en": "Hello, what is the course fee?",
    "te": (
        "\u0c28\u0c2e\u0c38\u0c4d"
        "\u0c15\u0c3e\u0c30\u0c02"
    ),
    "hi": (
        "\u0928\u092e\u0938"
        "\u094d\u0924\u0947"
    ),
}


def make_configuration(
    provider="multilingual",
    **changes,
):

    return Settings.model_validate({
        **settings.model_dump(),
        "voice_enabled": True,
        "voice_stt_enabled": True,
        "voice_tts_enabled": False,
        "voice_stt_provider": provider,
        "voice_stt_model": MODELS[provider],
        "voice_stt_device": "cpu",
        "voice_stt_compute_type": "int8",
        "voice_sample_rate": 16000,
        "voice_max_concurrent_requests": 1,
        "voice_stt_timeout_seconds": 60,
        **changes,
    })


@pytest.fixture
def audio_data():

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:

        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)

        audio.writeframes(
            b"\x00\x20" * 16000
        )

    return buffer.getvalue()


def make_request(audio_data, language="en"):

    return STTRequest(
        audio_data=audio_data,
        audio_format="wav",
        language=language,
        include_timestamps=False,
    )


class FakeChildProvider(BaseSTTProvider):

    def __init__(
        self,
        configuration,
        text_override=None,
        changes=None,
    ):

        self.configuration = configuration
        self.text_override = text_override
        self.changes = changes or {}

    @property
    def provider_name(self):

        return self.configuration.voice_stt_provider

    def transcribe(
        self,
        request,
        *,
        audio_metadata,
    ):

        text = (
            TEXTS[request.language]
            if self.text_override is None
            else self.text_override
        )

        return STTResponse(
            **{
                "text": text,
                "language": request.language,
                "language_probability": None,
                "provider": self.provider_name,
                "model": (
                    self.configuration.voice_stt_model
                ),
                "audio_metadata": audio_metadata,
                "processing_seconds": 0.01,
                "segments": [],
                **self.changes,
            }
        )


def make_service(
    configuration,
    text_override=None,
    changes=None,
):

    def router_builder(parent):

        return MultilingualSTTProvider(
            parent,
            provider_builder=lambda child: (
                FakeChildProvider(
                    child,
                    text_override=text_override,
                    changes=changes,
                )
            ),
            speech_gate=_accept_test_speech,
        )

    return TranscriptionService(
        configuration=configuration,
        provider_builder=router_builder,
        speech_gate=_accept_test_speech,
    )


@pytest.mark.parametrize(
    "provider",
    list(MODELS),
)
def test_registered_provider_construction(provider):

    configuration = make_configuration(provider)

    instance = create_stt_provider(configuration)

    assert isinstance(instance, BaseSTTProvider)
    assert instance.provider_name == provider

    if provider == "multilingual":

        assert instance._active_provider is None

    else:

        assert instance._model is None


@pytest.mark.parametrize(
    "provider",
    list(MODELS),
)
def test_disabled_provider_rejected(provider):

    configuration = make_configuration(
        provider,
        voice_enabled=False,
        voice_stt_enabled=False,
    )

    with pytest.raises(VoiceDisabledError):

        create_stt_provider(configuration)


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_complete_service_execution(
    audio_data,
    language,
):

    configuration = make_configuration()

    service = make_service(configuration)

    response = service.transcribe(
        make_request(audio_data, language)
    )

    assert isinstance(response, STTResponse)

    assert response.text == TEXTS[language]
    assert response.language == language
    assert response.provider == "multilingual"
    assert response.model == "multilingual-v1"
    assert response.language_probability is None
    assert response.segments == []

    assert response.audio_metadata.sample_rate == 16000
    assert response.audio_metadata.channels == 1


def test_service_provider_reuse_and_switching(
    audio_data,
):

    router_builds = []
    child_builds = []

    def child_builder(configuration):

        child_builds.append(
            configuration.voice_stt_provider
        )

        return FakeChildProvider(configuration)

    def router_builder(configuration):

        router_builds.append(True)

        return MultilingualSTTProvider(
            configuration,
            provider_builder=child_builder,
            speech_gate=_accept_test_speech,
        )

    service = TranscriptionService(
        configuration=make_configuration(),
        provider_builder=router_builder,
        speech_gate=_accept_test_speech,
    )

    for language in (
        "en", "en", "te", "hi", "te", "en"
    ):

        response = service.transcribe(
            make_request(audio_data, language)
        )

        assert response.language == language
        assert response.text == TEXTS[language]

    assert len(router_builds) == 1

    assert child_builds == [
        "faster_whisper",
        "indicconformer",
        "faster_whisper",
    ]


@pytest.mark.parametrize(
    "language",
    ["te", "hi"],
)
def test_quality_gate_rejects_script_mismatch(
    audio_data,
    language,
):

    service = make_service(
        make_configuration(),
        text_override=(
            "This transcription contains only English words"
        ),
    )

    with pytest.raises(
        VoiceQualityReviewRequiredError
    ):

        service.transcribe(
            make_request(audio_data, language)
        )


def test_quality_gate_rejects_repetition(
    audio_data,
):

    service = make_service(
        make_configuration(),
        text_override="hello " * 30,
    )

    with pytest.raises(
        VoiceQualityRejectedError
    ):

        service.transcribe(
            make_request(audio_data)
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"provider": "untrusted"},
        {"model": "unknown"},
        {"language": "hi"},
        {"language_probability": 0.99},
    ],
)
def test_child_identity_protection(
    audio_data,
    changes,
):

    service = make_service(
        make_configuration(),
        changes=changes,
    )

    with pytest.raises(VoiceResponseError):

        service.transcribe(
            make_request(audio_data)
        )


def test_missing_language_fails_closed(audio_data):
    service = make_service(
        make_configuration()
    )

    with pytest.raises(VoiceConfigurationError):
        service.transcribe(
            make_request(audio_data, None)
        )


def test_disabled_service_rejected(
    audio_data,
):

    configuration = make_configuration(
        voice_enabled=False,
        voice_stt_enabled=False,
    )

    service = make_service(configuration)

    with pytest.raises(VoiceDisabledError):

        service.transcribe(
            make_request(audio_data)
        )

from app.core.voice_exceptions import VoiceConfigurationError


def _accept_test_speech(request, metadata):

    from app.services.voice_activity_detection import (
        SpeechActivityResult,
    )

    return SpeechActivityResult(
        audio_samples=metadata.frame_count,
        speech_samples=metadata.frame_count,
        segment_count=1,
    )
