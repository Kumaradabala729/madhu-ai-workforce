"""Automatic multilingual routing tests."""

import io
import wave
import struct

import pytest

from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    VoiceRequestError,
    VoiceResponseError,
    VoiceQualityReviewRequiredError,
)

from app.schemas.voice import (
    STTRequest,
    STTResponse,
)

from app.services.audio_validation import validate_wav_audio

from app.services.transcription_service import (
    TranscriptionService,
)

from app.services.voice_providers.stt_base import (
    BaseSTTProvider,
)

from app.services.voice_providers.multilingual_provider import (
    MultilingualSTTProvider,
)

from app.services.voice_providers.language_detection_policy import (
    LanguageDetectionResult,
)


TEXTS = {
    "en": "Hello, what is the course fee?",
    "te": "\u0c28\u0c2e\u0c38\u0c4d\u0c15\u0c3e\u0c30\u0c02",
    "hi": "\u0928\u092e\u0938\u094d\u0924\u0947",
}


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


class FakeProvider(BaseSTTProvider):

    def __init__(
        self,
        configuration,
        detection,
        events,
    ):

        self.configuration = configuration
        self.detection = detection
        self.events = events

    @property
    def provider_name(self):

        return self.configuration.voice_stt_provider

    def detect_language(
        self,
        request,
        *,
        audio_metadata,
    ):

        self.events.append(
            ("detect", self.provider_name)
        )

        assert self.provider_name == "faster_whisper"
        assert request.language is None
        assert request.conversation_language is None


        if isinstance(self.detection, Exception):
            raise self.detection

        return self.detection

    def transcribe(
        self,
        request,
        *,
        audio_metadata,
    ):

        self.events.append(
            (
                "transcribe",
                self.provider_name,
                request.language,
            )
        )

        assert request.audio_format == "wav"
        assert request.conversation_language is None


        return STTResponse(
            text=TEXTS[request.language],
            language=request.language,
            language_probability=None,
            provider=self.provider_name,
            model=self.configuration.voice_stt_model,
            audio_metadata=audio_metadata,
            processing_seconds=0.01,
            segments=[],
        )


def make_router(
    configuration,
    detection,
    events,
):

    def builder(child):

        events.append(
            ("build", child.voice_stt_provider)
        )

        return FakeProvider(
            child,
            detection,
            events,
        )

    return MultilingualSTTProvider(
        configuration,
        provider_builder=builder,
        speech_gate=_accept_test_speech,
    )


@pytest.mark.parametrize(
    "language,provider",
    [
        ("en", "faster_whisper"),
        ("te", "indicconformer"),
        ("hi", "indicconformer"),
    ],
)
def test_automatic_routing(
    configuration,
    audio_data,
    language,
    provider,
):

    events = []

    router = make_router(
        configuration,
        LanguageDetectionResult(
            language=language,
            probability=0.9,
            margin=0.8,
        ),
        events,
    )

    request = STTRequest(
        audio_data=audio_data,
        language=None,
    )

    metadata = validate_wav_audio(
        audio_data,
        configuration=configuration,
    )

    response = router.transcribe(
        request,
        audio_metadata=metadata,
    )

    assert response.language == language
    assert response.language_probability == 0.9
    assert response.provider == "multilingual"
    assert response.model == "multilingual-v1"
    assert response.audio_metadata == metadata

    assert request.language is None

    assert events.count(
        ("detect", "faster_whisper")
    ) == 1

    assert events[-1] == (
        "transcribe",
        provider,
        language,
    )

    assert events.count(
        ("build", "faster_whisper")
    ) == 1


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_explicit_language_bypasses_detection(
    configuration,
    audio_data,
    language,
):

    events = []

    router = make_router(
        configuration,
        VoiceQualityReviewRequiredError(),
        events,
    )

    response = router.transcribe(
        STTRequest(
            audio_data=audio_data,
            language=language,
        ),
        audio_metadata=validate_wav_audio(
            audio_data,
            configuration=configuration,
        ),
    )

    assert response.language == language
    assert response.language_probability is None

    assert not any(
        event[0] == "detect"
        for event in events
    )


@pytest.mark.parametrize(
    "detection",
    [
        None,
        {"language": "en"},
        LanguageDetectionResult("fr", 0.9, 0.8),
        LanguageDetectionResult("en", 0.4, 0.3),
        LanguageDetectionResult("en", 0.9, 0.1),
        LanguageDetectionResult("en", True, 0.8),
        LanguageDetectionResult("en", float("nan"), 0.8),
        LanguageDetectionResult("en", 0.9, float("inf")),
        LanguageDetectionResult("en", 0.9, 0.95),
    ],
)
def test_invalid_detection_blocks_transcription(
    configuration,
    audio_data,
    detection,
):

    events = []

    router = make_router(
        configuration,
        detection,
        events,
    )

    with pytest.raises(VoiceResponseError):

        router.transcribe(
            STTRequest(audio_data=audio_data),
            audio_metadata=validate_wav_audio(
                audio_data,
                configuration=configuration,
            ),
        )

    assert not any(
        event[0] == "transcribe"
        for event in events
    )


def test_uncertain_detection_requires_clarification(
    configuration,
    audio_data,
):

    events = []

    router = make_router(
        configuration,
        VoiceQualityReviewRequiredError(),
        events,
    )

    with pytest.raises(
        VoiceQualityReviewRequiredError
    ):

        router.transcribe(
            STTRequest(audio_data=audio_data),
            audio_metadata=validate_wav_audio(
                audio_data,
                configuration=configuration,
            ),
        )

    assert not any(
        event[0] == "transcribe"
        for event in events
    )


@pytest.mark.parametrize(
    "language",
    ["te", "hi"],
)
def test_automatic_indic_timestamps_rejected(
    configuration,
    audio_data,
    language,
):

    events = []

    router = make_router(
        configuration,
        LanguageDetectionResult(language, 0.9, 0.8),
        events,
    )

    with pytest.raises(VoiceRequestError):

        router.transcribe(
            STTRequest(
                audio_data=audio_data,
                include_timestamps=True,
            ),
            audio_metadata=validate_wav_audio(
                audio_data,
                configuration=configuration,
            ),
        )

    assert not any(
        event[0] == "transcribe"
        for event in events
    )


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_service_automatic_routing(
    configuration,
    audio_data,
    language,
):

    events = []

    service = TranscriptionService(
        configuration=configuration,
        provider_builder=lambda parent: make_router(
            parent,
            LanguageDetectionResult(language, 0.9, 0.8),
            events,
        ),
        speech_gate=_accept_test_speech,
    )

    response = service.transcribe(
        STTRequest(audio_data=audio_data)
    )

    assert response.language == language
    assert response.language_probability == 0.9
    assert response.text == TEXTS[language]


def test_service_clarification_propagates(
    configuration,
    audio_data,
):

    events = []

    service = TranscriptionService(
        configuration=configuration,
        provider_builder=lambda parent: make_router(
            parent,
            VoiceQualityReviewRequiredError(),
            events,
        ),
        speech_gate=_accept_test_speech,
    )

    with pytest.raises(
        VoiceQualityReviewRequiredError
    ):

        service.transcribe(
            STTRequest(audio_data=audio_data)
        )

    assert not any(
        event[0] == "transcribe"
        for event in events
    )


def _accept_test_speech(request, metadata):

    from app.services.voice_activity_detection import (
        SpeechActivityResult,
    )

    return SpeechActivityResult(
        audio_samples=metadata.frame_count,
        speech_samples=metadata.frame_count,
        segment_count=1,
    )


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_context_short_speech_routing(
    configuration,
    audio_data,
    language,
):

    events = []

    router = make_router(
        configuration,
        VoiceQualityReviewRequiredError(),
        events,
    )

    request = STTRequest(
        audio_data=audio_data,
        conversation_language=language,
    )

    response = router.transcribe(
        request,
        audio_metadata=validate_wav_audio(
            audio_data,
            configuration=configuration,
        ),
    )

    assert response.language == language
    assert response.language_probability is None
    assert response.text == TEXTS[language]

    assert request.language is None
    assert request.conversation_language == language

    assert not any(
        event[0] == "detect"
        for event in events
    )


@pytest.mark.parametrize(
    "language,context",
    [
        ("en", "te"),
        ("te", "hi"),
        ("hi", "en"),
    ],
)
def test_context_explicit_language_priority(
    configuration,
    audio_data,
    language,
    context,
):

    events = []

    router = make_router(
        configuration,
        VoiceQualityReviewRequiredError(),
        events,
    )

    response = router.transcribe(
        STTRequest(
            audio_data=audio_data,
            language=language,
            conversation_language=context,
        ),
        audio_metadata=validate_wav_audio(
            audio_data,
            configuration=configuration,
        ),
    )

    assert response.language == language
    assert response.language_probability is None

    assert not any(
        event[0] == "detect"
        for event in events
    )


@pytest.mark.parametrize(
    "speech_samples,expected,probability",
    [
        (23999, "te", None),
        (24000, "te", None),
        (24001, "hi", 0.9),
        (32000, "hi", 0.9),
    ],
)
def test_context_duration_boundary(
    configuration,
    speech_samples,
    expected,
    probability,
):

    from app.services.voice_activity_detection import (
        SpeechActivityResult,
    )

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:

        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)

        audio.writeframes(
            struct.pack("<h", 8192) * 32000
        )

    data = buffer.getvalue()

    events = []

    router = make_router(
        configuration,
        LanguageDetectionResult("hi", 0.9, 0.8),
        events,
    )

    router._speech_gate = lambda request, metadata: (
        SpeechActivityResult(
            metadata.frame_count,
            speech_samples,
            1,
        )
    )

    response = router.transcribe(
        STTRequest(
            audio_data=data,
            conversation_language="te",
        ),
        audio_metadata=validate_wav_audio(
            data,
            configuration=configuration,
        ),
    )

    assert response.language == expected
    assert response.language_probability == probability

    assert sum(
        event[0] == "detect"
        for event in events
    ) == int(speech_samples > 24000)


def test_context_does_not_leak_between_requests(
    configuration,
    audio_data,
):

    events = []

    router = make_router(
        configuration,
        VoiceQualityReviewRequiredError(),
        events,
    )

    metadata = validate_wav_audio(
        audio_data,
        configuration=configuration,
    )

    for language in ("te", "hi", "en", "te"):

        response = router.transcribe(
            STTRequest(
                audio_data=audio_data,
                conversation_language=language,
            ),
            audio_metadata=metadata,
        )

        assert response.language == language

    with pytest.raises(
        VoiceQualityReviewRequiredError
    ):

        router.transcribe(
            STTRequest(audio_data=audio_data),
            audio_metadata=metadata,
        )

    assert not router._request_lock.locked()


@pytest.mark.parametrize(
    "language",
    ["te", "hi"],
)
def test_context_indic_timestamps_rejected(
    configuration,
    audio_data,
    language,
):

    events = []

    router = make_router(
        configuration,
        VoiceQualityReviewRequiredError(),
        events,
    )

    with pytest.raises(VoiceRequestError):

        router.transcribe(
            STTRequest(
                audio_data=audio_data,
                conversation_language=language,
                include_timestamps=True,
            ),
            audio_metadata=validate_wav_audio(
                audio_data,
                configuration=configuration,
            ),
        )

    assert events == []


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_context_complete_service_execution(
    configuration,
    audio_data,
    language,
):

    events = []

    service = TranscriptionService(
        configuration=configuration,
        provider_builder=lambda parent: make_router(
            parent,
            VoiceQualityReviewRequiredError(),
            events,
        ),
        speech_gate=_accept_test_speech,
    )

    response = service.transcribe(
        STTRequest(
            audio_data=audio_data,
            conversation_language=language,
        )
    )

    assert response.language == language
    assert response.language_probability is None
    assert response.text == TEXTS[language]

    assert not any(
        event[0] == "detect"
        for event in events
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"language_source": None},
        {"language_source": "explicit"},
        {"language_source": "automatic"},
        {"speech_samples": None},
        {"speech_samples": 3999},
        {"speech_samples": 16001},
        {"language": "hi"},
        {"language_probability": 0.99},
    ],
)
def test_forged_routing_provenance(
    configuration,
    audio_data,
    changes,
):

    events = []

    router = make_router(
        configuration,
        VoiceQualityReviewRequiredError(),
        events,
    )

    request = STTRequest(
        audio_data=audio_data,
        conversation_language="te",
    )

    metadata = validate_wav_audio(
        audio_data,
        configuration=configuration,
    )

    response = router.transcribe(
        request,
        audio_metadata=metadata,
    )

    forged = response.model_copy(
        update=changes,
    )

    with pytest.raises(VoiceResponseError):

        TranscriptionService._validate_response(
            forged,
            request=request,
            audio_metadata=metadata,
            configuration=configuration,
        )


@pytest.mark.parametrize(
    "probability",
    [None, 0.0, 0.5, 0.749999],
)
def test_automatic_provenance_requires_confidence(
    configuration,
    audio_data,
    probability,
):

    events = []

    router = make_router(
        configuration,
        LanguageDetectionResult("en", 0.9, 0.8),
        events,
    )

    request = STTRequest(
        audio_data=audio_data,
    )

    metadata = validate_wav_audio(
        audio_data,
        configuration=configuration,
    )

    response = router.transcribe(
        request,
        audio_metadata=metadata,
    )

    forged = response.model_copy(
        update={
            "language_probability": probability,
        },
    )

    with pytest.raises(VoiceResponseError):

        TranscriptionService._validate_response(
            forged,
            request=request,
            audio_metadata=metadata,
            configuration=configuration,
        )


@pytest.mark.parametrize(
    "explicit,context,expected_source",
    [
        ("en", "te", "explicit"),
        (None, "te", "conversation"),
        (None, None, "automatic"),
    ],
)
def test_valid_routing_provenance(
    configuration,
    audio_data,
    explicit,
    context,
    expected_source,
):

    events = []

    service = TranscriptionService(
        configuration=configuration,
        provider_builder=lambda parent: make_router(
            parent,
            LanguageDetectionResult("en", 0.9, 0.8),
            events,
        ),
        speech_gate=_accept_test_speech,
    )

    response = service.transcribe(
        STTRequest(
            audio_data=audio_data,
            language=explicit,
            conversation_language=context,
        )
    )

    assert response.language_source == expected_source
    assert response.speech_samples == 16000

    if expected_source == "automatic":

        assert response.language_probability == 0.9

    else:

        assert response.language_probability is None


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_service_owned_speech_measurement(
    configuration,
    audio_data,
    language,
):

    from unittest.mock import Mock

    from app.services.voice_activity_detection import (
        SpeechActivityResult,
    )

    events = []

    gate = Mock(
        return_value=SpeechActivityResult(
            16000,
            8000,
            1,
        )
    )

    router = make_router(
        configuration,
        VoiceQualityReviewRequiredError(),
        events,
    )

    def forbidden_gate(*args, **kwargs):

        pytest.fail(
            "Router repeated speech measurement"
        )

    router._speech_gate = forbidden_gate

    service = TranscriptionService(
        configuration=configuration,
        provider_builder=lambda parent: router,
        speech_gate=gate,
    )

    response = service.transcribe(
        STTRequest(
            audio_data=audio_data,
            conversation_language=language,
        )
    )

    assert response.language == language
    assert response.language_source == "conversation"
    assert response.speech_samples == 8000

    assert gate.call_count == 1

    assert not any(
        event[0] == "detect"
        for event in events
    )


@pytest.mark.parametrize(
    "samples",
    [3999, 4000, 7999, 8001, 16000, None],
)
def test_service_rejects_forged_measurement(
    configuration,
    audio_data,
    samples,
):

    from app.services.voice_activity_detection import (
        SpeechActivityResult,
    )

    from app.services.voice_speech_context import (
        get_speech_measurement,
    )

    events = []

    router = make_router(
        configuration,
        VoiceQualityReviewRequiredError(),
        events,
    )

    original = router.transcribe

    def forged_transcribe(request, *, audio_metadata):

        response = original(
            request,
            audio_metadata=audio_metadata,
        )

        return response.model_copy(
            update={"speech_samples": samples}
        )

    router.transcribe = forged_transcribe

    service = TranscriptionService(
        configuration=configuration,
        provider_builder=lambda parent: router,
        speech_gate=lambda request, metadata: (
            SpeechActivityResult(
                metadata.frame_count,
                8000,
                1,
            )
        ),
    )

    request = STTRequest(
        audio_data=audio_data,
        conversation_language="te",
    )

    with pytest.raises(VoiceResponseError):

        service.transcribe(request)

    metadata = validate_wav_audio(
        audio_data,
        configuration=configuration,
    )

    assert get_speech_measurement(
        request,
        metadata,
    ) is None

    assert not service._request_lock.locked()


@pytest.mark.parametrize(
    "language",
    [None, "en", "te", "hi"],
)
def test_service_no_speech_blocks_inference(
    configuration,
    audio_data,
    language,
):

    from app.core.voice_exceptions import (
        VoiceNoSpeechError,
    )

    events = []

    router = make_router(
        configuration,
        VoiceQualityReviewRequiredError(),
        events,
    )

    def reject_speech(request, metadata):

        raise VoiceNoSpeechError()

    service = TranscriptionService(
        configuration=configuration,
        provider_builder=lambda parent: router,
        speech_gate=reject_speech,
    )

    with pytest.raises(VoiceNoSpeechError):

        service.transcribe(
            STTRequest(
                audio_data=audio_data,
                language=language,
            )
        )

    assert events == []
    assert not service._request_lock.locked()


def test_service_invalid_speech_gate(configuration):

    from app.core.voice_exceptions import (
        VoiceConfigurationError,
    )

    with pytest.raises(VoiceConfigurationError):

        TranscriptionService(
            configuration=configuration,
            speech_gate="invalid",
        )
