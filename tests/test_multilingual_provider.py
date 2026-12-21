"""Functional and security tests for multilingual STT routing."""

import io
import wave
import threading
import time

import pytest

from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceProviderError,
    VoiceRequestError,
    VoiceResponseError,
    VoiceResourceBusyError,
    VoiceTimeoutError,
    VoiceNoSpeechError,
)

from app.schemas.voice import (
    STTRequest,
    STTResponse,
    STTSegment,
)

from app.services.audio_validation import validate_wav_audio

from app.services.voice_deadline_context import (
    voice_deadline_context,
)

from app.services.voice_providers.stt_base import (
    BaseSTTProvider,
)

from app.services.voice_providers.language_routing import (
    resolve_explicit_language_route,
)

from app.services.voice_providers.multilingual_provider import (
    MultilingualSTTProvider,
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
            b"\x00\x20" * 16000
        )

    return buffer.getvalue()


@pytest.fixture
def metadata(configuration, audio_data):

    return validate_wav_audio(
        audio_data,
        configuration=configuration,
    )


def make_request(
    audio_data,
    language="en",
    timestamps=False,
):

    return STTRequest(
        audio_data=audio_data,
        audio_format="wav",
        language=language,
        include_timestamps=timestamps,
    )


class FakeProvider(BaseSTTProvider):

    def __init__(
        self,
        configuration,
        response_changes=None,
        hook=None,
    ):

        self.configuration = configuration
        self.response_changes = response_changes or {}
        self.hook = hook

    @property
    def provider_name(self):

        return self.configuration.voice_stt_provider

    def transcribe(
        self,
        request,
        *,
        audio_metadata,
    ):

        if self.hook is not None:

            self.hook()

        text = TEXTS[request.language]

        segments = []

        if request.include_timestamps:

            segments = [
                STTSegment(
                    text=text,
                    start_seconds=0.0,
                    end_seconds=1.0,
                )
            ]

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
                "segments": segments,
                **self.response_changes,
            }
        )


@pytest.mark.parametrize(
    "language,provider,model",
    [
        ("en", "faster_whisper", "base"),
        ("te", "indicconformer", "indicconformer-int8"),
        ("hi", "indicconformer", "indicconformer-int8"),
    ],
)
def test_language_routing(
    language,
    provider,
    model,
):

    route = resolve_explicit_language_route(language)

    assert route.language == language
    assert route.provider == provider
    assert route.model == model


@pytest.mark.parametrize(
    "language",
    [None, "", "fr", "EN", " te", True, 123],
)
def test_invalid_language_route(language):

    with pytest.raises(VoiceRequestError):

        resolve_explicit_language_route(language)


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_successful_transcription(
    configuration,
    audio_data,
    metadata,
    language,
):

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=FakeProvider,
        speech_gate=_accept_test_speech,
    )

    response = router.transcribe(
        make_request(audio_data, language),
        audio_metadata=metadata,
    )

    assert isinstance(response, STTResponse)

    assert response.text == TEXTS[language]
    assert response.language == language
    assert response.provider == "multilingual"
    assert response.model == "multilingual-v1"
    assert response.language_probability is None
    assert response.audio_metadata == metadata
    assert response.processing_seconds >= 0
    assert response.segments == []


def test_provider_reuse_and_switching(
    configuration,
    audio_data,
    metadata,
):

    builds = []

    def builder(child):

        builds.append(
            child.voice_stt_provider
        )

        return FakeProvider(child)

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=builder,
        speech_gate=_accept_test_speech,
    )

    assert builds == []
    assert router._active_provider is None

    for language in (
        "en", "en", "te", "hi", "te", "en"
    ):

        router.transcribe(
            make_request(audio_data, language),
            audio_metadata=metadata,
        )

    assert builds == [
        "faster_whisper",
        "indicconformer",
        "faster_whisper",
    ]

    assert configuration.voice_stt_provider == "multilingual"
    assert configuration.voice_stt_model == "multilingual-v1"


def test_missing_language_rejected_without_detector(
    configuration,
    audio_data,
    metadata,
):
    router = MultilingualSTTProvider(
        configuration,
        provider_builder=lambda child: FakeProvider(child),
        speech_gate=_accept_test_speech,
    )

    with pytest.raises(VoiceConfigurationError):
        router.transcribe(
            make_request(audio_data, None),
            audio_metadata=metadata,
        )


@pytest.mark.parametrize("language", ["te", "hi"])
def test_indic_timestamps_rejected(
    configuration,
    audio_data,
    metadata,
    language,
):

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=lambda _: pytest.fail(
            "Provider must not initialize"
        ),
        speech_gate=_accept_test_speech,
    )

    with pytest.raises(VoiceRequestError):

        router.transcribe(
            make_request(
                audio_data,
                language,
                timestamps=True,
            ),
            audio_metadata=metadata,
        )


def test_english_timestamps_preserved(
    configuration,
    audio_data,
    metadata,
):

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=FakeProvider,
        speech_gate=_accept_test_speech,
    )

    response = router.transcribe(
        make_request(
            audio_data,
            "en",
            timestamps=True,
        ),
        audio_metadata=metadata,
    )

    assert len(response.segments) == 1

    assert response.segments[0].text == response.text
    assert response.segments[0].start_seconds == 0.0
    assert response.segments[0].end_seconds == 1.0


@pytest.mark.parametrize(
    "changes",
    [
        {"provider": "untrusted"},
        {"model": "unknown"},
        {"language": "hi"},
        {"language_probability": 0.99},
    ],
)
def test_invalid_child_identity_rejected(
    configuration,
    audio_data,
    metadata,
    changes,
):

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=lambda child: FakeProvider(
            child,
            response_changes=changes,
        ),
        speech_gate=_accept_test_speech,
    )

    with pytest.raises(VoiceResponseError):

        router.transcribe(
            make_request(audio_data),
            audio_metadata=metadata,
        )


def test_no_speech_rejected(
    configuration,
    audio_data,
    metadata,
):

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=lambda child: FakeProvider(
            child,
            response_changes={"text": "..."},
        ),
        speech_gate=_accept_test_speech,
    )

    with pytest.raises(VoiceNoSpeechError):

        router.transcribe(
            make_request(audio_data),
            audio_metadata=metadata,
        )


def test_missing_requested_segments_rejected(
    configuration,
    audio_data,
    metadata,
):

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=lambda child: FakeProvider(
            child,
            response_changes={"segments": []},
        ),
        speech_gate=_accept_test_speech,
    )

    with pytest.raises(VoiceResponseError):

        router.transcribe(
            make_request(
                audio_data,
                timestamps=True,
            ),
            audio_metadata=metadata,
        )


def test_unsolicited_segments_rejected(
    configuration,
    audio_data,
    metadata,
):

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=lambda child: FakeProvider(
            child,
            response_changes={
                "segments": [
                    STTSegment(
                        text=TEXTS["en"],
                        start_seconds=0.0,
                        end_seconds=1.0,
                    )
                ]
            },
        ),
        speech_gate=_accept_test_speech,
    )

    with pytest.raises(VoiceResponseError):

        router.transcribe(
            make_request(audio_data),
            audio_metadata=metadata,
        )


def test_segment_text_mismatch_rejected(
    configuration,
    audio_data,
    metadata,
):

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=lambda child: FakeProvider(
            child,
            response_changes={
                "segments": [
                    STTSegment(
                        text="Different transcription",
                        start_seconds=0.0,
                        end_seconds=1.0,
                    )
                ]
            },
        ),
        speech_gate=_accept_test_speech,
    )

    with pytest.raises(VoiceResponseError):

        router.transcribe(
            make_request(
                audio_data,
                timestamps=True,
            ),
            audio_metadata=metadata,
        )


def test_invalid_provider_contract(
    configuration,
    audio_data,
    metadata,
):

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=lambda _: object(),
        speech_gate=_accept_test_speech,
    )

    with pytest.raises(VoiceConfigurationError):

        router.transcribe(
            make_request(audio_data),
            audio_metadata=metadata,
        )

    assert router._active_provider is None


def test_provider_identity_mismatch(
    configuration,
    audio_data,
    metadata,
):

    class WrongProvider(FakeProvider):

        @property
        def provider_name(self):

            return "untrusted"

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=WrongProvider,
        speech_gate=_accept_test_speech,
    )

    with pytest.raises(VoiceConfigurationError):

        router.transcribe(
            make_request(audio_data),
            audio_metadata=metadata,
        )


def test_builder_failure_recovery(
    configuration,
    audio_data,
    metadata,
):

    attempts = []

    def builder(child):

        attempts.append(True)

        if len(attempts) == 1:

            raise RuntimeError("PRIVATE_BUILDER_SECRET")

        return FakeProvider(child)

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=builder,
        speech_gate=_accept_test_speech,
    )

    with pytest.raises(VoiceProviderError) as captured:

        router.transcribe(
            make_request(audio_data),
            audio_metadata=metadata,
        )

    assert "PRIVATE_BUILDER_SECRET" not in str(
        captured.value
    )

    assert router._active_provider is None

    response = router.transcribe(
        make_request(audio_data),
        audio_metadata=metadata,
    )

    assert response.text == TEXTS["en"]


def test_inference_failure_recovery(
    configuration,
    audio_data,
    metadata,
):

    attempts = []

    def hook():

        attempts.append(True)

        if len(attempts) == 1:

            raise RuntimeError("PRIVATE_INFERENCE_SECRET")

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=lambda child: FakeProvider(
            child,
            hook=hook,
        ),
        speech_gate=_accept_test_speech,
    )

    with pytest.raises(VoiceProviderError) as captured:

        router.transcribe(
            make_request(audio_data),
            audio_metadata=metadata,
        )

    assert "PRIVATE_INFERENCE_SECRET" not in str(
        captured.value
    )

    response = router.transcribe(
        make_request(audio_data),
        audio_metadata=metadata,
    )

    assert response.text == TEXTS["en"]


@pytest.mark.parametrize("shared_router", [True, False])
def test_concurrency_protection(
    configuration,
    audio_data,
    metadata,
    shared_router,
):

    entered = threading.Event()
    release = threading.Event()
    errors = []

    def hook():

        entered.set()

        if not release.wait(timeout=10):

            raise RuntimeError("Synchronization failed")

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=lambda child: FakeProvider(
            child,
            hook=hook,
        ),
        speech_gate=_accept_test_speech,
    )

    competitor = (
        router
        if shared_router
        else MultilingualSTTProvider(
            configuration,
            provider_builder=FakeProvider,
            speech_gate=_accept_test_speech,
        )
    )

    def worker():

        try:

            router.transcribe(
                make_request(audio_data),
                audio_metadata=metadata,
            )

        except Exception as error:

            errors.append(error)

    thread = threading.Thread(
        target=worker,
        daemon=True,
    )

    thread.start()

    try:

        assert entered.wait(timeout=5)

        with pytest.raises(VoiceResourceBusyError):

            competitor.transcribe(
                make_request(audio_data),
                audio_metadata=metadata,
            )

    finally:

        release.set()
        thread.join(timeout=10)

    assert not thread.is_alive()
    assert errors == []

    response = competitor.transcribe(
        make_request(audio_data),
        audio_metadata=metadata,
    )

    assert response.text == TEXTS["en"]


def test_inherited_deadline_and_recovery(
    configuration,
    audio_data,
    metadata,
):

    def hook():

        time.sleep(0.15)

    router = MultilingualSTTProvider(
        configuration,
        provider_builder=lambda child: FakeProvider(
            child,
            hook=hook,
        ),
        speech_gate=_accept_test_speech,
    )

    with pytest.raises(VoiceTimeoutError):

        with voice_deadline_context.activate(
            timeout_seconds=0.1,
        ):

            with pytest.raises(VoiceTimeoutError):

                router.transcribe(
                    make_request(audio_data),
                    audio_metadata=metadata,
                )

    response = router.transcribe(
        make_request(audio_data),
        audio_metadata=metadata,
    )

    assert response.text == TEXTS["en"]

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
