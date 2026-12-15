
"""
Integration regression tests for meaningful speech
transcription validation.

Verifies provider-level and service-level protection,
multilingual acceptance, decoder cleanup, model reuse,
exception privacy and runtime recovery.

No real speech model, database or network is required.
"""

import io
import wave
import traceback

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    VoiceNoSpeechError,
)

from app.schemas.voice import (
    STTRequest,
    STTResponse,
    STTSegment,
)

from app.services.audio_validation import (
    validate_wav_audio,
)

from app.services.transcription_service import (
    TranscriptionService,
)

from app.services.voice_providers import (
    BaseSTTProvider,
)

from app.services.voice_providers.faster_whisper_provider import (
    FasterWhisperSTTProvider,
)

from app.services.voice_runtime import (
    voice_runtime,
)

from app.services.voice_deadline_context import (
    voice_deadline_context,
)


# --------------------------------------------------
# TEST CONSTANTS
# --------------------------------------------------


INVALID_TRANSCRIPTIONS = (
    "\u06d4",
    "...",
    "!!!???",
    "\u0964\u0965",
    "\u200b",
    "\u200d",
    "\ufeff",
    "\u0301",
    "\u0c3e",
    "\u093e",
    "\U0001f600",
    "\U0001f600\U0001f525",
    "$\u20b9",
    "+=-",
    "!\u200b\u06d4",
)


VALID_TRANSCRIPTIONS = (
    ("en", "Hello!"),
    ("en", "Welcome to MADHU."),
    ("en", "12345"),
    ("en", "A"),
    ("en", "Hello \U0001f600"),
    (
        "te",
        "\u0c28\u0c2e\u0c38\u0c4d"
        "\u0c15\u0c3e\u0c30\u0c02",
    ),
    ("te", "\u0c15\u0c3e"),
    ("te", "\u0c67\u0c68\u0c69"),
    (
        "hi",
        "\u0928\u092e\u0938\u094d"
        "\u0915\u093e\u0930",
    ),
    ("hi", "\u0915\u093e"),
    ("hi", "\u0967\u0968\u0969"),
    ("en", "Hello \u0c05 \u0905"),
)


# --------------------------------------------------
# SAFETY HELPERS
# --------------------------------------------------


def assert_runtime_idle():

    assert not voice_runtime.is_busy
    assert voice_runtime.active_count == 0
    assert not voice_runtime.owned_by_current_thread

    assert not voice_deadline_context.is_active
    assert voice_deadline_context.current is None


def assert_runtime_owned():

    assert voice_runtime.is_busy
    assert voice_runtime.active_count == 1
    assert voice_runtime.owned_by_current_thread

    assert voice_deadline_context.is_active
    assert voice_deadline_context.current is not None


def assert_global_safety():

    assert settings.voice_enabled is False
    assert settings.voice_stt_enabled is False
    assert settings.voice_tts_enabled is False
    assert settings.llm_enabled is False


@pytest.fixture(autouse=True)
def verify_safety():

    assert_runtime_idle()
    assert_global_safety()

    yield

    assert_runtime_idle()
    assert_global_safety()


# --------------------------------------------------
# CONFIGURATION AND AUDIO FIXTURES
# --------------------------------------------------


@pytest.fixture
def configuration():

    values = settings.model_dump()

    values.update(
        voice_enabled=True,
        voice_stt_enabled=True,
        voice_tts_enabled=False,
        voice_stt_provider="faster_whisper",
        voice_stt_model="base",
        voice_stt_device="cpu",
        voice_stt_compute_type="int8",
        voice_stt_cpu_threads=2,
        voice_max_concurrent_requests=1,
        voice_stt_timeout_seconds=60.0,
    )

    return Settings.model_validate(values)


@pytest.fixture
def audio_data():

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as output:

        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)

        output.writeframes(
            b"\x00\x00" * 32000
        )

    return buffer.getvalue()


@pytest.fixture
def audio_metadata(
    configuration,
    audio_data,
):

    return validate_wav_audio(
        audio_data,
        configuration=configuration,
    )


def make_request(
    audio_data,
    language="en",
    include_timestamps=True,
):

    return STTRequest(
        audio_data=audio_data,
        audio_format="wav",
        language=language,
        include_timestamps=include_timestamps,
    )


# --------------------------------------------------
# CONTROLLED DECODER
# --------------------------------------------------


class ControlledDecoder:

    def __init__(self, segments):

        self._segments = iter(segments)

        self.close_count = 0

        self.next_count = 0

    def __iter__(self):

        assert_runtime_owned()

        return self

    def __next__(self):

        assert_runtime_owned()

        self.next_count += 1

        return next(self._segments)

    def close(self):

        assert_runtime_owned()

        self.close_count += 1


def make_raw_segments(texts):

    return [
        SimpleNamespace(
            text=text,
            start=index * 0.5,
            end=(index + 1) * 0.5,
        )
        for index, text in enumerate(texts)
    ]


def make_provider(
    configuration,
    transcripts,
    language="en",
):

    decoders = []

    pending = iter(transcripts)

    def transcribe(*args, **kwargs):

        assert_runtime_owned()

        texts = next(pending)

        decoder = ControlledDecoder(
            make_raw_segments(texts)
        )

        decoders.append(decoder)

        info = SimpleNamespace(
            language=language,
            language_probability=0.95,
        )

        return decoder, info

    model = Mock()

    model.transcribe.side_effect = transcribe

    loader = Mock(return_value=model)

    provider = FasterWhisperSTTProvider(
        configuration=configuration,
        model_loader=loader,
    )

    return provider, model, loader, decoders


def make_service(
    configuration,
    provider,
):

    builder = Mock(
        return_value=provider,
    )

    service = TranscriptionService(
        configuration=configuration,
        provider_builder=builder,
    )

    return service, builder


# --------------------------------------------------
# INDEPENDENT SERVICE RESPONSE PROVIDER
# --------------------------------------------------


class StaticResponseProvider(BaseSTTProvider):

    def __init__(self, responses):

        self._responses = iter(responses)

        self.call_count = 0

    @property
    def provider_name(self):

        return "faster_whisper"

    def transcribe(
        self,
        request,
        *,
        audio_metadata,
    ):

        assert_runtime_owned()

        self.call_count += 1

        return next(self._responses)


def make_response(
    text,
    metadata,
    language="en",
    include_timestamps=True,
):

    segments = []

    if include_timestamps:

        segments.append(
            STTSegment(
                start_seconds=0.0,
                end_seconds=1.0,
                text=text,
            )
        )

    return STTResponse(
        text=text,
        language=language,
        language_probability=None,
        provider="faster_whisper",
        model="base",
        audio_metadata=metadata,
        processing_seconds=0.1,
        segments=segments,
    )


# --------------------------------------------------
# SAFE ERROR VERIFICATION
# --------------------------------------------------


def assert_safe_no_speech(error):

    assert type(error) is VoiceNoSpeechError

    assert error.error_code == "voice_no_speech"

    assert (
        str(error)
        == VoiceNoSpeechError.default_message
    )


# --------------------------------------------------
# DIRECT PROVIDER REJECTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "text",
    INVALID_TRANSCRIPTIONS,
)
@pytest.mark.parametrize(
    "include_timestamps",
    (True, False),
)
def test_provider_rejects_non_meaningful_text(
    configuration,
    audio_data,
    audio_metadata,
    text,
    include_timestamps,
):

    provider, model, loader, decoders = (
        make_provider(
            configuration,
            [(text,)],
        )
    )

    request = make_request(
        audio_data,
        include_timestamps=include_timestamps,
    )

    with pytest.raises(
        VoiceNoSpeechError,
    ) as captured:

        provider.transcribe(
            request,
            audio_metadata=audio_metadata,
        )

    assert_safe_no_speech(captured.value)

    assert loader.call_count == 1

    assert model.transcribe.call_count == 1

    assert len(decoders) == 1

    assert decoders[0].close_count == 1

    assert_runtime_idle()


# --------------------------------------------------
# COMPLETE SERVICE AND PROVIDER PIPELINE
# --------------------------------------------------


@pytest.mark.parametrize(
    "text",
    INVALID_TRANSCRIPTIONS,
)
@pytest.mark.parametrize(
    "include_timestamps",
    (True, False),
)
def test_complete_pipeline_rejects_non_meaningful_text(
    configuration,
    audio_data,
    text,
    include_timestamps,
):

    provider, model, loader, decoders = (
        make_provider(
            configuration,
            [(text,)],
        )
    )

    service, builder = make_service(
        configuration,
        provider,
    )

    request = make_request(
        audio_data,
        include_timestamps=include_timestamps,
    )

    with pytest.raises(
        VoiceNoSpeechError,
    ) as captured:

        service.transcribe(request)

    assert_safe_no_speech(captured.value)

    assert builder.call_count == 1

    assert loader.call_count == 1

    assert model.transcribe.call_count == 1

    assert decoders[0].close_count == 1

    assert_runtime_idle()


# --------------------------------------------------
# INDEPENDENT SERVICE VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "text",
    INVALID_TRANSCRIPTIONS,
)
@pytest.mark.parametrize(
    "include_timestamps",
    (True, False),
)
def test_service_independently_rejects_invalid_content(
    configuration,
    audio_data,
    audio_metadata,
    text,
    include_timestamps,
):

    response = make_response(
        text,
        audio_metadata,
        include_timestamps=include_timestamps,
    )

    provider = StaticResponseProvider(
        [response]
    )

    service, builder = make_service(
        configuration,
        provider,
    )

    request = make_request(
        audio_data,
        include_timestamps=include_timestamps,
    )

    with pytest.raises(
        VoiceNoSpeechError,
    ) as captured:

        service.transcribe(request)

    assert_safe_no_speech(captured.value)

    assert builder.call_count == 1

    assert provider.call_count == 1

    assert_runtime_idle()


# --------------------------------------------------
# MULTILINGUAL PIPELINE ACCEPTANCE
# --------------------------------------------------


@pytest.mark.parametrize(
    "language,text",
    VALID_TRANSCRIPTIONS,
)
@pytest.mark.parametrize(
    "include_timestamps",
    (True, False),
)
def test_pipeline_accepts_multilingual_text(
    configuration,
    audio_data,
    audio_metadata,
    language,
    text,
    include_timestamps,
):

    provider, model, loader, decoders = (
        make_provider(
            configuration,
            [(text,)],
            language=language,
        )
    )

    service, builder = make_service(
        configuration,
        provider,
    )

    request = make_request(
        audio_data,
        language=language,
        include_timestamps=include_timestamps,
    )

    response = service.transcribe(request)

    assert isinstance(response, STTResponse)

    assert response.text == text

    assert response.language == language

    assert response.language_probability is None

    assert response.audio_metadata == audio_metadata

    assert response.provider == "faster_whisper"

    assert response.model == "base"

    if include_timestamps:

        assert len(response.segments) == 1

        assert response.segments[0].text == text

    else:

        assert response.segments == []

    assert builder.call_count == 1

    assert loader.call_count == 1

    assert model.transcribe.call_count == 1

    assert decoders[0].close_count == 1

    assert_runtime_idle()


# --------------------------------------------------
# MULTIPLE SEGMENT VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "texts",
    (
        (".", "!", "?"),
        ("\u06d4", "\u0964"),
        ("\u200b", "\u0301"),
        ("\U0001f600", "\U0001f525"),
        ("", " ", "..."),
        (" ", "\t", ""),
    ),
)
@pytest.mark.parametrize(
    "include_timestamps",
    (True, False),
)
def test_multiple_non_meaningful_segments_rejected(
    configuration,
    audio_data,
    texts,
    include_timestamps,
):

    provider, model, loader, decoders = (
        make_provider(
            configuration,
            [texts],
        )
    )

    service, _ = make_service(
        configuration,
        provider,
    )

    request = make_request(
        audio_data,
        include_timestamps=include_timestamps,
    )

    with pytest.raises(VoiceNoSpeechError):

        service.transcribe(request)

    assert decoders[0].close_count == 1

    assert_runtime_idle()


@pytest.mark.parametrize(
    "texts",
    (
        ("Hello", "!"),
        ("...", "Hello"),
        ("\u06d4", "Hello", "!"),
        ("Hello", "\u0c05", "\u0905"),
        ("123", "%"),
    ),
)
@pytest.mark.parametrize(
    "include_timestamps",
    (True, False),
)
def test_meaningful_transcript_preserves_punctuation(
    configuration,
    audio_data,
    texts,
    include_timestamps,
):

    provider, model, loader, decoders = (
        make_provider(
            configuration,
            [texts],
        )
    )

    service, _ = make_service(
        configuration,
        provider,
    )

    request = make_request(
        audio_data,
        include_timestamps=include_timestamps,
    )

    response = service.transcribe(request)

    assert response.text == " ".join(texts)

    if include_timestamps:

        assert [
            segment.text
            for segment in response.segments
        ] == list(texts)

    else:

        assert response.segments == []

    assert decoders[0].close_count == 1

    assert_runtime_idle()


# --------------------------------------------------
# PROVIDER RECOVERY AND MODEL REUSE
# --------------------------------------------------


@pytest.mark.parametrize(
    "include_timestamps",
    (True, False),
)
def test_provider_recovers_after_punctuation_failure(
    configuration,
    audio_data,
    audio_metadata,
    include_timestamps,
):

    provider, model, loader, decoders = (
        make_provider(
            configuration,
            [
                ("\u06d4",),
                ("Hello!",),
            ],
        )
    )

    request = make_request(
        audio_data,
        include_timestamps=include_timestamps,
    )

    with pytest.raises(VoiceNoSpeechError):

        provider.transcribe(
            request,
            audio_metadata=audio_metadata,
        )

    assert_runtime_idle()

    assert provider._model is model

    response = provider.transcribe(
        request,
        audio_metadata=audio_metadata,
    )

    assert response.text == "Hello!"

    assert provider._model is model

    assert loader.call_count == 1

    assert model.transcribe.call_count == 2

    assert len(decoders) == 2

    assert all(
        decoder.close_count == 1
        for decoder in decoders
    )

    assert_runtime_idle()


# --------------------------------------------------
# SERVICE RECOVERY
# --------------------------------------------------


@pytest.mark.parametrize(
    "include_timestamps",
    (True, False),
)
def test_service_recovers_after_provider_rejection(
    configuration,
    audio_data,
    include_timestamps,
):

    provider, model, loader, decoders = (
        make_provider(
            configuration,
            [
                ("\u06d4",),
                ("Hello!",),
            ],
        )
    )

    service, builder = make_service(
        configuration,
        provider,
    )

    request = make_request(
        audio_data,
        include_timestamps=include_timestamps,
    )

    with pytest.raises(VoiceNoSpeechError):

        service.transcribe(request)

    assert_runtime_idle()

    response = service.transcribe(request)

    assert response.text == "Hello!"

    assert service._provider is provider

    assert provider._model is model

    assert builder.call_count == 1

    assert loader.call_count == 1

    assert model.transcribe.call_count == 2

    assert all(
        decoder.close_count == 1
        for decoder in decoders
    )

    assert_runtime_idle()


@pytest.mark.parametrize(
    "include_timestamps",
    (True, False),
)
def test_service_recovers_after_independent_rejection(
    configuration,
    audio_data,
    audio_metadata,
    include_timestamps,
):

    invalid_response = make_response(
        "\u06d4",
        audio_metadata,
        include_timestamps=include_timestamps,
    )

    valid_response = make_response(
        "Hello!",
        audio_metadata,
        include_timestamps=include_timestamps,
    )

    provider = StaticResponseProvider(
        [
            invalid_response,
            valid_response,
        ]
    )

    service, builder = make_service(
        configuration,
        provider,
    )

    request = make_request(
        audio_data,
        include_timestamps=include_timestamps,
    )

    with pytest.raises(VoiceNoSpeechError):

        service.transcribe(request)

    assert_runtime_idle()

    response = service.transcribe(request)

    assert response.text == "Hello!"

    assert builder.call_count == 1

    assert provider.call_count == 2

    assert_runtime_idle()


# --------------------------------------------------
# EXACT REAL TELUGU FAILURE REGRESSION
# --------------------------------------------------


@pytest.mark.parametrize(
    "include_timestamps",
    (True, False),
)
def test_observed_telugu_whisper_failure_rejected(
    configuration,
    audio_data,
    include_timestamps,
):

    provider, model, loader, decoders = (
        make_provider(
            configuration,
            [("\u06d4",)],
            language="te",
        )
    )

    service, _ = make_service(
        configuration,
        provider,
    )

    request = make_request(
        audio_data,
        language="te",
        include_timestamps=include_timestamps,
    )

    with pytest.raises(
        VoiceNoSpeechError,
    ) as captured:

        service.transcribe(request)

    assert_safe_no_speech(captured.value)

    assert decoders[0].close_count == 1

    assert_runtime_idle()


# --------------------------------------------------
# REPEATED FAILURE AND RECOVERY
# --------------------------------------------------


def test_repeated_failure_recovery_without_model_reload(
    configuration,
    audio_data,
):

    transcripts = []

    for _ in range(10):

        transcripts.extend(
            [
                ("\u06d4",),
                ("Hello!",),
            ]
        )

    provider, model, loader, decoders = (
        make_provider(
            configuration,
            transcripts,
        )
    )

    service, builder = make_service(
        configuration,
        provider,
    )

    request = make_request(audio_data)

    for _ in range(10):

        with pytest.raises(VoiceNoSpeechError):

            service.transcribe(request)

        assert_runtime_idle()

        response = service.transcribe(request)

        assert response.text == "Hello!"

        assert_runtime_idle()

    assert builder.call_count == 1

    assert loader.call_count == 1

    assert model.transcribe.call_count == 20

    assert len(decoders) == 20

    assert all(
        decoder.close_count == 1
        for decoder in decoders
    )


# --------------------------------------------------
# EXCEPTION PRIVACY
# --------------------------------------------------


def test_pipeline_no_speech_error_hides_raw_content(
    configuration,
    audio_data,
):

    raw_content = "\u06d4" * 100

    provider, model, loader, decoders = (
        make_provider(
            configuration,
            [(raw_content,)],
        )
    )

    service, _ = make_service(
        configuration,
        provider,
    )

    request = make_request(audio_data)

    with pytest.raises(
        VoiceNoSpeechError,
    ) as captured:

        service.transcribe(request)

    formatted_error = "".join(
        traceback.format_exception(
            type(captured.value),
            captured.value,
            captured.value.__traceback__,
        )
    )

    assert raw_content not in str(captured.value)

    assert raw_content not in formatted_error

    assert_safe_no_speech(captured.value)

    assert decoders[0].close_count == 1

    assert_runtime_idle()
