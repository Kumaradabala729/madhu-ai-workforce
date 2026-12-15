
"""
Unit and security tests for the MADHU transcription service.

All provider operations are mocked.
No real speech engine, network or database is required.
"""

import io
import threading
import traceback
import wave

from unittest.mock import Mock

import pytest

from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    VoiceError,
    VoiceDisabledError,
    VoiceConfigurationError,
    VoiceAuthenticationError,
    VoiceRequestError,
    VoiceAudioValidationError,
    VoiceUnsupportedFormatError,
    VoiceAudioTooLargeError,
    VoiceAudioDurationError,
    VoiceNoSpeechError,
    VoiceTimeoutError,
    VoiceConnectionError,
    VoiceRateLimitError,
    VoiceProviderError,
    VoiceResourceBusyError,
    VoiceResponseError,
)

from app.schemas.voice import (
    STTRequest,
    STTResponse,
    STTSegment,
)

from app.services.audio_validation import (
    validate_wav_audio,
)

from app.services import transcription_service

from app.services.transcription_service import (
    TranscriptionService,
)

from app.services.voice_providers.stt_base import (
    BaseSTTProvider,
)


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


def make_configuration(**overrides):

    values = settings.model_dump()

    values.update({
        "voice_enabled": True,
        "voice_stt_enabled": True,
        "voice_tts_enabled": False,
        "voice_stt_provider": "faster_whisper",
        "voice_stt_model": "base",
        "voice_stt_device": "cpu",
        "voice_stt_compute_type": "int8",
        "voice_stt_cpu_threads": 2,
        "voice_max_concurrent_requests": 1,
        "voice_max_audio_bytes": 5 * 1024 * 1024,
        "voice_max_audio_duration_seconds": 60,
    })

    values.update(overrides)

    return Settings.model_validate(values)


def make_audio(
    duration=2,
    sample_rate=16000,
):

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:

        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)

        audio.writeframes(
            b"\x00\x00" * int(duration * sample_rate)
        )

    return buffer.getvalue()


def make_request(
    language="en",
    include_timestamps=False,
    audio_data=None,
):

    if audio_data is None:

        audio_data = make_audio()

    return STTRequest(
        audio_data=audio_data,
        language=language,
        include_timestamps=include_timestamps,
    )


def make_response(
    request,
    audio_metadata,
    **overrides,
):

    language = request.language or "en"

    texts = {
        "en": "Hello, welcome to MADHU.",
        "te": "\u0c28\u0c2e\u0c38\u0c4d\u0c15\u0c3e\u0c30\u0c02",
        "hi": "\u0928\u092e\u0938\u094d\u0924\u0947",
    }

    text = texts[language]

    segments = []

    if request.include_timestamps:

        segments = [
            STTSegment(
                start_seconds=0.0,
                end_seconds=1.0,
                text=text,
            )
        ]

    values = {
        "text": text,
        "language": language,
        "language_probability": (
            0.95
            if request.language is None
            else None
        ),
        "provider": "faster_whisper",
        "model": "base",
        "audio_metadata": audio_metadata,
        "processing_seconds": 0.01,
        "segments": segments,
    }

    values.update(overrides)

    return STTResponse(**values)


class MockSTTProvider(BaseSTTProvider):

    def __init__(self):

        self.transcribe_mock = Mock(
            side_effect=self._default_transcription,
        )

    @property
    def provider_name(self):

        return "faster_whisper"

    @staticmethod
    def _default_transcription(
        request,
        *,
        audio_metadata,
    ):

        return make_response(
            request,
            audio_metadata,
        )

    def transcribe(
        self,
        request,
        *,
        audio_metadata,
    ):

        return self.transcribe_mock(
            request,
            audio_metadata=audio_metadata,
        )


def make_service(
    configuration=None,
    provider=None,
):

    if configuration is None:

        configuration = make_configuration()

    if provider is None:

        provider = MockSTTProvider()

    builder = Mock(
        return_value=provider,
    )

    service = TranscriptionService(
        configuration=configuration,
        provider_builder=builder,
    )

    return service, provider, builder


def assert_provider_unused(
    provider,
    builder,
):

    builder.assert_not_called()

    provider.transcribe_mock.assert_not_called()


def set_response_updates(
    provider,
    updates,
):

    def invalid_response(
        request,
        *,
        audio_metadata,
    ):

        response = make_response(
            request,
            audio_metadata,
        )

        return response.model_copy(
            update=updates,
        )

    provider.transcribe_mock.side_effect = (
        invalid_response
    )


# --------------------------------------------------
# SERVICE INITIALIZATION
# --------------------------------------------------


def test_service_initialization_is_lazy():

    service, provider, builder = make_service()

    assert service._provider is None

    assert_provider_unused(provider, builder)


@pytest.mark.parametrize(
    "invalid_configuration",
    [
        {},
        [],
        "invalid",
        123,
        True,
        object(),
    ],
)
def test_invalid_configuration_rejected(
    invalid_configuration,
):

    with pytest.raises(VoiceConfigurationError):

        TranscriptionService(
            configuration=invalid_configuration,
        )


@pytest.mark.parametrize(
    "invalid_builder",
    [
        False,
        0,
        "",
        [],
        {},
        object(),
    ],
)
def test_invalid_builder_rejected(
    invalid_builder,
):

    with pytest.raises(VoiceConfigurationError):

        TranscriptionService(
            configuration=make_configuration(),
            provider_builder=invalid_builder,
        )


def test_explicit_configuration_is_copied():

    configuration = make_configuration()

    service, provider, builder = make_service(
        configuration=configuration,
    )

    assert service._configuration is not configuration

    configuration.voice_stt_enabled = False

    response = service.transcribe(make_request())

    assert isinstance(response, STTResponse)

    builder.assert_called_once()


# --------------------------------------------------
# FEATURE SAFETY
# --------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {
            "voice_enabled": False,
            "voice_stt_enabled": False,
        },
        {
            "voice_enabled": True,
            "voice_stt_enabled": False,
        },
    ],
)
def test_disabled_features_rejected(overrides):

    configuration = make_configuration(
        **overrides,
    )

    service, provider, builder = make_service(
        configuration=configuration,
    )

    with pytest.raises(VoiceDisabledError):

        service.transcribe(make_request())

    assert_provider_unused(provider, builder)


def test_disabled_features_checked_before_request():

    configuration = make_configuration(
        voice_enabled=False,
        voice_stt_enabled=False,
    )

    service, provider, builder = make_service(
        configuration=configuration,
    )

    with pytest.raises(VoiceDisabledError):

        service.transcribe(None)

    assert_provider_unused(provider, builder)


@pytest.mark.parametrize(
    "concurrency",
    [2, 4, 8, 16],
)
def test_unsupported_concurrency_rejected(
    concurrency,
):

    configuration = make_configuration(
        voice_max_concurrent_requests=concurrency,
    )

    service, provider, builder = make_service(
        configuration=configuration,
    )

    with pytest.raises(VoiceConfigurationError):

        service.transcribe(make_request())

    assert_provider_unused(provider, builder)


# --------------------------------------------------
# REQUEST VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "invalid_request",
    [
        None,
        {},
        [],
        "",
        b"invalid",
        123,
        True,
        object(),
    ],
)
def test_invalid_request_type_rejected(
    invalid_request,
):

    service, provider, builder = make_service()

    with pytest.raises(VoiceRequestError):

        service.transcribe(invalid_request)

    assert_provider_unused(provider, builder)


@pytest.mark.parametrize(
    "updates",
    [
        {"audio_data": b""},
        {"audio_data": "invalid"},
        {"audio_data": None},
        {"language": "fr"},
        {"language": "EN"},
        {"language": 123},
        {"audio_format": "mp3"},
        {"include_timestamps": "true"},
        {"include_timestamps": 1},
        {"include_timestamps": None},
    ],
)
def test_mutated_request_rejected(updates):

    service, provider, builder = make_service()

    request = make_request().model_copy(
        update=updates,
    )

    with pytest.raises(VoiceRequestError):

        service.transcribe(request)

    assert_provider_unused(provider, builder)


# --------------------------------------------------
# AUDIO SECURITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "audio_data",
    [
        b"invalid",
        b"RIFF",
        b"\x00" * 44,
        b"RIFF" + b"\x00" * 100,
    ],
)
def test_invalid_audio_rejected(audio_data):

    service, provider, builder = make_service()

    request = make_request(
        audio_data=audio_data,
    )

    with pytest.raises(VoiceAudioValidationError):

        service.transcribe(request)

    assert_provider_unused(provider, builder)


def test_audio_size_limit_enforced():

    configuration = make_configuration(
        voice_max_audio_bytes=1024,
    )

    service, provider, builder = make_service(
        configuration=configuration,
    )

    with pytest.raises(VoiceAudioTooLargeError):

        service.transcribe(make_request())

    assert_provider_unused(provider, builder)


def test_audio_duration_limit_enforced():

    configuration = make_configuration(
        voice_max_audio_duration_seconds=1,
    )

    service, provider, builder = make_service(
        configuration=configuration,
    )

    with pytest.raises(VoiceAudioDurationError):

        service.transcribe(make_request())

    assert_provider_unused(provider, builder)


def test_provider_receives_verified_audio_metadata():

    service, provider, builder = make_service()

    request = make_request()

    expected_metadata = validate_wav_audio(
        request.audio_data,
    )

    service.transcribe(request)

    provider.transcribe_mock.assert_called_once()

    args = provider.transcribe_mock.call_args.args

    kwargs = provider.transcribe_mock.call_args.kwargs

    assert args[0].audio_data == request.audio_data

    assert kwargs["audio_metadata"] == expected_metadata


# --------------------------------------------------
# SUCCESSFUL TRANSCRIPTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi", None],
)
@pytest.mark.parametrize(
    "include_timestamps",
    [True, False],
)
def test_successful_transcription(
    language,
    include_timestamps,
):

    service, provider, builder = make_service()

    request = make_request(
        language=language,
        include_timestamps=include_timestamps,
    )

    response = service.transcribe(request)

    assert isinstance(response, STTResponse)

    assert response.provider == "faster_whisper"

    assert response.model == "base"

    assert response.language == (language or "en")

    assert response.audio_metadata.duration_seconds == 2.0

    assert response.text

    if language is None:

        assert response.language_probability == 0.95

    else:

        assert response.language_probability is None

    if include_timestamps:

        assert len(response.segments) == 1

        assert response.segments[0].text == response.text

    else:

        assert response.segments == []

    builder.assert_called_once()


# --------------------------------------------------
# PROVIDER LIFECYCLE
# --------------------------------------------------


def test_provider_reused_across_requests():

    service, provider, builder = make_service()

    first = service.transcribe(make_request())

    second = service.transcribe(make_request())

    assert first == second

    assert service._provider is provider

    builder.assert_called_once()

    assert provider.transcribe_mock.call_count == 2


def test_invalid_request_after_success_does_not_call_provider():

    service, provider, builder = make_service()

    service.transcribe(make_request())

    with pytest.raises(VoiceRequestError):

        service.transcribe(None)

    builder.assert_called_once()

    provider.transcribe_mock.assert_called_once()


def test_failed_initialization_can_be_retried():

    service, provider, builder = make_service()

    builder.side_effect = [
        RuntimeError("PRIVATE_INITIALIZATION_DETAILS"),
        provider,
    ]

    with pytest.raises(VoiceProviderError):

        service.transcribe(make_request())

    assert service._provider is None

    response = service.transcribe(make_request())

    assert isinstance(response, STTResponse)

    assert builder.call_count == 2


def test_invalid_provider_rejected():

    service, provider, builder = make_service()

    builder.return_value = object()

    with pytest.raises(VoiceConfigurationError):

        service.transcribe(make_request())

    assert service._provider is None


def test_default_factory_provider_remains_lazy():

    service = TranscriptionService(
        configuration=make_configuration(),
    )

    assert service._provider is None

    with pytest.raises(VoiceRequestError):

        service.transcribe(None)

    assert service._provider is None


# --------------------------------------------------
# RESPONSE SCHEMA VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "invalid_response",
    [
        None,
        {},
        [],
        "",
        b"invalid",
        123,
        True,
        object(),
    ],
)
def test_invalid_response_type_rejected(
    invalid_response,
):

    service, provider, builder = make_service()

    provider.transcribe_mock.side_effect = None

    provider.transcribe_mock.return_value = (
        invalid_response
    )

    with pytest.raises(VoiceResponseError):

        service.transcribe(make_request())


@pytest.mark.parametrize(
    "updates",
    [
        {"text": ""},
        {"text": "   "},
        {"text": None},
        {"text": 123},
        {"text": "x" * 20001},
        {"language": "fr"},
        {"language": None},
        {"provider": ""},
        {"model": ""},
        {"audio_metadata": None},
        {"processing_seconds": -1.0},
        {"processing_seconds": float("nan")},
        {"processing_seconds": float("inf")},
        {"language_probability": -0.1},
        {"language_probability": 1.1},
        {"language_probability": float("nan")},
        {"segments": None},
    ],
)
def test_mutated_response_rejected(updates):

    service, provider, builder = make_service()

    set_response_updates(provider, updates)

    with pytest.raises(VoiceResponseError):

        service.transcribe(make_request())


# --------------------------------------------------
# RESPONSE CONSISTENCY
# --------------------------------------------------


@pytest.mark.parametrize(
    "updates",
    [
        {"provider": "unexpected-provider"},
        {"model": "unexpected-model"},
        {"language": "te"},
        {"language": "hi"},
        {"language_probability": 0.95},
        {"language_probability": 0.0},
    ],
)
def test_response_consistency_enforced(updates):

    service, provider, builder = make_service()

    set_response_updates(provider, updates)

    with pytest.raises(VoiceResponseError):

        service.transcribe(make_request())


def test_audio_metadata_mismatch_rejected():

    service, provider, builder = make_service()

    different_metadata = validate_wav_audio(
        make_audio(duration=1),
    )

    set_response_updates(
        provider,
        {
            "audio_metadata": different_metadata,
        },
    )

    with pytest.raises(VoiceResponseError):

        service.transcribe(make_request())


def test_unrequested_timestamps_rejected():

    service, provider, builder = make_service()

    set_response_updates(
        provider,
        {
            "segments": [
                STTSegment(
                    start_seconds=0.0,
                    end_seconds=1.0,
                    text="Hello, welcome to MADHU.",
                )
            ],
        },
    )

    with pytest.raises(VoiceResponseError):

        service.transcribe(
            make_request(
                include_timestamps=False,
            )
        )


def test_missing_requested_timestamps_rejected():

    service, provider, builder = make_service()

    set_response_updates(
        provider,
        {"segments": []},
    )

    with pytest.raises(VoiceResponseError):

        service.transcribe(
            make_request(
                include_timestamps=True,
            )
        )


def test_segment_text_mismatch_rejected():

    service, provider, builder = make_service()

    set_response_updates(
        provider,
        {
            "segments": [
                STTSegment(
                    start_seconds=0.0,
                    end_seconds=1.0,
                    text="Different transcription.",
                )
            ],
        },
    )

    with pytest.raises(VoiceResponseError):

        service.transcribe(
            make_request(
                include_timestamps=True,
            )
        )


def test_overlapping_segments_rejected():

    service, provider, builder = make_service()

    set_response_updates(
        provider,
        {
            "segments": [
                STTSegment(
                    start_seconds=0.0,
                    end_seconds=1.0,
                    text="Hello",
                ),
                STTSegment(
                    start_seconds=0.5,
                    end_seconds=1.5,
                    text="MADHU",
                ),
            ],
        },
    )

    with pytest.raises(VoiceResponseError):

        service.transcribe(
            make_request(
                include_timestamps=True,
            )
        )


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_automatic_language_response_accepted(
    language,
):

    service, provider, builder = make_service()

    expected_text = {
        "en": "Hello, welcome to MADHU.",
        "te": "\u0c28\u0c2e\u0c38\u0c4d\u0c15\u0c3e\u0c30\u0c02",
        "hi": "\u0928\u092e\u0938\u094d\u0924\u0947",
    }[language]

    set_response_updates(
        provider,
        {
            "text": expected_text,
            "language": language,
            "language_probability": 0.95,
        },
    )

    response = service.transcribe(
        make_request(language=None)
    )

    assert response.language == language
    assert response.text == expected_text
    assert response.language_probability == 0.95


def test_missing_automatic_probability_accepted():

    service, provider, builder = make_service()

    set_response_updates(
        provider,
        {"language_probability": None},
    )

    response = service.transcribe(
        make_request(language=None)
    )

    assert response.language_probability is None


# --------------------------------------------------
# EXCEPTION SECURITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_class",
    [
        VoiceError,
        VoiceDisabledError,
        VoiceConfigurationError,
        VoiceAuthenticationError,
        VoiceRequestError,
        VoiceAudioValidationError,
        VoiceUnsupportedFormatError,
        VoiceAudioTooLargeError,
        VoiceAudioDurationError,
        VoiceNoSpeechError,
        VoiceTimeoutError,
        VoiceConnectionError,
        VoiceRateLimitError,
        VoiceProviderError,
        VoiceResourceBusyError,
        VoiceResponseError,
    ],
)
def test_known_voice_errors_sanitized(error_class):

    service, provider, builder = make_service()

    original_error = error_class()

    original_error.args = (
        "PRIVATE_AUDIO_TRANSCRIPTION_DETAILS",
    )

    provider.transcribe_mock.side_effect = (
        original_error
    )

    with pytest.raises(error_class) as caught:

        service.transcribe(make_request())

    assert type(caught.value) is error_class

    assert caught.value is not original_error

    assert str(caught.value) == str(error_class())

    assert caught.value.__suppress_context__ is True

    formatted = "".join(
        traceback.format_exception(
            type(caught.value),
            caught.value,
            caught.value.__traceback__,
        )
    )

    assert (
        "PRIVATE_AUDIO_TRANSCRIPTION_DETAILS"
        not in formatted
    )


@pytest.mark.parametrize(
    "error_class",
    [
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
        ImportError,
        AttributeError,
    ],
)
def test_unexpected_provider_errors_sanitized(
    error_class,
):

    service, provider, builder = make_service()

    provider.transcribe_mock.side_effect = (
        error_class("PRIVATE_PROVIDER_DETAILS")
    )

    with pytest.raises(VoiceProviderError) as caught:

        service.transcribe(make_request())

    assert str(caught.value) == str(
        VoiceProviderError()
    )

    assert caught.value.__suppress_context__ is True

    formatted = "".join(
        traceback.format_exception(
            type(caught.value),
            caught.value,
            caught.value.__traceback__,
        )
    )

    assert "PRIVATE_PROVIDER_DETAILS" not in formatted


def test_unknown_voice_error_subclass_sanitized():

    class UnknownVoiceError(VoiceError):

        default_message = "PRIVATE_CUSTOM_ERROR"

    service, provider, builder = make_service()

    provider.transcribe_mock.side_effect = (
        UnknownVoiceError()
    )

    with pytest.raises(VoiceProviderError) as caught:

        service.transcribe(make_request())

    assert "PRIVATE_CUSTOM_ERROR" not in str(
        caught.value
    )


# --------------------------------------------------
# GLOBAL CONFIGURATION LIFECYCLE
# --------------------------------------------------


def test_global_configuration_used(monkeypatch):

    configuration = make_configuration()

    monkeypatch.setattr(
        transcription_service,
        "settings",
        configuration,
    )

    provider = MockSTTProvider()

    builder = Mock(return_value=provider)

    service = TranscriptionService(
        provider_builder=builder,
    )

    response = service.transcribe(make_request())

    assert isinstance(response, STTResponse)

    builder.assert_called_once()


def test_global_disable_blocks_cached_provider(
    monkeypatch,
):

    configuration = make_configuration()

    monkeypatch.setattr(
        transcription_service,
        "settings",
        configuration,
    )

    provider = MockSTTProvider()

    builder = Mock(return_value=provider)

    service = TranscriptionService(
        provider_builder=builder,
    )

    service.transcribe(make_request())

    configuration.voice_stt_enabled = False

    with pytest.raises(VoiceDisabledError):

        service.transcribe(make_request())

    builder.assert_called_once()

    provider.transcribe_mock.assert_called_once()


@pytest.mark.parametrize(
    "field_name,new_value",
    [
        ("voice_stt_cpu_threads", 4),
        ("voice_stt_timeout_seconds", 90.0),
        ("voice_max_audio_bytes", 1024 * 1024),
        ("voice_max_audio_duration_seconds", 30),
        ("voice_default_language", "te"),
        ("voice_sample_rate", 24000),
    ],
)
def test_configuration_change_rebuilds_provider(
    monkeypatch,
    field_name,
    new_value,
):

    configuration = make_configuration()

    monkeypatch.setattr(
        transcription_service,
        "settings",
        configuration,
    )

    first_provider = MockSTTProvider()

    second_provider = MockSTTProvider()

    builder = Mock(
        side_effect=[
            first_provider,
            second_provider,
        ],
    )

    service = TranscriptionService(
        provider_builder=builder,
    )

    service.transcribe(make_request())

    assert service._provider is first_provider

    setattr(
        configuration,
        field_name,
        new_value,
    )

    service.transcribe(make_request())

    assert service._provider is second_provider

    assert builder.call_count == 2


def test_invalid_global_configuration_rejected(
    monkeypatch,
):

    configuration = make_configuration()

    monkeypatch.setattr(
        transcription_service,
        "settings",
        configuration,
    )

    provider = MockSTTProvider()

    builder = Mock(return_value=provider)

    service = TranscriptionService(
        provider_builder=builder,
    )

    configuration.voice_stt_cpu_threads = True

    with pytest.raises(VoiceConfigurationError):

        service.transcribe(make_request())

    assert_provider_unused(provider, builder)


# --------------------------------------------------
# CONCURRENCY AND FAILURE RECOVERY
# --------------------------------------------------


def test_busy_service_rejects_request():

    service, provider, builder = make_service()

    assert service._request_lock.acquire(
        blocking=False,
    )

    try:

        with pytest.raises(VoiceResourceBusyError):

            service.transcribe(make_request())

        assert_provider_unused(provider, builder)

    finally:

        service._request_lock.release()

    response = service.transcribe(make_request())

    assert isinstance(response, STTResponse)


def test_concurrent_requests_rejected():

    service, provider, builder = make_service()

    entered = threading.Event()

    release = threading.Event()

    results = []

    errors = []

    def blocking_transcription(
        request,
        *,
        audio_metadata,
    ):

        entered.set()

        if not release.wait(timeout=5):

            raise RuntimeError(
                "Test synchronization timed out"
            )

        return make_response(
            request,
            audio_metadata,
        )

    provider.transcribe_mock.side_effect = (
        blocking_transcription
    )

    def run_first_request():

        try:

            results.append(
                service.transcribe(make_request())
            )

        except Exception as error:

            errors.append(error)

    worker = threading.Thread(
        target=run_first_request,
        daemon=True,
    )

    worker.start()

    try:

        assert entered.wait(timeout=5)

        with pytest.raises(VoiceResourceBusyError):

            service.transcribe(make_request())

        builder.assert_called_once()

    finally:

        release.set()

        worker.join(timeout=5)

    assert not worker.is_alive()

    assert errors == []

    assert len(results) == 1

    assert isinstance(results[0], STTResponse)

    assert provider.transcribe_mock.call_count == 1


def test_lock_released_after_request_failure():

    service, provider, builder = make_service()

    with pytest.raises(VoiceRequestError):

        service.transcribe(None)

    response = service.transcribe(make_request())

    assert isinstance(response, STTResponse)


def test_lock_released_after_audio_failure():

    service, provider, builder = make_service()

    with pytest.raises(VoiceAudioValidationError):

        service.transcribe(
            make_request(audio_data=b"invalid")
        )

    response = service.transcribe(make_request())

    assert isinstance(response, STTResponse)


def test_lock_released_after_provider_failure():

    service, provider, builder = make_service()

    provider.transcribe_mock.side_effect = (
        RuntimeError("Provider failure")
    )

    with pytest.raises(VoiceProviderError):

        service.transcribe(make_request())

    provider.transcribe_mock.side_effect = (
        provider._default_transcription
    )

    response = service.transcribe(make_request())

    assert isinstance(response, STTResponse)

    builder.assert_called_once()


def test_lock_released_after_response_failure():

    service, provider, builder = make_service()

    set_response_updates(
        provider,
        {"model": "unexpected-model"},
    )

    with pytest.raises(VoiceResponseError):

        service.transcribe(make_request())

    provider.transcribe_mock.side_effect = (
        provider._default_transcription
    )

    response = service.transcribe(make_request())

    assert isinstance(response, STTResponse)

    builder.assert_called_once()


# --------------------------------------------------
# PRIVACY AND GLOBAL STATE
# --------------------------------------------------


def test_sensitive_content_not_logged(caplog, capsys):

    service, provider, builder = make_service()

    private_text = "PRIVATE_CUSTOMER_TRANSCRIPTION"

    set_response_updates(
        provider,
        {"text": private_text},
    )

    response = service.transcribe(make_request())

    assert response.text == private_text

    captured = capsys.readouterr()

    assert private_text not in captured.out

    assert private_text not in captured.err

    assert private_text not in caplog.text


def test_global_feature_flags_preserved():

    original_flags = (
        settings.voice_enabled,
        settings.voice_stt_enabled,
        settings.voice_tts_enabled,
        settings.llm_enabled,
    )

    service, provider, builder = make_service()

    service.transcribe(make_request())

    final_flags = (
        settings.voice_enabled,
        settings.voice_stt_enabled,
        settings.voice_tts_enabled,
        settings.llm_enabled,
    )

    assert final_flags == original_flags



@pytest.mark.parametrize("language", ["te", "hi"])
def test_automatic_language_script_mismatch_blocked(
    language,
):
    from app.core.voice_exceptions import (
        VoiceQualityReviewRequiredError,
    )

    service, provider, builder = make_service()

    set_response_updates(
        provider,
        {
            "text": "Hello, welcome to MADHU.",
            "language": language,
            "language_probability": 0.95,
        },
    )

    with pytest.raises(
        VoiceQualityReviewRequiredError
    ) as captured:

        service.transcribe(
            make_request(language=None)
        )

    assert captured.value.retryable is False

    assert str(captured.value) == (
        "Speech recognition requires clarification."
    )

    assert "Hello, welcome to MADHU." not in str(
        captured.value
    )

    provider.transcribe_mock.assert_called_once()



@pytest.mark.parametrize(
    "text,language,error_name",
    [
        (
            "hello " * 20,
            "en",
            "VoiceQualityRejectedError",
        ),
        (
            "a" * 100,
            "en",
            "VoiceQualityRejectedError",
        ),
        (
            "I want to join your Python course today " * 10,
            "en",
            "VoiceQualityRejectedError",
        ),
        (
            "1234" * 30,
            "en",
            "VoiceQualityReviewRequiredError",
        ),
        (
            "Hello, welcome to MADHU.",
            "te",
            "VoiceQualityReviewRequiredError",
        ),
        (
            "Hello, welcome to MADHU.",
            "hi",
            "VoiceQualityReviewRequiredError",
        ),
    ],
)
def test_quality_failure_allows_recovery(
    text,
    language,
    error_name,
    caplog,
):
    from app.core import voice_exceptions

    error_type = getattr(
        voice_exceptions,
        error_name,
    )

    service, provider, builder = make_service()

    set_response_updates(
        provider,
        {
            "text": text,
            "language": language,
            "language_probability": 0.95,
        },
    )

    with pytest.raises(error_type) as captured:

        service.transcribe(
            make_request(language=None)
        )

    assert type(captured.value) is error_type
    assert captured.value.retryable is False

    assert str(captured.value) == (
        error_type.default_message
    )

    assert text.strip() not in str(captured.value)
    assert text.strip() not in caplog.text

    provider.transcribe_mock.assert_called_once()

    # Restore valid provider behavior.
    provider.transcribe_mock.side_effect = (
        provider._default_transcription
    )

    response = service.transcribe(
        make_request(language="en")
    )

    assert response.language == "en"

    assert response.text == (
        "Hello, welcome to MADHU."
    )

    assert provider.transcribe_mock.call_count == 2

    # The initialized provider should be reused.
    builder.assert_called_once()


@pytest.mark.parametrize(
    "error_name",
    [
        "VoiceQualityRejectedError",
        "VoiceQualityReviewRequiredError",
    ],
)
def test_quality_provider_error_is_sanitized(
    error_name,
    caplog,
):
    from app.core import voice_exceptions

    error_type = getattr(
        voice_exceptions,
        error_name,
    )

    private_content = (
        "PRIVATE_CUSTOMER_TRANSCRIPTION_82917"
    )

    service, provider, builder = make_service()

    # Simulate a compromised provider exception
    # without weakening the secure constructor.
    unsafe_error = error_type()

    unsafe_error.args = (private_content,)

    assert private_content in str(unsafe_error)

    provider.transcribe_mock.side_effect = unsafe_error

    with pytest.raises(error_type) as captured:

        service.transcribe(
            make_request(language="en")
        )

    assert type(captured.value) is error_type

    assert str(captured.value) == (
        error_type.default_message
    )

    assert private_content not in str(
        captured.value
    )

    assert private_content not in caplog.text

    assert captured.value.retryable is False

    provider.transcribe_mock.assert_called_once()


@pytest.mark.parametrize(
    "text,language",
    [
        (
            "Yes, yes, yes, I am interested.",
            "en",
        ),
        (
            "My phone number is 9876543210.",
            "en",
        ),
        (
            "The course fee is 8000 rupees.",
            "en",
        ),
        (
            "\u0c28\u0c2e\u0c38\u0c4d\u0c15\u0c3e\u0c30\u0c02"
            " Python course fee 8000",
            "te",
        ),
        (
            "\u0928\u092e\u0938\u094d\u0924\u0947"
            " Python course fee 8000",
            "hi",
        ),
    ],
)
def test_quality_service_preserves_valid_text(
    text,
    language,
):
    service, provider, builder = make_service()

    set_response_updates(
        provider,
        {
            "text": text,
            "language": language,
            "language_probability": None,
        },
    )

    response = service.transcribe(
        make_request(language=language)
    )

    assert response.text == text
    assert response.language == language

    provider.transcribe_mock.assert_called_once()



@pytest.mark.parametrize(
    "status",
    ["accepted", "review_required", "rejected"],
)
def test_quality_deadline_expiration(
    monkeypatch,
    status,
):
    from app.core.voice_exceptions import VoiceTimeoutError
    from app.services.voice_deadline_context import (
        voice_deadline_context,
    )
    from app.services.voice_runtime import voice_runtime
    from app.services.voice_quality_validation import (
        VoiceQualityAssessment,
    )

    service, provider, builder = make_service()

    original_assessor = (
        transcription_service.assess_voice_quality
    )

    def expired_assessment(text, *, language=None):

        assert voice_runtime.owned_by_current_thread
        assert voice_deadline_context.is_active

        # Simulate expiration at the checkpoint
        # immediately following quality assessment.
        def expired_checkpoint():
            raise VoiceTimeoutError()

        monkeypatch.setattr(
            voice_deadline_context,
            "checkpoint",
            expired_checkpoint,
        )

        return VoiceQualityAssessment(
            status=status,
            reasons=(),
        )

    with monkeypatch.context() as patch:

        patch.setattr(
            transcription_service,
            "assess_voice_quality",
            expired_assessment,
        )

        # Ensure checkpoint restoration even on failure.
        patch.setattr(
            voice_deadline_context,
            "checkpoint",
            voice_deadline_context.checkpoint,
        )

        with pytest.raises(VoiceTimeoutError):

            service.transcribe(make_request())

    assert not voice_runtime.is_busy
    assert voice_runtime.active_count == 0
    assert not voice_runtime.owned_by_current_thread
    assert not voice_deadline_context.is_active

    assert (
        transcription_service.assess_voice_quality
        is original_assessor
    )

    response = service.transcribe(make_request())

    assert isinstance(response, STTResponse)

    builder.assert_called_once()


@pytest.mark.parametrize(
    "status",
    ["accepted", "review_required", "rejected"],
)
def test_quality_concurrent_execution_safety(
    monkeypatch,
    status,
):
    from app.core.voice_exceptions import (
        VoiceQualityRejectedError,
        VoiceQualityReviewRequiredError,
        VoiceResourceBusyError,
    )
    from app.services.voice_runtime import voice_runtime
    from app.services.voice_deadline_context import (
        voice_deadline_context,
    )
    from app.services.voice_quality_validation import (
        VoiceQualityAssessment,
    )

    service, provider, builder = make_service()

    other_service, other_provider, other_builder = (
        make_service()
    )

    original_assessor = (
        transcription_service.assess_voice_quality
    )

    entered = threading.Event()
    release = threading.Event()

    results = []
    errors = []
    cleanup = []

    def blocking_assessment(text, *, language=None):

        assert voice_runtime.owned_by_current_thread
        assert voice_deadline_context.is_active

        entered.set()

        if not release.wait(timeout=5):
            raise RuntimeError(
                "Test synchronization timed out."
            )

        return VoiceQualityAssessment(
            status=status,
            reasons=(),
        )

    def run_request():

        try:
            results.append(
                service.transcribe(make_request())
            )

        except Exception as error:
            errors.append(error)

        finally:
            cleanup.append(
                (
                    voice_runtime.owned_by_current_thread,
                    voice_deadline_context.is_active,
                )
            )

    with monkeypatch.context() as patch:

        patch.setattr(
            transcription_service,
            "assess_voice_quality",
            blocking_assessment,
        )

        worker = threading.Thread(
            target=run_request,
            daemon=True,
        )

        worker.start()

        try:
            assert entered.wait(timeout=5)

            assert voice_runtime.is_busy
            assert voice_runtime.active_count == 1

            assert not voice_runtime.owned_by_current_thread
            assert not voice_deadline_context.is_active

            # Same service must reject competing requests.
            with pytest.raises(VoiceResourceBusyError):
                service.transcribe(make_request())

            # Separate service must also respect the
            # shared process-wide runtime limit.
            with pytest.raises(VoiceResourceBusyError):
                other_service.transcribe(make_request())

            provider.transcribe_mock.assert_called_once()
            other_provider.transcribe_mock.assert_not_called()

        finally:
            release.set()
            worker.join(timeout=10)

        assert not worker.is_alive()

    assert cleanup == [(False, False)]

    assert not voice_runtime.is_busy
    assert voice_runtime.active_count == 0

    if status == "accepted":

        assert len(results) == 1
        assert not errors

    else:

        expected_error = {
            "review_required": VoiceQualityReviewRequiredError,
            "rejected": VoiceQualityRejectedError,
        }[status]

        assert not results
        assert len(errors) == 1
        assert type(errors[0]) is expected_error

    assert (
        transcription_service.assess_voice_quality
        is original_assessor
    )

    # Recovery from a different thread.
    response = service.transcribe(make_request())

    assert isinstance(response, STTResponse)

    response = other_service.transcribe(make_request())

    assert isinstance(response, STTResponse)

    assert not voice_runtime.is_busy

    builder.assert_called_once()
    other_builder.assert_called_once()


def test_unknown_quality_status_fails_closed(
    monkeypatch,
):
    from types import SimpleNamespace
    from app.core.voice_exceptions import VoiceResponseError
    from app.services.voice_runtime import voice_runtime

    service, provider, builder = make_service()

    with monkeypatch.context() as patch:

        patch.setattr(
            transcription_service,
            "assess_voice_quality",
            lambda *args, **kwargs: SimpleNamespace(
                status="unexpected_status",
                reasons=(),
            ),
        )

        with pytest.raises(VoiceResponseError) as captured:

            service.transcribe(make_request())

        assert type(captured.value) is VoiceResponseError

    assert not voice_runtime.is_busy

    response = service.transcribe(make_request())

    assert isinstance(response, STTResponse)
