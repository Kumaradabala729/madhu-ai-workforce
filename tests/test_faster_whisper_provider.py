
"""
Unit tests for MADHU's concrete Faster-Whisper provider.

All speech engine operations are mocked.

These tests require no model downloads, network access,
database connections or real speech inference.
"""

import io
import math
import threading
import wave

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceDisabledError,
    VoiceNoSpeechError,
    VoiceProviderError,
    VoiceRequestError,
    VoiceResourceBusyError,
    VoiceResponseError,
)

from app.schemas.voice import (
    AudioMetadata,
    STTRequest,
    STTResponse,
    MAX_SEGMENTS,
    MAX_SEGMENT_TEXT_LENGTH,
    MAX_TRANSCRIPTION_LENGTH,
)

from app.services.audio_validation import (
    validate_wav_audio,
)

from app.services.voice_providers.stt_base import (
    BaseSTTProvider,
)

from app.services.voice_providers.factory import (
    create_stt_provider,
)

from app.services.voice_providers.faster_whisper_provider import (
    FasterWhisperSTTProvider,
    build_faster_whisper_provider,
    PROVIDER_NAME,
    SUPPORTED_LANGUAGES,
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


def make_audio(duration=2):

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as wav_file:

        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)

        wav_file.writeframes(
            b"\x00\x00" * int(16000 * duration)
        )

    return buffer.getvalue()


def make_segment(
    text="Hello, welcome to Madhu.",
    start=0.0,
    end=1.0,
):

    return SimpleNamespace(
        text=text,
        start=start,
        end=end,
    )


def make_info(
    language="en",
    probability=0.95,
):

    return SimpleNamespace(
        language=language,
        language_probability=probability,
    )


def make_model(
    segments=None,
    info=None,
):

    if segments is None:
        segments = [make_segment()]

    if info is None:
        info = make_info()

    model = Mock()

    model.transcribe.side_effect = (
        lambda *args, **kwargs: (
            iter(segments),
            info,
        )
    )

    return model


def make_provider(
    model=None,
    configuration=None,
):

    if model is None:
        model = make_model()

    if configuration is None:
        configuration = make_configuration()

    loader = Mock(return_value=model)

    provider = FasterWhisperSTTProvider(
        configuration=configuration,
        model_loader=loader,
    )

    return provider, model, loader


def make_request(
    language="en",
    include_timestamps=True,
):

    audio = make_audio()

    request = STTRequest(
        audio_data=audio,
        language=language,
        include_timestamps=include_timestamps,
    )

    metadata = validate_wav_audio(audio)

    return request, metadata


def run_transcription(
    provider,
    language="en",
    include_timestamps=True,
):

    request, metadata = make_request(
        language=language,
        include_timestamps=include_timestamps,
    )

    return provider.transcribe(
        request,
        audio_metadata=metadata,
    )


# --------------------------------------------------
# PROVIDER ARCHITECTURE
# --------------------------------------------------


def test_provider_implements_base_interface():

    provider, _, _ = make_provider()

    assert isinstance(provider, BaseSTTProvider)


def test_provider_identifier():

    provider, _, _ = make_provider()

    assert provider.provider_name == "faster_whisper"
    assert provider.provider_name == PROVIDER_NAME


def test_supported_languages():

    assert SUPPORTED_LANGUAGES == {
        "en",
        "te",
        "hi",
    }


def test_provider_initialization_is_lazy():

    provider, model, loader = make_provider()

    loader.assert_not_called()

    model.transcribe.assert_not_called()

    assert provider._model is None


def test_trusted_builder_returns_concrete_provider():

    provider = build_faster_whisper_provider(
        make_configuration()
    )

    assert isinstance(
        provider,
        FasterWhisperSTTProvider,
    )

    assert provider._model is None


def test_factory_accepts_concrete_builder():

    provider = create_stt_provider(
        configuration=make_configuration(),
        builder=build_faster_whisper_provider,
    )

    assert isinstance(
        provider,
        FasterWhisperSTTProvider,
    )

    assert provider._model is None


# --------------------------------------------------
# CONFIGURATION SAFETY
# --------------------------------------------------


def test_global_disabled_provider_rejected():

    configuration = make_configuration(
        voice_enabled=False,
        voice_stt_enabled=False,
    )

    loader = Mock()

    with pytest.raises(VoiceDisabledError):

        FasterWhisperSTTProvider(
            configuration=configuration,
            model_loader=loader,
        )

    loader.assert_not_called()


def test_stt_disabled_provider_rejected():

    configuration = make_configuration(
        voice_stt_enabled=False,
    )

    loader = Mock()

    with pytest.raises(VoiceDisabledError):

        FasterWhisperSTTProvider(
            configuration=configuration,
            model_loader=loader,
        )

    loader.assert_not_called()


@pytest.mark.parametrize(
    "configuration",
    [
        {},
        "invalid",
        123,
        object(),
    ],
)
def test_invalid_configuration_type(configuration):

    with pytest.raises(VoiceConfigurationError):

        FasterWhisperSTTProvider(
            configuration=configuration,
        )


@pytest.mark.parametrize(
    "model_name",
    [
        "tiny",
        "small",
        "medium",
        "large-v3",
    ],
)
def test_unverified_models_rejected(model_name):

    configuration = make_configuration(
        voice_stt_model=model_name,
    )

    with pytest.raises(VoiceConfigurationError):

        FasterWhisperSTTProvider(
            configuration=configuration,
        )


def test_unverified_cuda_device_rejected():

    configuration = make_configuration(
        voice_stt_device="cuda",
    )

    with pytest.raises(VoiceConfigurationError):

        FasterWhisperSTTProvider(
            configuration=configuration,
        )


def test_unverified_compute_type_rejected():

    configuration = make_configuration(
        voice_stt_compute_type="float32",
    )

    with pytest.raises(VoiceConfigurationError):

        FasterWhisperSTTProvider(
            configuration=configuration,
        )


@pytest.mark.parametrize(
    "concurrency",
    [2, 4, 8, 16],
)
def test_unsupported_concurrency_rejected(concurrency):

    configuration = make_configuration(
        voice_max_concurrent_requests=concurrency,
    )

    with pytest.raises(VoiceConfigurationError):

        FasterWhisperSTTProvider(
            configuration=configuration,
        )


@pytest.mark.parametrize(
    "loader",
    [123, "invalid", [], {}],
)
def test_non_callable_model_loader_rejected(loader):

    with pytest.raises(VoiceConfigurationError):

        FasterWhisperSTTProvider(
            configuration=make_configuration(),
            model_loader=loader,
        )


def test_provider_configuration_is_copied():

    configuration = make_configuration()

    provider, _, _ = make_provider(
        configuration=configuration,
    )

    configuration.voice_stt_enabled = False

    assert provider._configuration.voice_stt_enabled is True


# --------------------------------------------------
# MODEL INITIALIZATION
# --------------------------------------------------


def test_model_loaded_on_first_request():

    provider, model, loader = make_provider()

    response = run_transcription(provider)

    loader.assert_called_once_with()

    model.transcribe.assert_called_once()

    assert isinstance(response, STTResponse)


def test_model_reused_across_requests():

    provider, model, loader = make_provider()

    run_transcription(provider)

    run_transcription(provider)

    loader.assert_called_once_with()

    assert model.transcribe.call_count == 2


@pytest.mark.parametrize(
    "invalid_model",
    [
        None,
        object(),
        SimpleNamespace(transcribe=None),
        SimpleNamespace(transcribe="invalid"),
    ],
)
def test_invalid_model_interface_rejected(invalid_model):

    loader = Mock(return_value=invalid_model)

    provider = FasterWhisperSTTProvider(
        configuration=make_configuration(),
        model_loader=loader,
    )

    with pytest.raises(VoiceConfigurationError):

        run_transcription(provider)

    assert provider._model is None


def test_model_import_failure_sanitized():

    loader = Mock(
        side_effect=ImportError(
            "private internal dependency path"
        )
    )

    provider = FasterWhisperSTTProvider(
        configuration=make_configuration(),
        model_loader=loader,
    )

    with pytest.raises(VoiceConfigurationError) as error:

        run_transcription(provider)

    assert "private" not in str(error.value)


def test_model_initialization_failure_sanitized():

    loader = Mock(
        side_effect=RuntimeError(
            "private model initialization data"
        )
    )

    provider = FasterWhisperSTTProvider(
        configuration=make_configuration(),
        model_loader=loader,
    )

    with pytest.raises(VoiceProviderError) as error:

        run_transcription(provider)

    assert "private" not in str(error.value)

    assert provider._model is None


def test_failed_model_initialization_can_retry():

    model = make_model()

    loader = Mock(
        side_effect=[
            RuntimeError("temporary failure"),
            model,
        ]
    )

    provider = FasterWhisperSTTProvider(
        configuration=make_configuration(),
        model_loader=loader,
    )

    with pytest.raises(VoiceProviderError):

        run_transcription(provider)

    response = run_transcription(provider)

    assert isinstance(response, STTResponse)

    assert loader.call_count == 2


# --------------------------------------------------
# REQUEST VALIDATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "invalid_request",
    [
        None,
        {},
        "invalid",
        b"invalid",
        object(),
    ],
)
def test_invalid_request_type_rejected(invalid_request):

    provider, model, loader = make_provider()

    _, metadata = make_request()

    with pytest.raises(VoiceRequestError):

        provider.transcribe(
            invalid_request,
            audio_metadata=metadata,
        )

    loader.assert_not_called()

    model.transcribe.assert_not_called()

@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {},
        "invalid",
        123,
        object(),
    ],
)
def test_invalid_metadata_type_rejected(metadata):

    provider, model, loader = make_provider()

    request, _ = make_request()

    with pytest.raises(VoiceRequestError):

        provider.transcribe(
            request,
            audio_metadata=metadata,
        )

    loader.assert_not_called()

    model.transcribe.assert_not_called()


def test_invalid_audio_rejected_before_model_load():

    provider, model, loader = make_provider()

    request = STTRequest(
        audio_data=b"invalid audio",
        language="en",
    )

    _, metadata = make_request()

    with pytest.raises(VoiceRequestError):

        provider.transcribe(
            request,
            audio_metadata=metadata,
        )

    loader.assert_not_called()

    model.transcribe.assert_not_called()


def test_mismatched_audio_metadata_rejected():

    provider, model, loader = make_provider()

    request, _ = make_request()

    wrong_metadata = validate_wav_audio(
        make_audio(duration=1)
    )

    with pytest.raises(VoiceRequestError):

        provider.transcribe(
            request,
            audio_metadata=wrong_metadata,
        )

    loader.assert_not_called()

    model.transcribe.assert_not_called()


@pytest.mark.parametrize(
    "updates",
    [
        {"language": "invalid"},
        {"audio_data": b""},
        {"audio_data": "invalid"},
        {"audio_format": "mp3"},
        {"include_timestamps": 1},
        {"include_timestamps": "true"},
    ],
)
def test_mutated_request_revalidated(updates):

    provider, _, loader = make_provider()

    request, metadata = make_request()

    mutated_request = request.model_copy(
        update=updates
    )

    with pytest.raises(VoiceRequestError):

        provider.transcribe(
            mutated_request,
            audio_metadata=metadata,
        )

    loader.assert_not_called()


@pytest.mark.parametrize(
    "updates",
    [
        {"sample_rate": True},
        {"sample_rate": 16000.0},
        {"channels": True},
        {"sample_width_bytes": 2.0},
        {"duration_seconds": float("nan")},
        {"frame_count": 0},
    ],
)
def test_mutated_metadata_revalidated(updates):

    provider, _, loader = make_provider()

    request, metadata = make_request()

    mutated_metadata = metadata.model_copy(
        update=updates
    )

    with pytest.raises(VoiceRequestError):

        provider.transcribe(
            request,
            audio_metadata=mutated_metadata,
        )

    loader.assert_not_called()


# --------------------------------------------------
# SUCCESSFUL TRANSCRIPTION
# --------------------------------------------------


def test_successful_transcription_response():

    provider, _, _ = make_provider()

    response = run_transcription(provider)

    assert isinstance(response, STTResponse)

    assert response.text == "Hello, welcome to Madhu."

    assert response.language == "en"

    assert response.provider == "faster_whisper"

    assert response.model == "base"

    assert response.processing_seconds >= 0

    assert math.isfinite(
        response.processing_seconds
    )


def test_response_contains_verified_metadata():

    provider, _, _ = make_provider()

    request, metadata = make_request()

    response = provider.transcribe(
        request,
        audio_metadata=metadata,
    )

    assert response.audio_metadata == metadata

    assert isinstance(
        response.audio_metadata,
        AudioMetadata,
    )


def test_exact_audio_bytes_sent_to_engine():

    provider, model, _ = make_provider()

    request, metadata = make_request()

    provider.transcribe(
        request,
        audio_metadata=metadata,
    )

    args, kwargs = model.transcribe.call_args

    assert isinstance(args[0], io.BytesIO)

    assert args[0].getvalue() == request.audio_data


@pytest.mark.parametrize("include_timestamps", [True, False])
def test_engine_transcription_options(include_timestamps):

    provider, model, _ = make_provider()

    run_transcription(
        provider,
        include_timestamps=include_timestamps,
    )

    _, kwargs = model.transcribe.call_args

    assert kwargs == {
        "language": "en",
        "task": "transcribe",
        "beam_size": 1,
        "best_of": 1,
        "temperature": 0.0,
        "condition_on_previous_text": False,
        "without_timestamps": not include_timestamps,
        "word_timestamps": False,
        "vad_filter": False,
    }


def test_multiple_segments_joined():

    model = make_model(
        segments=[
            make_segment(
                " Hello ",
                0.0,
                0.5,
            ),
            make_segment(
                " welcome to Madhu. ",
                0.5,
                1.5,
            ),
        ],
    )

    provider, _, _ = make_provider(model=model)

    response = run_transcription(provider)

    assert response.text == "Hello welcome to Madhu."

    assert len(response.segments) == 2


def test_blank_segments_ignored():

    model = make_model(
        segments=[
            make_segment("   ", 0.0, 0.5),
            make_segment("Hello", 0.5, 1.0),
        ],
    )

    provider, _, _ = make_provider(model=model)

    response = run_transcription(provider)

    assert response.text == "Hello"

    assert len(response.segments) == 1


# --------------------------------------------------
# LANGUAGE HANDLING
# --------------------------------------------------


@pytest.mark.parametrize(
    "language,text",
    [
        ("en", "Hello"),
        ("te", "నమస్కారం"),
        ("hi", "नमस्ते"),
    ],
)
def test_explicit_supported_languages(language, text):

    model = make_model(
        segments=[make_segment(text)],
        info=make_info(language),
    )

    provider, _, _ = make_provider(model=model)

    response = run_transcription(
        provider,
        language=language,
    )

    assert response.language == language

    assert response.text == text

    assert response.language_probability is None

    _, kwargs = model.transcribe.call_args

    assert kwargs["language"] == language


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_automatic_language_detection(language):

    model = make_model(
        info=make_info(
            language=language,
            probability=0.87,
        ),
    )

    provider, _, _ = make_provider(model=model)

    response = run_transcription(
        provider,
        language=None,
    )

    assert response.language == language

    assert response.language_probability == 0.87

    _, kwargs = model.transcribe.call_args

    assert kwargs["language"] is None


@pytest.mark.parametrize(
    "language",
    [
        None,
        "",
        "fr",
        "de",
        "EN",
        " en ",
        123,
        True,
    ],
)
def test_invalid_detected_language_rejected(language):

    model = make_model(
        info=make_info(language=language),
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceResponseError):

        run_transcription(
            provider,
            language=None,
        )


def test_explicit_language_mismatch_rejected():

    model = make_model(
        info=make_info(language="hi"),
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceResponseError):

        run_transcription(
            provider,
            language="en",
        )


@pytest.mark.parametrize(
    "probability",
    [0, 0.0, 0.25, 0.95, 1, 1.0, None],
)
def test_valid_language_probability(probability):

    model = make_model(
        info=make_info(
            probability=probability,
        ),
    )

    provider, _, _ = make_provider(model=model)

    response = run_transcription(
        provider,
        language=None,
    )

    assert response.language_probability == probability


@pytest.mark.parametrize(
    "probability",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "0.95",
        [],
        {},
    ],
)
def test_invalid_language_probability_rejected(
    probability,
):

    model = make_model(
        info=make_info(
            probability=probability,
        ),
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceResponseError):

        run_transcription(
            provider,
            language=None,
        )


# --------------------------------------------------
# TIMESTAMP VALIDATION
# --------------------------------------------------


def test_timestamps_included_when_requested():

    provider, _, _ = make_provider()

    response = run_transcription(
        provider,
        include_timestamps=True,
    )

    assert len(response.segments) == 1

    segment = response.segments[0]

    assert segment.start_seconds == 0.0

    assert segment.end_seconds == 1.0

    assert segment.text == response.text


def test_timestamps_excluded_when_not_requested():

    provider, _, _ = make_provider()

    response = run_transcription(
        provider,
        include_timestamps=False,
    )

    assert response.segments == []

    assert response.text


def test_small_timestamp_overshoot_normalized():

    model = make_model(
        segments=[
            make_segment(
                "Hello",
                0.0,
                2.05,
            ),
        ],
    )

    provider, _, _ = make_provider(model=model)

    response = run_transcription(provider)

    assert response.segments[0].end_seconds == 2.0


@pytest.mark.parametrize(
    "start,end",
    [
        (-0.1, 1.0),
        (0.0, -1.0),
        (1.0, 1.0),
        (1.5, 1.0),
        (2.0, 2.05),
        (0.0, 2.2),
        (float("nan"), 1.0),
        (0.0, float("nan")),
        (float("inf"), 1.0),
        (0.0, float("inf")),
        (float("-inf"), 1.0),
        (True, 1.0),
        (0.0, True),
        ("0.0", 1.0),
        (0.0, "1.0"),
        (None, 1.0),
        (0.0, None),
    ],
)
def test_invalid_timestamps_rejected(start, end):

    model = make_model(
        segments=[
            make_segment(
                "Hello",
                start,
                end,
            ),
        ],
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceResponseError):

        run_transcription(provider)


def test_overlapping_segments_rejected():

    model = make_model(
        segments=[
            make_segment("Hello", 0.0, 1.0),
            make_segment("World", 0.5, 1.5),
        ],
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceResponseError):

        run_transcription(provider)


def test_invalid_timestamps_rejected_even_when_hidden():

    model = make_model(
        segments=[
            make_segment("Hello", -1.0, 1.0),
        ],
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceResponseError):

        run_transcription(
            provider,
            include_timestamps=False,
        )


# --------------------------------------------------
# RESPONSE VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "segments",
    [
        [],
        [make_segment("")],
        [make_segment("   ")],
        [make_segment("\n\t")],
    ],
)
def test_no_usable_speech_rejected(segments):

    model = make_model(segments=segments)

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceNoSpeechError):

        run_transcription(provider)


@pytest.mark.parametrize(
    "text",
    [
        None,
        123,
        True,
        [],
        {},
        b"invalid",
    ],
)
def test_invalid_segment_text_rejected(text):

    model = make_model(
        segments=[make_segment(text)],
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceResponseError):

        run_transcription(provider)


def test_oversized_segment_text_rejected():

    model = make_model(
        segments=[
            make_segment(
                "x" * (MAX_SEGMENT_TEXT_LENGTH + 1)
            ),
        ],
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceResponseError):

        run_transcription(provider)


def test_oversized_transcription_rejected():

    segment_count = (
        MAX_TRANSCRIPTION_LENGTH
        // MAX_SEGMENT_TEXT_LENGTH
    ) + 1

    segments = [
        make_segment(
            "x" * MAX_SEGMENT_TEXT_LENGTH,
            index * 0.1,
            (index + 1) * 0.1,
        )
        for index in range(segment_count)
    ]

    model = make_model(segments=segments)

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceResponseError):

        run_transcription(provider)


def test_excessive_segment_count_rejected():

    model = make_model(
        segments=[
            make_segment("")
            for _ in range(MAX_SEGMENTS + 1)
        ],
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceResponseError):

        run_transcription(provider)


def test_missing_segment_text_rejected():

    model = make_model(
        segments=[
            SimpleNamespace(
                start=0.0,
                end=1.0,
            ),
        ],
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceResponseError):

        run_transcription(provider)


# --------------------------------------------------
# EXCEPTION SAFETY
# --------------------------------------------------


def test_engine_failure_sanitized():

    model = make_model()

    model.transcribe.side_effect = RuntimeError(
        "PRIVATE_AUDIO_AND_TRANSCRIPT"
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceProviderError) as error:

        run_transcription(provider)

    assert (
        "PRIVATE_AUDIO_AND_TRANSCRIPT"
        not in str(error.value)
    )

    assert error.value.__suppress_context__ is True


def test_lazy_generator_failure_sanitized():

    def failing_segments():

        yield make_segment()

        raise RuntimeError(
            "PRIVATE_GENERATOR_TRANSCRIPT"
        )

    model = Mock()

    model.transcribe.return_value = (
        failing_segments(),
        make_info(),
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceProviderError) as error:

        run_transcription(provider)

    assert (
        "PRIVATE_GENERATOR_TRANSCRIPT"
        not in str(error.value)
    )


def test_invalid_response_does_not_expose_text():

    private_text = (
        "PRIVATE_TRANSCRIPT_"
        + "x" * MAX_SEGMENT_TEXT_LENGTH
    )

    model = make_model(
        segments=[make_segment(private_text)],
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceResponseError) as error:

        run_transcription(provider)

    assert "PRIVATE_TRANSCRIPT" not in str(error.value)


def test_request_lock_released_after_engine_failure():

    model = make_model()

    model.transcribe.side_effect = RuntimeError(
        "temporary failure"
    )

    provider, _, _ = make_provider(model=model)

    with pytest.raises(VoiceProviderError):

        run_transcription(provider)

    model.transcribe.side_effect = (
        lambda *args, **kwargs: (
            iter([make_segment()]),
            make_info(),
        )
    )

    response = run_transcription(provider)

    assert isinstance(response, STTResponse)


def test_request_lock_released_after_validation_failure():

    provider, _, _ = make_provider()

    _, metadata = make_request()

    with pytest.raises(VoiceRequestError):

        provider.transcribe(
            None,
            audio_metadata=metadata,
        )

    response = run_transcription(provider)

    assert isinstance(response, STTResponse)


# --------------------------------------------------
# CONCURRENCY SAFETY
# --------------------------------------------------


def test_busy_provider_rejects_second_request():

    provider, model, loader = make_provider()

    assert provider._request_lock.acquire(
        blocking=False
    )

    try:

        with pytest.raises(VoiceResourceBusyError):

            run_transcription(provider)

        loader.assert_not_called()

        model.transcribe.assert_not_called()

    finally:

        provider._request_lock.release()


def test_concurrent_request_rejected_during_inference():

    entered = threading.Event()

    release = threading.Event()

    results = []

    errors = []

    def blocking_segments():

        entered.set()

        if not release.wait(timeout=5):

            raise RuntimeError(
                "Test synchronization timeout"
            )

        yield make_segment()

    model = Mock()

    model.transcribe.side_effect = (
        lambda *args, **kwargs: (
            blocking_segments(),
            make_info(),
        )
    )

    provider, _, loader = make_provider(
        model=model,
    )

    def first_request():

        try:

            results.append(
                run_transcription(provider)
            )

        except Exception as error:

            errors.append(error)

    worker = threading.Thread(
        target=first_request,
        daemon=True,
    )

    worker.start()

    try:

        assert entered.wait(timeout=5)

        with pytest.raises(VoiceResourceBusyError):

            run_transcription(provider)

    finally:

        release.set()

        worker.join(timeout=5)

    assert not worker.is_alive()

    assert not errors

    assert len(results) == 1

    assert isinstance(results[0], STTResponse)

    loader.assert_called_once()

    model.transcribe.assert_called_once()


# --------------------------------------------------
# GLOBAL FEATURE SAFETY
# --------------------------------------------------


def test_provider_does_not_modify_global_settings():

    original_flags = (
        settings.voice_enabled,
        settings.voice_stt_enabled,
        settings.voice_tts_enabled,
        settings.llm_enabled,
    )

    provider, _, _ = make_provider()

    run_transcription(provider)

    final_flags = (
        settings.voice_enabled,
        settings.voice_stt_enabled,
        settings.voice_tts_enabled,
        settings.llm_enabled,
    )

    assert final_flags == original_flags
