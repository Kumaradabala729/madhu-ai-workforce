
import io
import math
import traceback
import warnings
import wave

from unittest.mock import Mock

import pytest

from pydantic import ValidationError

from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceDisabledError,
    VoiceProviderError,
)

from app.schemas.voice import (
    AudioMetadata,
    STTRequest,
    STTSegment,
    STTResponse,
    TTSRequest,
    TTSResponse,
)

from app.services.audio_validation import (
    validate_wav_audio,
)

from app.services.voice_providers import (
    BaseSTTProvider,
    BaseTTSProvider,
    create_stt_provider,
    create_tts_provider,
)


# --------------------------------------------------
# SECURITY TEST CONSTANTS
# --------------------------------------------------


FACTORIES = (
    create_stt_provider,
    create_tts_provider,
)

SAMPLE_RATES = (
    8000,
    16000,
    24000,
    44100,
    48000,
)

BOOLEAN_FIELDS = (
    "voice_enabled",
    "voice_stt_enabled",
    "voice_tts_enabled",
)

INTEGER_FIELDS = (
    "voice_max_audio_bytes",
    "voice_max_audio_duration_seconds",
    "voice_sample_rate",
    "voice_tts_max_text_length",
    "voice_stt_cpu_threads",
    "voice_max_concurrent_requests",
)

NUMERIC_FIELDS = (
    "voice_stt_timeout_seconds",
    "voice_tts_timeout_seconds",
    "voice_tts_speaking_rate",
)

STRING_FIELDS = (
    "voice_stt_provider",
    "voice_stt_model",
    "voice_stt_device",
    "voice_stt_compute_type",
    "voice_default_language",
)

NONFINITE_VALUES = (
    float("nan"),
    float("inf"),
    float("-inf"),
)

PRIVATE_TEXT = "MADHU_PRIVATE_SECURITY_TEXT"

PRIVATE_AUDIO = b"MADHU_PRIVATE_SECURITY_AUDIO"


# --------------------------------------------------
# CONFIGURATION HELPERS
# --------------------------------------------------


def make_configuration(**overrides):

    values = {
        "voice_enabled": True,
        "voice_stt_enabled": True,
        "voice_tts_enabled": True,
        "voice_stt_provider": "faster_whisper",
        "voice_stt_model": "base",
        "voice_stt_device": "cpu",
        "voice_stt_compute_type": "int8",
        "voice_default_language": "en",
        "voice_max_audio_bytes": 5 * 1024 * 1024,
        "voice_max_audio_duration_seconds": 60,
        "voice_sample_rate": 16000,
        "voice_stt_timeout_seconds": 60.0,
        "voice_tts_timeout_seconds": 30.0,
        "voice_tts_max_text_length": 2000,
        "voice_tts_speaking_rate": 1.0,
        "voice_stt_cpu_threads": 2,
        "voice_max_concurrent_requests": 1,
    }

    values.update(overrides)

    return settings.model_copy(
        update=values,
    )


# --------------------------------------------------
# AUDIO AND SCHEMA HELPERS
# --------------------------------------------------


def make_audio(
    sample_rate=16000,
    channels=1,
    sample_width=2,
):

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as writer:

        writer.setnchannels(channels)

        writer.setsampwidth(sample_width)

        writer.setframerate(sample_rate)

        writer.writeframes(
            b"\x00" * (
                sample_rate
                * channels
                * sample_width
            )
        )

    return buffer.getvalue()


def make_metadata(**overrides):

    values = {
        "size_bytes": 32044,
        "duration_seconds": 1.0,
        "sample_rate": 16000,
        "channels": 1,
        "sample_width_bytes": 2,
        "frame_count": 16000,
    }

    values.update(overrides)

    return AudioMetadata(**values)


def make_stt_response(**overrides):

    values = {
        "text": PRIVATE_TEXT,
        "language": "en",
        "language_probability": 0.99,
        "provider": "faster_whisper",
        "model": "base",
        "audio_metadata": make_metadata(),
        "processing_seconds": 0.1,
        "segments": [],
    }

    values.update(overrides)

    return STTResponse(**values)


def make_tts_response(**overrides):

    audio = make_audio()

    metadata = validate_wav_audio(
        audio,
        configuration=make_configuration(),
    )

    values = {
        "audio_data": audio,
        "audio_metadata": metadata,
        "language": "en",
        "voice": "security-test-voice",
        "provider": "security_test_tts",
        "model": "security-test-model",
        "processing_seconds": 0.1,
    }

    values.update(overrides)

    return TTSResponse(**values)


# --------------------------------------------------
# MOCK PROVIDERS
# --------------------------------------------------


class SecuritySTTProvider(BaseSTTProvider):

    @property
    def provider_name(self):

        return "faster_whisper"

    def transcribe(
        self,
        request,
        *,
        audio_metadata,
    ):

        raise NotImplementedError


class SecurityTTSProvider(BaseTTSProvider):

    @property
    def provider_name(self):

        return "security_test_tts"

    def synthesize(self, request):

        raise NotImplementedError


def make_builder(factory_function):

    if factory_function is create_stt_provider:

        provider = SecuritySTTProvider()

    else:

        provider = SecurityTTSProvider()

    return Mock(
        return_value=provider,
    )


def assert_configuration_rejected(
    factory_function,
    configuration,
):

    builder = make_builder(
        factory_function,
    )

    with warnings.catch_warnings(
        record=True,
    ) as captured:

        warnings.simplefilter("always")

        with pytest.raises(
            VoiceConfigurationError,
        ) as exc_info:

            factory_function(
                configuration,
                builder=builder,
            )

    assert type(exc_info.value) is (
        VoiceConfigurationError
    )

    assert str(exc_info.value) == (
        VoiceConfigurationError.default_message
    )

    assert exc_info.value.retryable is False

    assert not captured

    builder.assert_not_called()


# --------------------------------------------------
# STRICT AUDIO CHANNEL VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        1.0,
        2.0,
        "1",
        "2",
        None,
        [],
        {},
    ],
)
def test_audio_channels_require_integer(value):

    with pytest.raises(ValidationError):

        make_metadata(
            channels=value,
        )


# --------------------------------------------------
# STRICT AUDIO SAMPLE WIDTH VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        1.0,
        2.0,
        3.0,
        4.0,
        "1",
        "2",
        "3",
        "4",
        None,
        [],
        {},
    ],
)
def test_audio_sample_width_requires_integer(
    value,
):

    with pytest.raises(ValidationError):

        make_metadata(
            sample_width_bytes=value,
        )


# --------------------------------------------------
# STRICT AUDIO SAMPLE RATE VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        8000.0,
        16000.0,
        24000.0,
        44100.0,
        48000.0,
        "8000",
        "16000",
        "24000",
        "44100",
        "48000",
        None,
        [],
        {},
    ],
)
def test_audio_sample_rate_requires_integer(
    value,
):

    with pytest.raises(ValidationError):

        make_metadata(
            sample_rate=value,
        )


# --------------------------------------------------
# STRICT TTS SAMPLE RATE VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        8000.0,
        16000.0,
        24000.0,
        44100.0,
        48000.0,
        "8000",
        "16000",
        "24000",
        "44100",
        "48000",
        None,
        [],
        {},
    ],
)
def test_tts_sample_rate_requires_integer(
    value,
):

    with pytest.raises(ValidationError):

        TTSRequest(
            text="MADHU",
            sample_rate=value,
        )


# --------------------------------------------------
# VALID AUDIO TYPE COMPATIBILITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "sample_rate",
    SAMPLE_RATES,
)
@pytest.mark.parametrize(
    "channels",
    [1, 2],
)
@pytest.mark.parametrize(
    "sample_width",
    [1, 2, 3, 4],
)
def test_valid_integer_audio_metadata(
    sample_rate,
    channels,
    sample_width,
):

    metadata = AudioMetadata(
        size_bytes=(
            44
            + sample_rate
            * channels
            * sample_width
        ),
        duration_seconds=1.0,
        sample_rate=sample_rate,
        channels=channels,
        sample_width_bytes=sample_width,
        frame_count=sample_rate,
    )

    assert type(metadata.sample_rate) is int

    assert type(metadata.channels) is int

    assert type(metadata.sample_width_bytes) is int

    assert metadata.sample_rate == sample_rate

    assert metadata.channels == channels

    assert (
        metadata.sample_width_bytes
        == sample_width
    )


@pytest.mark.parametrize(
    "sample_rate",
    SAMPLE_RATES,
)
def test_valid_integer_tts_sample_rate(
    sample_rate,
):

    request = TTSRequest(
        text="MADHU",
        sample_rate=sample_rate,
    )

    assert type(request.sample_rate) is int

    assert request.sample_rate == sample_rate


# --------------------------------------------------
# STRICT FACTORY BOOLEAN FIELDS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "field_name",
    BOOLEAN_FIELDS,
)
@pytest.mark.parametrize(
    "value",
    [
        0,
        1,
        0.0,
        1.0,
        "true",
        "false",
        None,
        [],
        {},
    ],
)
def test_factory_boolean_fields_reject_coercion(
    factory_function,
    field_name,
    value,
):

    configuration = make_configuration(
        **{field_name: value}
    )

    assert_configuration_rejected(
        factory_function,
        configuration,
    )


# --------------------------------------------------
# STRICT FACTORY INTEGER FIELDS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "field_name",
    INTEGER_FIELDS,
)
@pytest.mark.parametrize(
    "invalid_type",
    [
        "true",
        "false",
        "string",
        "float",
        "none",
        "list",
        "dictionary",
    ],
)
def test_factory_integer_fields_reject_coercion(
    factory_function,
    field_name,
    invalid_type,
):

    configuration = make_configuration()

    original = getattr(
        configuration,
        field_name,
    )

    invalid_values = {
        "true": True,
        "false": False,
        "string": str(original),
        "float": float(original),
        "none": None,
        "list": [],
        "dictionary": {},
    }

    updated = configuration.model_copy(
        update={
            field_name: (
                invalid_values[invalid_type]
            ),
        },
    )

    assert_configuration_rejected(
        factory_function,
        updated,
    )


# --------------------------------------------------
# STRICT FACTORY NUMERIC FIELDS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "field_name",
    NUMERIC_FIELDS,
)
@pytest.mark.parametrize(
    "invalid_type",
    [
        "true",
        "false",
        "string",
        "none",
        "list",
        "dictionary",
    ],
)
def test_factory_numeric_fields_reject_coercion(
    factory_function,
    field_name,
    invalid_type,
):

    configuration = make_configuration()

    original = getattr(
        configuration,
        field_name,
    )

    invalid_values = {
        "true": True,
        "false": False,
        "string": str(original),
        "none": None,
        "list": [],
        "dictionary": {},
    }

    updated = configuration.model_copy(
        update={
            field_name: (
                invalid_values[invalid_type]
            ),
        },
    )

    assert_configuration_rejected(
        factory_function,
        updated,
    )


# --------------------------------------------------
# STRICT FACTORY STRING FIELDS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "field_name",
    STRING_FIELDS,
)
@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        123,
        1.0,
        None,
        [],
        {},
    ],
)
def test_factory_string_fields_reject_coercion(
    factory_function,
    field_name,
    value,
):

    configuration = make_configuration(
        **{field_name: value}
    )

    assert_configuration_rejected(
        factory_function,
        configuration,
    )


# --------------------------------------------------
# NONFINITE CONFIGURATION VALUES
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "field_name",
    NUMERIC_FIELDS,
)
@pytest.mark.parametrize(
    "value",
    NONFINITE_VALUES,
)
def test_factory_rejects_nonfinite_values(
    factory_function,
    field_name,
    value,
):

    configuration = make_configuration(
        **{field_name: value}
    )

    assert_configuration_rejected(
        factory_function,
        configuration,
    )


# --------------------------------------------------
# VALID NUMERIC CONFIGURATION COMPATIBILITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "field_name, value",
    [
        ("voice_stt_timeout_seconds", 30),
        ("voice_stt_timeout_seconds", 30.0),
        ("voice_tts_timeout_seconds", 15),
        ("voice_tts_timeout_seconds", 15.0),
        ("voice_tts_speaking_rate", 1),
        ("voice_tts_speaking_rate", 1.0),
        ("voice_tts_speaking_rate", 1.5),
    ],
)
def test_valid_numeric_configuration_values(
    factory_function,
    field_name,
    value,
):

    configuration = make_configuration(
        **{field_name: value}
    )

    builder = make_builder(
        factory_function,
    )

    provider = factory_function(
        configuration,
        builder=builder,
    )

    assert provider is not None

    builder.assert_called_once()

    received = builder.call_args.args[0]

    assert isinstance(received, Settings)

    assert math.isfinite(
        getattr(received, field_name)
    )

    assert (
        getattr(received, field_name)
        == value
    )


# --------------------------------------------------
# DIRECT CONFIGURATION MUTATION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
@pytest.mark.parametrize(
    "field_name, value",
    [
        ("voice_enabled", "true"),
        ("voice_stt_enabled", 1),
        ("voice_tts_enabled", 1),
        ("voice_stt_cpu_threads", True),
        ("voice_sample_rate", 16000.0),
        ("voice_max_audio_bytes", "5242880"),
        ("voice_tts_speaking_rate", True),
        ("voice_default_language", 123),
    ],
)
def test_direct_mutation_cannot_bypass_factory(
    factory_function,
    field_name,
    value,
):

    configuration = make_configuration()

    setattr(
        configuration,
        field_name,
        value,
    )

    assert_configuration_rejected(
        factory_function,
        configuration,
    )


# --------------------------------------------------
# NONFINITE SCHEMA VALUES
# --------------------------------------------------


@pytest.mark.parametrize(
    "value",
    NONFINITE_VALUES,
)
def test_audio_duration_rejects_nonfinite(value):

    with pytest.raises(ValidationError):

        make_metadata(
            duration_seconds=value,
        )


@pytest.mark.parametrize(
    "value",
    NONFINITE_VALUES,
)
def test_tts_rate_rejects_nonfinite(value):

    with pytest.raises(ValidationError):

        TTSRequest(
            text="MADHU",
            speaking_rate=value,
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "start_seconds",
        "end_seconds",
    ],
)
@pytest.mark.parametrize(
    "value",
    NONFINITE_VALUES,
)
def test_segment_timestamps_reject_nonfinite(
    field_name,
    value,
):

    values = {
        "start_seconds": 0.0,
        "end_seconds": 0.5,
        "text": "MADHU",
    }

    values[field_name] = value

    with pytest.raises(ValidationError):

        STTSegment(**values)


@pytest.mark.parametrize(
    "field_name",
    [
        "language_probability",
        "processing_seconds",
    ],
)
@pytest.mark.parametrize(
    "value",
    NONFINITE_VALUES,
)
def test_stt_response_rejects_nonfinite(
    field_name,
    value,
):

    with pytest.raises(ValidationError):

        make_stt_response(
            **{field_name: value}
        )


@pytest.mark.parametrize(
    "value",
    NONFINITE_VALUES,
)
def test_tts_response_rejects_nonfinite(value):

    with pytest.raises(ValidationError):

        make_tts_response(
            processing_seconds=value,
        )


# --------------------------------------------------
# NESTED SCHEMA REVALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "field_name, value",
    [
        ("channels", True),
        ("channels", 1.0),
        ("sample_width_bytes", 2.0),
        ("sample_rate", 16000.0),
        ("duration_seconds", float("nan")),
    ],
)
def test_stt_revalidates_nested_audio_metadata(
    field_name,
    value,
):

    metadata = make_metadata().model_copy(
        update={
            field_name: value,
        },
    )

    with pytest.raises(ValidationError):

        make_stt_response(
            audio_metadata=metadata,
        )


@pytest.mark.parametrize(
    "field_name, value",
    [
        ("channels", True),
        ("channels", 1.0),
        ("sample_width_bytes", 2.0),
        ("sample_rate", 16000.0),
        ("duration_seconds", float("inf")),
    ],
)
def test_tts_revalidates_nested_audio_metadata(
    field_name,
    value,
):

    metadata = make_metadata().model_copy(
        update={
            field_name: value,
        },
    )

    with pytest.raises(ValidationError):

        make_tts_response(
            audio_metadata=metadata,
        )


def test_stt_revalidates_invalid_nested_segment():

    segment = STTSegment(
        start_seconds=0.0,
        end_seconds=0.5,
        text="MADHU",
    )

    invalid_segment = segment.model_copy(
        update={
            "end_seconds": -1.0,
        },
    )

    with pytest.raises(ValidationError):

        make_stt_response(
            segments=[invalid_segment],
        )


def test_stt_revalidation_rejects_mutated_segments():

    response = make_stt_response()

    response.segments.append(
        "invalid-segment"
    )

    with pytest.raises(ValidationError):

        STTResponse.model_validate(
            response,
        )


def test_tts_request_revalidates_model_copy():

    request = TTSRequest(
        text="MADHU",
    )

    invalid = request.model_copy(
        update={
            "sample_rate": 16000.0,
        },
    )

    with pytest.raises(ValidationError):

        TTSRequest.model_validate(
            invalid,
        )


# --------------------------------------------------
# SCHEMA PRIVACY TESTS
# --------------------------------------------------


def test_stt_request_hides_raw_audio():

    request = STTRequest(
        audio_data=PRIVATE_AUDIO,
    )

    assert (
        PRIVATE_AUDIO.decode()
        not in repr(request)
    )

    assert "audio_data" not in (
        request.model_dump()
    )

    assert "audio_data" not in (
        request.model_dump_json()
    )


def test_tts_request_repr_hides_text():

    request = TTSRequest(
        text=PRIVATE_TEXT,
    )

    assert PRIVATE_TEXT not in repr(request)


def test_stt_response_repr_hides_transcript():

    response = make_stt_response()

    assert PRIVATE_TEXT not in repr(response)


def test_segment_repr_hides_transcript():

    segment = STTSegment(
        start_seconds=0.0,
        end_seconds=0.5,
        text=PRIVATE_TEXT,
    )

    assert PRIVATE_TEXT not in repr(segment)


def test_tts_response_excludes_raw_audio():

    response = make_tts_response()

    assert "audio_data" not in (
        response.model_dump()
    )

    assert "audio_data" not in (
        response.model_dump_json()
    )

    assert "audio_data=" not in repr(response)


def test_validation_error_hides_private_text():

    with pytest.raises(
        ValidationError,
    ) as exc_info:

        TTSRequest(
            text=PRIVATE_TEXT * 1000,
        )

    assert PRIVATE_TEXT not in (
        str(exc_info.value)
    )


def test_validation_error_hides_private_audio():

    with pytest.raises(
        ValidationError,
    ) as exc_info:

        STTRequest(
            audio_data=PRIVATE_AUDIO.decode(),
        )

    assert PRIVATE_AUDIO.decode() not in (
        str(exc_info.value)
    )


def test_sanitized_error_details_exclude_input():

    with pytest.raises(
        ValidationError,
    ) as exc_info:

        TTSRequest(
            text=PRIVATE_TEXT * 1000,
        )

    safe_details = exc_info.value.errors(
        include_input=False,
        include_context=False,
        include_url=False,
    )

    assert PRIVATE_TEXT not in (
        repr(safe_details)
    )


# --------------------------------------------------
# FACTORY ERROR PRIVACY TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_factory_configuration_error_hides_input(
    factory_function,
):

    configuration = make_configuration(
        voice_stt_model=PRIVATE_TEXT,
    )

    builder = make_builder(
        factory_function,
    )

    with pytest.raises(
        VoiceConfigurationError,
    ) as exc_info:

        factory_function(
            configuration,
            builder=builder,
        )

    error = exc_info.value

    formatted = "".join(
        traceback.format_exception(
            type(error),
            error,
            error.__traceback__,
        )
    )

    assert PRIVATE_TEXT not in str(error)

    assert PRIVATE_TEXT not in repr(error)

    assert PRIVATE_TEXT not in formatted

    builder.assert_not_called()


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_factory_provider_error_hides_input(
    factory_function,
):

    builder = Mock(
        side_effect=RuntimeError(
            PRIVATE_TEXT,
        ),
    )

    with pytest.raises(
        VoiceProviderError,
    ) as exc_info:

        factory_function(
            make_configuration(),
            builder=builder,
        )

    error = exc_info.value

    formatted = "".join(
        traceback.format_exception(
            type(error),
            error,
            error.__traceback__,
        )
    )

    assert PRIVATE_TEXT not in str(error)

    assert PRIVATE_TEXT not in repr(error)

    assert PRIVATE_TEXT not in formatted

    builder.assert_called_once()


# --------------------------------------------------
# DISABLED FEATURE SECURITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_disabled_features_never_initialize(
    factory_function,
):

    configuration = make_configuration(
        voice_enabled=False,
        voice_stt_enabled=False,
        voice_tts_enabled=False,
    )

    builder = make_builder(
        factory_function,
    )

    with pytest.raises(VoiceDisabledError):

        factory_function(
            configuration,
            builder=builder,
        )

    builder.assert_not_called()


@pytest.mark.parametrize(
    "factory_function",
    FACTORIES,
)
def test_factory_preserves_global_configuration(
    factory_function,
):

    original = settings.model_dump()

    factory_function(
        make_configuration(),
        builder=make_builder(
            factory_function,
        ),
    )

    assert settings.model_dump() == original
