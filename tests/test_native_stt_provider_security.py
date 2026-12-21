
import pytest

from app.core import voice_exceptions as errors

from app.schemas.voice import (
    AudioMetadata,
    STTRequest,
    STTResponse,
)

from app.services.voice_providers.language_routing import (
    resolve_explicit_language_route,
)

from app.services.voice_providers.multilingual_provider import (
    MultilingualSTTProvider,
)


@pytest.mark.parametrize(
    "error_type",
    errors._SAFE_VOICE_ERROR_TYPES,
)
def test_trusted_error_reconstructed(error_type):

    original = error_type()

    original.args = ("private-provider-information",)

    sanitized = errors.sanitize_voice_error(original)

    assert type(sanitized) is error_type

    assert sanitized is not original

    assert "private-provider" not in str(sanitized)

    assert str(sanitized) == str(error_type())


def test_unknown_subclass_rejected():

    class UnknownError(errors.VoiceError):
        pass

    sanitized = errors.sanitize_voice_error(
        UnknownError()
    )

    assert type(sanitized) is errors.VoiceProviderError


def test_forged_module_identity_rejected():

    class ForgedError(errors.VoiceError):
        pass

    ForgedError.__module__ = errors.VoiceError.__module__

    sanitized = errors.sanitize_voice_error(
        ForgedError()
    )

    assert type(sanitized) is errors.VoiceProviderError


def test_unknown_native_exception_sanitized():

    sanitized = errors.sanitize_voice_error(
        RuntimeError("private-native-information")
    )

    assert type(sanitized) is errors.VoiceProviderError

    assert "private-native" not in str(sanitized)


@pytest.fixture
def child_response():

    metadata = AudioMetadata(
        size_bytes=32044,
        duration_seconds=1.0,
        sample_rate=16000,
        channels=1,
        sample_width_bytes=2,
        frame_count=16000,
    )

    request = STTRequest(
        audio_data=b"synthetic-test",
        language="en",
    )

    route = resolve_explicit_language_route("en")

    response = STTResponse(
        text="Hello",
        language="en",
        provider=route.provider,
        model=route.model,
        audio_metadata=metadata,
        processing_seconds=0.1,
        segments=[],
    )

    return response, request, metadata, route


def test_clean_child_response_accepted(child_response):

    response, request, metadata, route = child_response

    result = MultilingualSTTProvider._validate_child_response(
        response,
        request,
        metadata,
        route,
    )

    assert result == response


@pytest.mark.parametrize(
    "updates",
    [
        {"language_source": "explicit"},
        {"language_source": "conversation"},
        {"language_source": "automatic"},
        {"speech_samples": 8000},
        {
            "language_source": "automatic",
            "speech_samples": 8000,
        },
        {"language_probability": 0.95},
    ],
)
def test_untrusted_child_metadata_rejected(
    child_response,
    updates,
):

    response, request, metadata, route = child_response

    modified = response.model_copy(update=updates)

    with pytest.raises(errors.VoiceResponseError):

        MultilingualSTTProvider._validate_child_response(
            modified,
            request,
            metadata,
            route,
        )
