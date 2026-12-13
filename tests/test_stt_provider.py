
import inspect
import io
import wave

from abc import ABC

import pytest

from app.core.config import settings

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
    AudioMetadata,
    STTRequest,
    STTSegment,
    STTResponse,
)

from app.services.audio_validation import (
    validate_wav_audio,
)

from app.services.voice_providers.stt_base import (
    BaseSTTProvider,
)


# --------------------------------------------------
# TEST FIXTURES
# --------------------------------------------------


@pytest.fixture
def audio_data():

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:

        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)

        audio.writeframes(
            b"\x00\x00" * 16000
        )

    return buffer.getvalue()


@pytest.fixture
def audio_metadata(audio_data):

    configuration = settings.model_copy(
        update={
            "voice_max_audio_bytes": 1024 * 1024,
            "voice_max_audio_duration_seconds": 60,
        },
    )

    return validate_wav_audio(
        audio_data,
        configuration=configuration,
    )


@pytest.fixture
def stt_request(audio_data):

    return STTRequest(
        audio_data=audio_data,
        language="en",
        include_timestamps=False,
    )


# --------------------------------------------------
# MOCK SPEECH-TO-TEXT PROVIDER
# --------------------------------------------------


class MockSTTProvider(BaseSTTProvider):
    """Deterministic provider used only for contract tests."""

    def __init__(self, error=None):

        self.error = error

        self.requests = []

    @property
    def provider_name(self) -> str:

        return "mock_stt"

    def transcribe(
        self,
        request: STTRequest,
        *,
        audio_metadata: AudioMetadata,
    ) -> STTResponse:

        self.requests.append(
            (request, audio_metadata)
        )

        if self.error is not None:

            raise self.error

        language = request.language or "en"

        transcripts = {
            "en": "Welcome to MADHU.",
            "te": "మధుకు స్వాగతం.",
            "hi": "मधु में आपका स्वागत है।",
        }

        text = transcripts[language]

        segments = []

        if request.include_timestamps:

            segments.append(
                STTSegment(
                    start_seconds=0.0,
                    end_seconds=min(
                        0.5,
                        audio_metadata.duration_seconds,
                    ),
                    text=text,
                )
            )

        return STTResponse(
            text=text,
            language=language,
            language_probability=0.99,
            provider=self.provider_name,
            model="mock-stt-model",
            audio_metadata=audio_metadata,
            processing_seconds=0.1,
            segments=segments,
        )


@pytest.fixture
def provider():

    return MockSTTProvider()


# --------------------------------------------------
# ABSTRACT INTERFACE TESTS
# --------------------------------------------------


def test_stt_provider_inherits_abc():

    assert issubclass(
        BaseSTTProvider,
        ABC,
    )


def test_stt_provider_is_abstract():

    assert inspect.isabstract(
        BaseSTTProvider,
    )


def test_expected_abstract_members():

    assert BaseSTTProvider.__abstractmethods__ == {
        "provider_name",
        "transcribe",
    }


def test_abstract_provider_cannot_be_instantiated():

    with pytest.raises(TypeError):

        BaseSTTProvider()


def test_provider_name_is_abstract_property():

    descriptor = inspect.getattr_static(
        BaseSTTProvider,
        "provider_name",
    )

    assert isinstance(
        descriptor,
        property,
    )

    assert descriptor.__isabstractmethod__ is True


def test_transcribe_is_abstract_method():

    assert (
        BaseSTTProvider.transcribe.__isabstractmethod__
        is True
    )


def test_provider_missing_name_is_abstract():

    class IncompleteProvider(BaseSTTProvider):

        def transcribe(
            self,
            request,
            *,
            audio_metadata,
        ):

            raise NotImplementedError

    assert inspect.isabstract(
        IncompleteProvider,
    )

    with pytest.raises(TypeError):

        IncompleteProvider()


def test_provider_missing_transcribe_is_abstract():

    class IncompleteProvider(BaseSTTProvider):

        @property
        def provider_name(self):

            return "incomplete"

    assert inspect.isabstract(
        IncompleteProvider,
    )

    with pytest.raises(TypeError):

        IncompleteProvider()


def test_provider_missing_both_members():

    class IncompleteProvider(BaseSTTProvider):

        pass

    with pytest.raises(TypeError):

        IncompleteProvider()


def test_concrete_provider_is_instantiable(provider):

    assert isinstance(
        provider,
        BaseSTTProvider,
    )

    assert not inspect.isabstract(
        type(provider),
    )


# --------------------------------------------------
# METHOD SIGNATURE TESTS
# --------------------------------------------------


def test_transcribe_parameter_names():

    signature = inspect.signature(
        BaseSTTProvider.transcribe,
    )

    assert list(signature.parameters) == [
        "self",
        "request",
        "audio_metadata",
    ]


def test_transcribe_request_annotation():

    signature = inspect.signature(
        BaseSTTProvider.transcribe,
    )

    assert (
        signature.parameters["request"].annotation
        is STTRequest
    )


def test_transcribe_metadata_annotation():

    signature = inspect.signature(
        BaseSTTProvider.transcribe,
    )

    assert (
        signature.parameters[
            "audio_metadata"
        ].annotation
        is AudioMetadata
    )


def test_transcribe_response_annotation():

    signature = inspect.signature(
        BaseSTTProvider.transcribe,
    )

    assert (
        signature.return_annotation
        is STTResponse
    )


def test_metadata_parameter_is_keyword_only():

    signature = inspect.signature(
        BaseSTTProvider.transcribe,
    )

    assert (
        signature.parameters["audio_metadata"].kind
        is inspect.Parameter.KEYWORD_ONLY
    )


def test_metadata_parameter_is_required():

    signature = inspect.signature(
        BaseSTTProvider.transcribe,
    )

    assert (
        signature.parameters["audio_metadata"].default
        is inspect.Parameter.empty
    )


def test_provider_name_return_annotation():

    signature = inspect.signature(
        BaseSTTProvider.provider_name.fget,
    )

    assert signature.return_annotation is str


def test_transcribe_interface_is_synchronous():

    assert not inspect.iscoroutinefunction(
        BaseSTTProvider.transcribe,
    )


def test_missing_metadata_argument_rejected(
    provider,
    stt_request,
):

    with pytest.raises(TypeError):

        provider.transcribe(
            stt_request,
        )


def test_positional_metadata_argument_rejected(
    provider,
    stt_request,
    audio_metadata,
):

    with pytest.raises(TypeError):

        provider.transcribe(
            stt_request,
            audio_metadata,
        )


def test_unexpected_argument_rejected(
    provider,
    stt_request,
    audio_metadata,
):

    with pytest.raises(TypeError):

        provider.transcribe(
            stt_request,
            audio_metadata=audio_metadata,
            unexpected=True,
        )


# --------------------------------------------------
# PROVIDER IDENTIFICATION TESTS
# --------------------------------------------------


def test_provider_name_is_string(provider):

    assert isinstance(
        provider.provider_name,
        str,
    )


def test_provider_name_is_nonempty(provider):

    assert provider.provider_name.strip()


def test_provider_name_is_stable(provider):

    assert (
        provider.provider_name
        == provider.provider_name
        == "mock_stt"
    )


def test_provider_name_matches_response(
    provider,
    stt_request,
    audio_metadata,
):

    response = provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    assert response.provider == (
        provider.provider_name
    )


# --------------------------------------------------
# STANDARDIZED RESPONSE TESTS
# --------------------------------------------------


def test_standardized_response_type(
    provider,
    stt_request,
    audio_metadata,
):

    response = provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    assert isinstance(
        response,
        STTResponse,
    )


def test_standardized_response_fields(
    provider,
    stt_request,
    audio_metadata,
):

    response = provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    assert response.text == "Welcome to MADHU."

    assert response.language == "en"

    assert response.language_probability == 0.99

    assert response.provider == "mock_stt"

    assert response.model == "mock-stt-model"

    assert response.processing_seconds == 0.1

    assert response.segments == []


def test_original_audio_metadata_preserved(
    provider,
    stt_request,
    audio_metadata,
):

    response = provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    assert response.audio_metadata == (
        audio_metadata
    )

    assert response.audio_metadata.size_bytes == (
        len(stt_request.audio_data)
    )

    assert response.audio_metadata.frame_count == 16000

    assert response.audio_metadata.duration_seconds == 1.0


def test_response_can_be_revalidated(
    provider,
    stt_request,
    audio_metadata,
):

    response = provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    validated = STTResponse.model_validate(
        response,
    )

    assert validated == response


def test_response_serialization_round_trip(
    provider,
    stt_request,
    audio_metadata,
):

    response = provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    restored = STTResponse.model_validate_json(
        response.model_dump_json(),
    )

    assert restored == response


# --------------------------------------------------
# LANGUAGE SELECTION CONTRACT TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_explicit_language_selection(
    provider,
    audio_data,
    audio_metadata,
    language,
):

    request = STTRequest(
        audio_data=audio_data,
        language=language,
    )

    response = provider.transcribe(
        request,
        audio_metadata=audio_metadata,
    )

    assert response.language == language

    assert response.text.strip()


@pytest.mark.parametrize(
    "language, expected_text",
    [
        ("en", "Welcome to MADHU."),
        ("te", "మధుకు స్వాగతం."),
        ("hi", "मधु में आपका स्वागत है।"),
    ],
)
def test_multilingual_text_preservation(
    provider,
    audio_data,
    audio_metadata,
    language,
    expected_text,
):

    request = STTRequest(
        audio_data=audio_data,
        language=language,
    )

    response = provider.transcribe(
        request,
        audio_metadata=audio_metadata,
    )

    assert response.text == expected_text

    restored = STTResponse.model_validate_json(
        response.model_dump_json(),
    )

    assert restored.text == expected_text


def test_automatic_language_selection_contract(
    provider,
    audio_data,
    audio_metadata,
):

    request = STTRequest(
        audio_data=audio_data,
        language=None,
    )

    response = provider.transcribe(
        request,
        audio_metadata=audio_metadata,
    )

    assert request.language is None

    assert response.language == "en"


# --------------------------------------------------
# TIMESTAMP CONTRACT TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi", None],
)
@pytest.mark.parametrize(
    "include_timestamps",
    [True, False],
)
def test_timestamp_preferences(
    provider,
    audio_data,
    audio_metadata,
    language,
    include_timestamps,
):

    request = STTRequest(
        audio_data=audio_data,
        language=language,
        include_timestamps=include_timestamps,
    )

    response = provider.transcribe(
        request,
        audio_metadata=audio_metadata,
    )

    if include_timestamps:

        assert len(response.segments) == 1

        segment = response.segments[0]

        assert isinstance(
            segment,
            STTSegment,
        )

        assert segment.start_seconds == 0.0

        assert segment.end_seconds == 0.5

        assert segment.text == response.text

        assert (
            segment.end_seconds
            <= audio_metadata.duration_seconds
        )

    else:

        assert response.segments == []


def test_timestamp_default_is_disabled(
    provider,
    audio_data,
    audio_metadata,
):

    request = STTRequest(
        audio_data=audio_data,
    )

    assert request.include_timestamps is False

    response = provider.transcribe(
        request,
        audio_metadata=audio_metadata,
    )

    assert response.segments == []


def test_timestamp_serialization(
    provider,
    audio_data,
    audio_metadata,
):

    request = STTRequest(
        audio_data=audio_data,
        include_timestamps=True,
    )

    response = provider.transcribe(
        request,
        audio_metadata=audio_metadata,
    )

    restored = STTResponse.model_validate_json(
        response.model_dump_json(),
    )

    assert restored.segments == response.segments


# --------------------------------------------------
# STANDARDIZED EXCEPTION CONTRACT TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_class",
    [
        VoiceDisabledError,
        VoiceConfigurationError,
        VoiceAuthenticationError,
        VoiceRequestError,
        VoiceAudioValidationError,
        VoiceUnsupportedFormatError,
        VoiceAudioTooLargeError,
        VoiceAudioDurationError,
        VoiceNoSpeechError,
        VoiceResponseError,
    ],
)
def test_nonretryable_provider_errors(
    stt_request,
    audio_metadata,
    error_class,
):

    original_error = error_class()

    provider = MockSTTProvider(
        error=original_error,
    )

    with pytest.raises(error_class) as exc_info:

        provider.transcribe(
            stt_request,
            audio_metadata=audio_metadata,
        )

    assert exc_info.value is original_error

    assert isinstance(
        exc_info.value,
        VoiceError,
    )

    assert exc_info.value.retryable is False

    assert str(exc_info.value) == (
        error_class.default_message
    )


@pytest.mark.parametrize(
    "error_class",
    [
        VoiceTimeoutError,
        VoiceConnectionError,
        VoiceRateLimitError,
        VoiceProviderError,
        VoiceResourceBusyError,
    ],
)
def test_retryable_provider_errors(
    stt_request,
    audio_metadata,
    error_class,
):

    original_error = error_class()

    provider = MockSTTProvider(
        error=original_error,
    )

    with pytest.raises(error_class) as exc_info:

        provider.transcribe(
            stt_request,
            audio_metadata=audio_metadata,
        )

    assert exc_info.value is original_error

    assert isinstance(
        exc_info.value,
        VoiceError,
    )

    assert exc_info.value.retryable is True

    assert str(exc_info.value) == (
        error_class.default_message
    )


def test_no_speech_error_contract(
    stt_request,
    audio_metadata,
):

    provider = MockSTTProvider(
        error=VoiceNoSpeechError(),
    )

    with pytest.raises(VoiceNoSpeechError) as exc_info:

        provider.transcribe(
            stt_request,
            audio_metadata=audio_metadata,
        )

    assert exc_info.value.error_code == (
        "voice_no_speech"
    )

    assert exc_info.value.retryable is False


def test_timeout_error_contract(
    stt_request,
    audio_metadata,
):

    provider = MockSTTProvider(
        error=VoiceTimeoutError(),
    )

    with pytest.raises(VoiceTimeoutError) as exc_info:

        provider.transcribe(
            stt_request,
            audio_metadata=audio_metadata,
        )

    assert exc_info.value.error_code == (
        "voice_timeout"
    )

    assert exc_info.value.retryable is True


def test_mock_provider_does_not_retry_automatically(
    stt_request,
    audio_metadata,
):

    provider = MockSTTProvider(
        error=VoiceTimeoutError(),
    )

    with pytest.raises(VoiceTimeoutError):

        provider.transcribe(
            stt_request,
            audio_metadata=audio_metadata,
        )

    assert len(provider.requests) == 1


# --------------------------------------------------
# REQUEST INTEGRITY AND PRIVACY TESTS
# --------------------------------------------------


def test_mock_provider_receives_original_request(
    provider,
    stt_request,
    audio_metadata,
):

    provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    assert len(provider.requests) == 1

    received_request, received_metadata = (
        provider.requests[0]
    )

    assert received_request is stt_request

    assert received_metadata is audio_metadata


def test_request_remains_unchanged(
    provider,
    stt_request,
    audio_metadata,
):

    original_audio = stt_request.audio_data

    original_language = stt_request.language

    original_timestamps = (
        stt_request.include_timestamps
    )

    provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    assert stt_request.audio_data == original_audio

    assert stt_request.language == original_language

    assert (
        stt_request.include_timestamps
        == original_timestamps
    )


def test_audio_metadata_remains_unchanged(
    provider,
    stt_request,
    audio_metadata,
):

    original = audio_metadata.model_dump()

    provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    assert audio_metadata.model_dump() == original


def test_request_repr_excludes_audio(
    stt_request,
):

    assert "audio_data=" not in repr(
        stt_request,
    )


def test_request_serialization_excludes_audio(
    stt_request,
):

    assert "audio_data" not in (
        stt_request.model_dump()
    )

    assert "audio_data" not in (
        stt_request.model_dump_json()
    )


def test_response_repr_excludes_transcription(
    provider,
    stt_request,
    audio_metadata,
):

    response = provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    assert response.text not in repr(
        response,
    )


def test_response_contains_no_raw_audio(
    provider,
    stt_request,
    audio_metadata,
):

    response = provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    assert "audio_data" not in (
        response.model_dump()
    )

    assert "audio_data" not in (
        response.model_dump_json()
    )


def test_provider_error_does_not_expose_audio(
    stt_request,
    audio_metadata,
):

    provider = MockSTTProvider(
        error=VoiceProviderError(),
    )

    with pytest.raises(VoiceProviderError) as exc_info:

        provider.transcribe(
            stt_request,
            audio_metadata=audio_metadata,
        )

    assert str(exc_info.value) == (
        VoiceProviderError.default_message
    )

    assert repr(stt_request.audio_data) not in (
        str(exc_info.value)
    )


# --------------------------------------------------
# PROVIDER REUSABILITY TESTS
# --------------------------------------------------


def test_repeated_transcription_is_deterministic(
    provider,
    stt_request,
    audio_metadata,
):

    first = provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    second = provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    assert first == second

    assert len(provider.requests) == 2


def test_separate_provider_instances_are_independent(
    stt_request,
    audio_metadata,
):

    first_provider = MockSTTProvider()

    second_provider = MockSTTProvider()

    first_provider.transcribe(
        stt_request,
        audio_metadata=audio_metadata,
    )

    assert len(first_provider.requests) == 1

    assert second_provider.requests == []


def test_response_segments_are_not_shared(
    provider,
    audio_data,
    audio_metadata,
):

    request = STTRequest(
        audio_data=audio_data,
        include_timestamps=True,
    )

    first = provider.transcribe(
        request,
        audio_metadata=audio_metadata,
    )

    second = provider.transcribe(
        request,
        audio_metadata=audio_metadata,
    )

    assert first.segments == second.segments

    assert first.segments is not second.segments


def test_multiple_language_requests(
    provider,
    audio_data,
    audio_metadata,
):

    languages = ["en", "te", "hi"]

    responses = []

    for language in languages:

        request = STTRequest(
            audio_data=audio_data,
            language=language,
        )

        response = provider.transcribe(
            request,
            audio_metadata=audio_metadata,
        )

        responses.append(response)

    assert [
        response.language
        for response in responses
    ] == languages

    assert len(provider.requests) == 3
