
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
    TTSRequest,
    TTSResponse,
)

from app.services.audio_validation import (
    validate_wav_audio,
)

from app.services.voice_providers.tts_base import (
    BaseTTSProvider,
)


# --------------------------------------------------
# TEST CONSTANTS
# --------------------------------------------------


SUPPORTED_LANGUAGES = (
    "en",
    "te",
    "hi",
)

SUPPORTED_SAMPLE_RATES = (
    8000,
    16000,
    24000,
    44100,
    48000,
)

SUPPORTED_SPEAKING_RATES = (
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
)

LANGUAGE_TEXTS = {
    "en": "Welcome to MADHU.",
    "te": "\u0c2e\u0c27\u0c41\u0c15\u0c41 "
          "\u0c38\u0c4d\u0c35\u0c3e\u0c17\u0c24\u0c02.",
    "hi": "\u092e\u0927\u0941 "
          "\u092e\u0947\u0902 "
          "\u0938\u094d\u0935\u093e\u0917\u0924 "
          "\u0939\u0948\u0964",
}


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


def make_configuration():

    return settings.model_copy(
        update={
            "voice_enabled": False,
            "voice_stt_enabled": False,
            "voice_tts_enabled": False,
            "voice_max_audio_bytes": (
                5 * 1024 * 1024
            ),
            "voice_max_audio_duration_seconds": 60,
        },
    )


def make_request(**overrides):

    values = {
        "text": "Welcome to MADHU.",
        "language": "en",
        "voice": None,
        "speaking_rate": 1.0,
        "audio_format": "wav",
        "sample_rate": 16000,
    }

    values.update(overrides)

    return TTSRequest(**values)


# --------------------------------------------------
# MOCK TTS PROVIDER
# --------------------------------------------------


class MockTTSProvider(BaseTTSProvider):
    """
    Deterministic mock provider for interface testing.

    Generates silent PCM WAV audio without performing
    actual speech synthesis.
    """

    def __init__(self, error=None):

        self.error = error

        self.requests = []

    @property
    def provider_name(self) -> str:

        return "mock_tts"

    def synthesize(
        self,
        request: TTSRequest,
    ) -> TTSResponse:

        self.requests.append(request)

        if self.error is not None:

            raise self.error

        supported_voices = {
            "en": "mock-en",
            "te": "mock-te",
            "hi": "mock-hi",
        }

        default_voice = supported_voices[
            request.language
        ]

        selected_voice = (
            request.voice or default_voice
        )

        if selected_voice != default_voice:

            raise VoiceRequestError()

        frame_count = max(
            1,
            round(
                request.sample_rate
                / request.speaking_rate
            ),
        )

        buffer = io.BytesIO()

        with wave.open(buffer, "wb") as audio:

            audio.setnchannels(1)

            audio.setsampwidth(2)

            audio.setframerate(
                request.sample_rate,
            )

            audio.writeframes(
                b"\x00\x00" * frame_count
            )

        audio_data = buffer.getvalue()

        metadata = validate_wav_audio(
            audio_data,
            configuration=make_configuration(),
        )

        return TTSResponse(
            audio_data=audio_data,
            audio_metadata=metadata,
            language=request.language,
            voice=selected_voice,
            provider=self.provider_name,
            model="mock-tts-model",
            processing_seconds=0.1,
        )


@pytest.fixture
def provider():

    return MockTTSProvider()


@pytest.fixture
def tts_request():

    return make_request()


# --------------------------------------------------
# ABSTRACT INTERFACE TESTS
# --------------------------------------------------


def test_tts_provider_inherits_abc():

    assert issubclass(
        BaseTTSProvider,
        ABC,
    )


def test_tts_provider_is_abstract():

    assert inspect.isabstract(
        BaseTTSProvider,
    )


def test_expected_abstract_members():

    assert BaseTTSProvider.__abstractmethods__ == {
        "provider_name",
        "synthesize",
    }


def test_abstract_provider_cannot_be_instantiated():

    with pytest.raises(TypeError):

        BaseTTSProvider()


def test_provider_name_is_abstract_property():

    descriptor = inspect.getattr_static(
        BaseTTSProvider,
        "provider_name",
    )

    assert isinstance(
        descriptor,
        property,
    )

    assert descriptor.__isabstractmethod__ is True


def test_synthesize_is_abstract_method():

    assert (
        BaseTTSProvider.synthesize.__isabstractmethod__
        is True
    )


def test_provider_missing_name_is_abstract():

    class IncompleteProvider(BaseTTSProvider):

        def synthesize(self, request):

            raise NotImplementedError

    assert inspect.isabstract(
        IncompleteProvider,
    )

    with pytest.raises(TypeError):

        IncompleteProvider()


def test_provider_missing_synthesize_is_abstract():

    class IncompleteProvider(BaseTTSProvider):

        @property
        def provider_name(self):

            return "incomplete"

    assert inspect.isabstract(
        IncompleteProvider,
    )

    with pytest.raises(TypeError):

        IncompleteProvider()


def test_provider_missing_both_members():

    class IncompleteProvider(BaseTTSProvider):

        pass

    with pytest.raises(TypeError):

        IncompleteProvider()


def test_concrete_provider_is_instantiable(provider):

    assert isinstance(
        provider,
        BaseTTSProvider,
    )

    assert not inspect.isabstract(
        type(provider),
    )


# --------------------------------------------------
# METHOD SIGNATURE TESTS
# --------------------------------------------------


def test_synthesize_parameter_names():

    signature = inspect.signature(
        BaseTTSProvider.synthesize,
    )

    assert list(signature.parameters) == [
        "self",
        "request",
    ]


def test_synthesize_request_annotation():

    signature = inspect.signature(
        BaseTTSProvider.synthesize,
    )

    assert (
        signature.parameters["request"].annotation
        is TTSRequest
    )


def test_synthesize_response_annotation():

    signature = inspect.signature(
        BaseTTSProvider.synthesize,
    )

    assert (
        signature.return_annotation
        is TTSResponse
    )


def test_request_parameter_is_required():

    signature = inspect.signature(
        BaseTTSProvider.synthesize,
    )

    assert (
        signature.parameters["request"].default
        is inspect.Parameter.empty
    )


def test_request_parameter_kind():

    signature = inspect.signature(
        BaseTTSProvider.synthesize,
    )

    assert (
        signature.parameters["request"].kind
        is inspect.Parameter.POSITIONAL_OR_KEYWORD
    )


def test_provider_name_return_annotation():

    signature = inspect.signature(
        BaseTTSProvider.provider_name.fget,
    )

    assert signature.return_annotation is str


def test_synthesize_interface_is_synchronous():

    assert not inspect.iscoroutinefunction(
        BaseTTSProvider.synthesize,
    )


def test_missing_request_argument_rejected(provider):

    with pytest.raises(TypeError):

        provider.synthesize()


def test_unexpected_argument_rejected(
    provider,
    tts_request,
):

    with pytest.raises(TypeError):

        provider.synthesize(
            tts_request,
            unexpected=True,
        )


def test_extra_positional_argument_rejected(
    provider,
    tts_request,
):

    with pytest.raises(TypeError):

        provider.synthesize(
            tts_request,
            True,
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
        == "mock_tts"
    )


def test_provider_name_matches_response(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    assert response.provider == (
        provider.provider_name
    )


# --------------------------------------------------
# STANDARDIZED RESPONSE TESTS
# --------------------------------------------------


def test_standardized_response_type(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    assert isinstance(
        response,
        TTSResponse,
    )


def test_standardized_response_fields(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    assert response.language == "en"

    assert response.voice == "mock-en"

    assert response.provider == "mock_tts"

    assert response.model == "mock-tts-model"

    assert response.processing_seconds == 0.1

    assert type(response.audio_data) is bytes

    assert response.audio_data


def test_audio_metadata_type(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    assert isinstance(
        response.audio_metadata,
        AudioMetadata,
    )


def test_default_audio_metadata(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    metadata = response.audio_metadata

    assert metadata.audio_format == "wav"

    assert metadata.content_type == "audio/wav"

    assert metadata.size_bytes == 32044

    assert metadata.duration_seconds == 1.0

    assert metadata.sample_rate == 16000

    assert metadata.channels == 1

    assert metadata.sample_width_bytes == 2

    assert metadata.frame_count == 16000


def test_generated_audio_size_matches_metadata(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    assert len(response.audio_data) == (
        response.audio_metadata.size_bytes
    )


def test_generated_audio_metadata_correspondence(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    metadata = validate_wav_audio(
        response.audio_data,
        configuration=make_configuration(),
    )

    assert metadata == response.audio_metadata


def test_generated_audio_has_valid_wav_signature(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    assert response.audio_data[:4] == b"RIFF"

    assert response.audio_data[8:12] == b"WAVE"


def test_generated_audio_can_be_decoded(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    with wave.open(
        io.BytesIO(response.audio_data),
        "rb",
    ) as audio:

        assert audio.getcomptype() == "NONE"

        assert audio.getnchannels() == 1

        assert audio.getsampwidth() == 2

        assert audio.getframerate() == 16000

        assert audio.getnframes() == 16000

        frames = audio.readframes(16000)

        assert len(frames) == 32000

        assert audio.readframes(1) == b""


def test_response_can_be_revalidated(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    validated = TTSResponse.model_validate(
        response,
    )

    assert validated == response


# --------------------------------------------------
# LANGUAGE CONTRACT TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "language",
    SUPPORTED_LANGUAGES,
)
def test_language_selection(
    provider,
    language,
):

    request = make_request(
        text=LANGUAGE_TEXTS[language],
        language=language,
    )

    response = provider.synthesize(
        request,
    )

    assert response.language == language

    assert response.audio_data


@pytest.mark.parametrize(
    "language",
    SUPPORTED_LANGUAGES,
)
def test_multilingual_request_preservation(
    provider,
    language,
):

    request = make_request(
        text=LANGUAGE_TEXTS[language],
        language=language,
    )

    provider.synthesize(request)

    assert provider.requests[-1].text == (
        LANGUAGE_TEXTS[language]
    )

    assert provider.requests[-1].language == (
        language
    )


# --------------------------------------------------
# VOICE SELECTION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "language",
    SUPPORTED_LANGUAGES,
)
def test_default_voice_selection(
    provider,
    language,
):

    request = make_request(
        language=language,
        voice=None,
    )

    response = provider.synthesize(
        request,
    )

    assert response.voice == (
        f"mock-{language}"
    )


@pytest.mark.parametrize(
    "language",
    SUPPORTED_LANGUAGES,
)
def test_explicit_voice_selection(
    provider,
    language,
):

    request = make_request(
        language=language,
        voice=f"mock-{language}",
    )

    response = provider.synthesize(
        request,
    )

    assert response.voice == request.voice


@pytest.mark.parametrize(
    "voice",
    [
        "unknown",
        "unsupported-voice",
        "mock-fr",
        "MOCK-EN",
        "mock-en-2",
    ],
)
def test_unsupported_voice_rejected(
    provider,
    voice,
):

    request = make_request(
        voice=voice,
    )

    with pytest.raises(VoiceRequestError) as exc_info:

        provider.synthesize(request)

    assert exc_info.value.retryable is False


@pytest.mark.parametrize(
    "language, voice",
    [
        ("en", "mock-te"),
        ("en", "mock-hi"),
        ("te", "mock-en"),
        ("te", "mock-hi"),
        ("hi", "mock-en"),
        ("hi", "mock-te"),
    ],
)
def test_incompatible_language_voice_rejected(
    provider,
    language,
    voice,
):

    request = make_request(
        language=language,
        voice=voice,
    )

    with pytest.raises(VoiceRequestError):

        provider.synthesize(request)


def test_unsupported_voice_error_is_sanitized(
    provider,
):

    private_voice = "private-customer-voice"

    request = make_request(
        voice=private_voice,
    )

    with pytest.raises(VoiceRequestError) as exc_info:

        provider.synthesize(request)

    assert private_voice not in str(
        exc_info.value,
    )


# --------------------------------------------------
# SAMPLE RATE CONTRACT TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "sample_rate",
    SUPPORTED_SAMPLE_RATES,
)
def test_requested_sample_rate_preserved(
    provider,
    sample_rate,
):

    request = make_request(
        sample_rate=sample_rate,
    )

    response = provider.synthesize(
        request,
    )

    assert (
        response.audio_metadata.sample_rate
        == sample_rate
    )

    assert (
        response.audio_metadata.frame_count
        == sample_rate
    )

    assert (
        response.audio_metadata.duration_seconds
        == 1.0
    )


@pytest.mark.parametrize(
    "sample_rate",
    SUPPORTED_SAMPLE_RATES,
)
def test_sample_rate_matches_decoded_audio(
    provider,
    sample_rate,
):

    request = make_request(
        sample_rate=sample_rate,
    )

    response = provider.synthesize(
        request,
    )

    with wave.open(
        io.BytesIO(response.audio_data),
        "rb",
    ) as audio:

        assert audio.getframerate() == sample_rate

        assert audio.getnframes() == sample_rate


# --------------------------------------------------
# SPEAKING RATE CONTRACT TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "speaking_rate",
    SUPPORTED_SPEAKING_RATES,
)
def test_speaking_rate_contract(
    provider,
    speaking_rate,
):

    request = make_request(
        speaking_rate=speaking_rate,
    )

    response = provider.synthesize(
        request,
    )

    expected_frames = round(
        request.sample_rate
        / speaking_rate
    )

    assert (
        response.audio_metadata.frame_count
        == expected_frames
    )

    assert (
        response.audio_metadata.duration_seconds
        == expected_frames / request.sample_rate
    )


@pytest.mark.parametrize(
    "sample_rate",
    SUPPORTED_SAMPLE_RATES,
)
@pytest.mark.parametrize(
    "speaking_rate",
    SUPPORTED_SPEAKING_RATES,
)
def test_sample_rate_and_speaking_rate_combinations(
    provider,
    sample_rate,
    speaking_rate,
):

    request = make_request(
        sample_rate=sample_rate,
        speaking_rate=speaking_rate,
    )

    response = provider.synthesize(
        request,
    )

    expected_frames = round(
        sample_rate / speaking_rate
    )

    metadata = response.audio_metadata

    assert metadata.sample_rate == sample_rate

    assert metadata.frame_count == expected_frames

    assert metadata.duration_seconds == (
        expected_frames / sample_rate
    )

    assert metadata.size_bytes == (
        44 + expected_frames * 2
    )

    validated = validate_wav_audio(
        response.audio_data,
        configuration=make_configuration(),
    )

    assert validated == metadata


def test_faster_mock_rate_reduces_audio_duration(
    provider,
):

    slow = provider.synthesize(
        make_request(speaking_rate=0.5)
    )

    normal = provider.synthesize(
        make_request(speaking_rate=1.0)
    )

    fast = provider.synthesize(
        make_request(speaking_rate=2.0)
    )

    assert (
        slow.audio_metadata.duration_seconds
        > normal.audio_metadata.duration_seconds
        > fast.audio_metadata.duration_seconds
    )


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
    tts_request,
    error_class,
):

    original_error = error_class()

    provider = MockTTSProvider(
        error=original_error,
    )

    with pytest.raises(error_class) as exc_info:

        provider.synthesize(tts_request)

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
    tts_request,
    error_class,
):

    original_error = error_class()

    provider = MockTTSProvider(
        error=original_error,
    )

    with pytest.raises(error_class) as exc_info:

        provider.synthesize(tts_request)

    assert exc_info.value is original_error

    assert isinstance(
        exc_info.value,
        VoiceError,
    )

    assert exc_info.value.retryable is True

    assert str(exc_info.value) == (
        error_class.default_message
    )


def test_invalid_response_error_contract(
    tts_request,
):

    provider = MockTTSProvider(
        error=VoiceResponseError(),
    )

    with pytest.raises(VoiceResponseError) as exc_info:

        provider.synthesize(tts_request)

    assert exc_info.value.error_code == (
        "voice_response_error"
    )

    assert exc_info.value.retryable is False


def test_timeout_error_contract(
    tts_request,
):

    provider = MockTTSProvider(
        error=VoiceTimeoutError(),
    )

    with pytest.raises(VoiceTimeoutError) as exc_info:

        provider.synthesize(tts_request)

    assert exc_info.value.error_code == (
        "voice_timeout"
    )

    assert exc_info.value.retryable is True


def test_mock_provider_does_not_retry_automatically(
    tts_request,
):

    provider = MockTTSProvider(
        error=VoiceTimeoutError(),
    )

    with pytest.raises(VoiceTimeoutError):

        provider.synthesize(tts_request)

    assert len(provider.requests) == 1


# --------------------------------------------------
# REQUEST INTEGRITY TESTS
# --------------------------------------------------


def test_mock_provider_receives_original_request(
    provider,
    tts_request,
):

    provider.synthesize(tts_request)

    assert len(provider.requests) == 1

    assert provider.requests[0] is tts_request


def test_request_remains_unchanged(
    provider,
    tts_request,
):

    original = tts_request.model_dump()

    provider.synthesize(tts_request)

    assert tts_request.model_dump() == original


def test_request_remains_unchanged_after_failure():

    request = make_request(
        voice="unsupported",
    )

    original = request.model_dump()

    provider = MockTTSProvider()

    with pytest.raises(VoiceRequestError):

        provider.synthesize(request)

    assert request.model_dump() == original


# --------------------------------------------------
# PRIVACY AND SERIALIZATION TESTS
# --------------------------------------------------


def test_request_repr_excludes_input_text():

    request = make_request(
        text="Private customer information",
    )

    assert request.text not in repr(request)


def test_response_repr_excludes_audio(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    assert "audio_data=" not in repr(response)


def test_response_dictionary_excludes_audio(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    assert "audio_data" not in (
        response.model_dump()
    )


def test_response_json_excludes_audio(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    assert "audio_data" not in (
        response.model_dump_json()
    )


def test_explicit_include_does_not_expose_audio(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    assert response.model_dump(
        include={"audio_data"},
    ) == {}


def test_response_serialization_preserves_metadata(
    provider,
    tts_request,
):

    response = provider.synthesize(
        tts_request,
    )

    payload = response.model_dump()

    assert payload["audio_metadata"] == (
        response.audio_metadata.model_dump()
    )

    assert payload["language"] == response.language

    assert payload["voice"] == response.voice

    assert payload["provider"] == response.provider


def test_response_does_not_include_input_text(
    provider,
):

    request = make_request(
        text="Private customer information",
    )

    response = provider.synthesize(request)

    assert request.text not in (
        response.model_dump_json()
    )


@pytest.mark.parametrize(
    "error_class",
    [
        VoiceRequestError,
        VoiceResponseError,
        VoiceTimeoutError,
        VoiceProviderError,
    ],
)
def test_provider_errors_do_not_expose_input_text(
    error_class,
):

    request = make_request(
        text="Private customer information",
    )

    provider = MockTTSProvider(
        error=error_class(),
    )

    with pytest.raises(error_class) as exc_info:

        provider.synthesize(request)

    assert request.text not in str(
        exc_info.value,
    )

    assert str(exc_info.value) == (
        error_class.default_message
    )


# --------------------------------------------------
# PROVIDER REUSABILITY TESTS
# --------------------------------------------------


def test_repeated_synthesis_is_deterministic(
    provider,
    tts_request,
):

    first = provider.synthesize(
        tts_request,
    )

    second = provider.synthesize(
        tts_request,
    )

    assert first == second

    assert len(provider.requests) == 2


def test_separate_provider_instances_are_independent(
    tts_request,
):

    first_provider = MockTTSProvider()

    second_provider = MockTTSProvider()

    first_provider.synthesize(tts_request)

    assert len(first_provider.requests) == 1

    assert second_provider.requests == []


def test_multiple_language_requests(provider):

    responses = []

    for language in SUPPORTED_LANGUAGES:

        request = make_request(
            language=language,
            text=LANGUAGE_TEXTS[language],
        )

        responses.append(
            provider.synthesize(request)
        )

    assert [
        response.language
        for response in responses
    ] == list(SUPPORTED_LANGUAGES)

    assert len(provider.requests) == 3


def test_responses_are_independent(
    provider,
    tts_request,
):

    first = provider.synthesize(
        tts_request,
    )

    second = provider.synthesize(
        tts_request,
    )

    assert first is not second

    assert first.audio_metadata is not (
        second.audio_metadata
    )

    assert first.audio_data == second.audio_data


def test_provider_can_recover_after_invalid_voice(
    provider,
):

    with pytest.raises(VoiceRequestError):

        provider.synthesize(
            make_request(
                voice="unsupported",
            )
        )

    response = provider.synthesize(
        make_request(),
    )

    assert isinstance(
        response,
        TTSResponse,
    )

    assert len(provider.requests) == 2
