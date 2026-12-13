
import pytest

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


# --------------------------------------------------
# EXCEPTION GROUPS
# --------------------------------------------------


NON_RETRYABLE_ERRORS = [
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
    VoiceResponseError,
]


RETRYABLE_ERRORS = [
    VoiceTimeoutError,
    VoiceConnectionError,
    VoiceRateLimitError,
    VoiceProviderError,
    VoiceResourceBusyError,
]


ALL_VOICE_ERRORS = (
    NON_RETRYABLE_ERRORS
    + RETRYABLE_ERRORS
)


# --------------------------------------------------
# EXCEPTION INHERITANCE TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_class",
    ALL_VOICE_ERRORS,
)
def test_voice_error_inheritance(error_class):
    error = error_class()

    assert isinstance(error, VoiceError)
    assert isinstance(error, Exception)


@pytest.mark.parametrize(
    "error_class",
    [
        VoiceAudioValidationError,
        VoiceUnsupportedFormatError,
        VoiceAudioTooLargeError,
        VoiceAudioDurationError,
    ],
)
def test_audio_error_inheritance(error_class):
    error = error_class()

    assert isinstance(
        error,
        VoiceAudioValidationError,
    )

    assert isinstance(
        error,
        VoiceRequestError,
    )


# --------------------------------------------------
# RETRY CLASSIFICATION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_class",
    NON_RETRYABLE_ERRORS,
)
def test_non_retryable_voice_errors(error_class):
    error = error_class()

    assert error.retryable is False


@pytest.mark.parametrize(
    "error_class",
    RETRYABLE_ERRORS,
)
def test_retryable_voice_errors(error_class):
    error = error_class()

    assert error.retryable is True


# --------------------------------------------------
# ERROR CODE TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_class",
    ALL_VOICE_ERRORS,
)
def test_voice_error_code_format(error_class):
    error = error_class()

    assert isinstance(error.error_code, str)

    assert error.error_code.startswith("voice_")

    assert error.error_code == (
        error.error_code.lower()
    )

    assert " " not in error.error_code

    assert error.error_code.replace(
        "_",
        "",
    ).isalnum()


def test_voice_error_codes_are_unique():
    codes = [
        error_class.error_code
        for error_class in ALL_VOICE_ERRORS
    ]

    assert len(codes) == len(set(codes))


# --------------------------------------------------
# SAFE MESSAGE TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_class",
    ALL_VOICE_ERRORS,
)
def test_voice_error_default_message(error_class):
    error = error_class()

    assert isinstance(
        error.default_message,
        str,
    )

    assert error.default_message.strip()

    assert str(error) == error.default_message

    assert error.args == (
        error.default_message,
    )


@pytest.mark.parametrize(
    "error_class",
    ALL_VOICE_ERRORS,
)
def test_voice_errors_reject_custom_messages(
    error_class,
):
    sensitive_message = (
        "secret-api-key customer-transcript "
        "authorization-header internal-file-path"
    )

    with pytest.raises(TypeError):
        error_class(sensitive_message)


@pytest.mark.parametrize(
    "error_class",
    ALL_VOICE_ERRORS,
)
def test_voice_errors_reject_custom_keyword_messages(
    error_class,
):
    with pytest.raises(TypeError):
        error_class(
            message="sensitive provider response",
        )


# --------------------------------------------------
# EXCEPTION HANDLING TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_class",
    ALL_VOICE_ERRORS,
)
def test_voice_errors_can_be_caught_by_base_class(
    error_class,
):
    with pytest.raises(VoiceError) as exc_info:
        raise error_class()

    assert type(exc_info.value) is error_class


def test_audio_errors_can_be_caught_as_request_errors():
    with pytest.raises(VoiceRequestError):
        raise VoiceAudioTooLargeError()


def test_audio_errors_can_be_caught_as_validation_errors():
    with pytest.raises(VoiceAudioValidationError):
        raise VoiceUnsupportedFormatError()


def test_provider_error_has_safe_public_message():
    try:
        try:
            raise RuntimeError(
                "private provider credential"
            )

        except RuntimeError:
            raise VoiceProviderError() from None

    except VoiceProviderError as error:

        assert str(error) == (
            "The voice provider is temporarily unavailable."
        )

        assert (
            "private provider credential"
            not in str(error)
        )

        assert error.__suppress_context__ is True

    else:
        pytest.fail(
            "Expected VoiceProviderError"
        )


def test_voice_timeout_is_not_a_validation_error():
    error = VoiceTimeoutError()

    assert not isinstance(
        error,
        VoiceAudioValidationError,
    )

    assert error.retryable is True
