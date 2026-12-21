
# --------------------------------------------------
# BASE VOICE EXCEPTION
# --------------------------------------------------


class VoiceError(Exception):
    """
    Base exception for MADHU voice operations.

    Exception messages are safe, predefined messages.

    Provider implementations must not expose raw audio,
    transcripts, credentials, authorization headers,
    internal paths or sensitive provider responses.
    """

    retryable = False

    error_code = "voice_error"

    default_message = (
        "Voice processing could not be completed."
    )

    def __init__(self) -> None:
        super().__init__(self.default_message)


# --------------------------------------------------
# FEATURE AND CONFIGURATION ERRORS
# --------------------------------------------------


class VoiceDisabledError(VoiceError):
    """Raised when voice functionality is disabled."""

    error_code = "voice_disabled"

    default_message = (
        "Voice functionality is disabled."
    )


class VoiceConfigurationError(VoiceError):
    """Raised when voice configuration is invalid."""

    error_code = "voice_configuration_error"

    default_message = (
        "Voice configuration is invalid."
    )


class VoiceAuthenticationError(VoiceError):
    """Raised when provider authentication fails."""

    error_code = "voice_authentication_error"

    default_message = (
        "Voice provider authentication failed."
    )


class VoiceRequestError(VoiceError):
    """Raised when a voice request is invalid."""

    error_code = "voice_request_error"

    default_message = (
        "The voice request is invalid."
    )


# --------------------------------------------------
# AUDIO VALIDATION ERRORS
# --------------------------------------------------


class VoiceAudioValidationError(VoiceRequestError):
    """Raised when audio content fails validation."""

    error_code = "voice_audio_validation_error"

    default_message = (
        "The audio content is invalid."
    )


class VoiceUnsupportedFormatError(
    VoiceAudioValidationError
):
    """Raised when an audio format is unsupported."""

    error_code = "voice_unsupported_format"

    default_message = (
        "The audio format is not supported."
    )


class VoiceAudioTooLargeError(
    VoiceAudioValidationError
):
    """Raised when audio exceeds the allowed size."""

    error_code = "voice_audio_too_large"

    default_message = (
        "The audio exceeds the allowed size."
    )


class VoiceAudioDurationError(
    VoiceAudioValidationError
):
    """Raised when audio duration is invalid."""

    error_code = "voice_audio_duration_error"

    default_message = (
        "The audio duration is outside the allowed limits."
    )


class VoiceNoSpeechError(VoiceError):
    """Raised when no usable speech is detected."""

    error_code = "voice_no_speech"

    default_message = (
        "No usable speech was detected in the audio."
    )


# --------------------------------------------------
# TRANSIENT PROVIDER ERRORS
# --------------------------------------------------


class VoiceTimeoutError(VoiceError):
    """Raised when voice processing times out."""

    retryable = True

    error_code = "voice_timeout"

    default_message = (
        "Voice processing timed out."
    )


class VoiceConnectionError(VoiceError):
    """Raised when a voice provider is unreachable."""

    retryable = True

    error_code = "voice_connection_error"

    default_message = (
        "The voice provider could not be reached."
    )


class VoiceRateLimitError(VoiceError):
    """Raised when a provider rate limit is exceeded."""

    retryable = True

    error_code = "voice_rate_limit"

    default_message = (
        "The voice provider rate limit was exceeded."
    )


class VoiceProviderError(VoiceError):
    """Raised when a transient provider failure occurs."""

    retryable = True

    error_code = "voice_provider_error"

    default_message = (
        "The voice provider is temporarily unavailable."
    )


class VoiceResourceBusyError(VoiceError):
    """Raised when voice processing capacity is exhausted."""

    retryable = True

    error_code = "voice_resource_busy"

    default_message = (
        "Voice processing is currently busy."
    )


# --------------------------------------------------
# PROVIDER RESPONSE ERRORS
# --------------------------------------------------


class VoiceResponseError(VoiceError):
    """Raised when a provider returns an invalid response."""

    error_code = "voice_response_error"

    default_message = (
        "The voice provider returned an invalid response."
    )


# --------------------------------------------------
# TRANSCRIPTION QUALITY ERRORS
# --------------------------------------------------


class VoiceQualityReviewRequiredError(VoiceResponseError):
    """Raised when transcription quality requires review."""

    retryable = False

    error_code = "voice_quality_review_required"

    default_message = (
        "Speech recognition requires clarification."
    )


class VoiceQualityRejectedError(VoiceResponseError):
    """Raised when transcription fails quality checks."""

    retryable = False

    error_code = "voice_quality_rejected"

    default_message = (
        "Speech recognition did not meet quality requirements."
    )


# Exact trusted exception identities.
_SAFE_VOICE_ERROR_TYPES = (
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
    VoiceQualityReviewRequiredError,
    VoiceQualityRejectedError,
)


def sanitize_voice_error(error: Exception) -> VoiceError:
    """Reconstruct a trusted error without private arguments."""

    error_type = type(error)

    if not any(
        error_type is trusted_type
        for trusted_type in _SAFE_VOICE_ERROR_TYPES
    ):
        return VoiceProviderError()

    return error_type()
