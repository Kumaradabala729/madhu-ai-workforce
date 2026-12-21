"""Privacy-safe customer voice HTTP errors."""

from fastapi import HTTPException

from app.core import voice_exceptions as voice

from app.services.customer_credentials import (
    CustomerAuthenticationError,
)

from app.services.customer_voice_rate_limit import (
    CustomerRateLimitError,
)

from app.services.customer_voice_capacity import (
    CustomerVoiceCapacityError,
)

from app.services.customer_operation_fingerprint import (
    CustomerOperationRequestError,
)

from app.services.customer_operation_service import (
    CustomerOperationConflictError,
    CustomerOperationOwnershipError,
    CustomerOperationReplayError,
)

from app.services.customer_voice_upload import (
    CustomerUploadError,
    CustomerUploadTooLargeError,
    CustomerUploadFormatError,
    CustomerUploadTimeoutError,
)


def customer_voice_http_error(error):

    headers = {
        "Cache-Control": "no-store",
        "Pragma": "no-cache",
    }

    kind = type(error)

    status = 503
    detail = "Customer voice service unavailable."

    if kind is CustomerAuthenticationError:

        status = 401
        detail = "Invalid customer credentials."
        headers["WWW-Authenticate"] = "Bearer"

    elif kind is CustomerRateLimitError:

        retry = error.retry_after

        if type(retry) is int and 1 <= retry <= 60:

            status = 429
            detail = "Customer voice request limit exceeded."
            headers["Retry-After"] = str(retry)

    elif kind in (
        CustomerVoiceCapacityError,
        voice.VoiceResourceBusyError,
    ):

        status = 503
        detail = "Customer voice service is busy."
        headers["Retry-After"] = "5"

    elif kind in (
        CustomerOperationRequestError,
        CustomerUploadError,
        voice.VoiceRequestError,
        voice.VoiceAudioValidationError,
        voice.VoiceAudioDurationError,
    ):

        status = 400
        detail = "Invalid customer voice request."

    elif kind in (
        CustomerUploadTooLargeError,
        voice.VoiceAudioTooLargeError,
    ):

        status = 413
        detail = "Audio exceeds the permitted size."

    elif kind in (
        CustomerUploadFormatError,
        voice.VoiceUnsupportedFormatError,
    ):

        status = 415
        detail = "Unsupported audio format."

    elif kind is CustomerUploadTimeoutError:

        status = 408
        detail = "Audio upload timed out."

    elif kind is voice.VoiceTimeoutError:

        status = 504
        detail = "Voice processing timed out."

    elif kind in (
        CustomerOperationConflictError,
        CustomerOperationOwnershipError,
        CustomerOperationReplayError,
    ):

        status = 409
        detail = "Customer voice operation unavailable."

    elif kind is voice.VoiceNoSpeechError:

        status = 422
        detail = "No speech detected. Please record again."

    elif kind in (
        voice.VoiceQualityReviewRequiredError,
        voice.VoiceQualityRejectedError,
    ):

        status = 422
        detail = (
            "Speech could not be reliably understood. "
            "Please record again or select a language."
        )

    return HTTPException(
        status_code=status,
        detail=detail,
        headers=headers,
    )
