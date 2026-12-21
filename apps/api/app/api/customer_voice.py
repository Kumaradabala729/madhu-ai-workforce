"""Authenticated customer voice endpoint."""

from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from app.core.config import settings

from app.services.customer_voice_pre_auth import (
    customer_voice_pre_auth,
    PreAuthRateLimitError,
    PreAuthCapacityError,
)

from app.schemas.voice import STTRequest

from app.schemas.customer_voice_http import (
    CustomerVoiceHTTPGenerated,
    CustomerVoiceHTTPConfirmation,
    CustomerVoiceHTTPIncomplete,
)


from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)

from app.schemas.customer_language_confirmation import (
    CustomerConfirmationIssuedResponse,
)

from app.services.customer_voice_admission import (
    CustomerVoiceDisabledError,
    admit_authenticated_customer_voice,
)

from app.services.customer_voice_capacity import (
    customer_voice_capacity,
    customer_voice_admission_capacity,
)

from app.services.customer_voice_execution import (
    execute_customer_voice_work,
)

from app.services.customer_voice_http_request import (
    parse_customer_voice_metadata,
)

from app.services.customer_voice_http_errors import (
    customer_voice_http_error,
)

from app.services.customer_voice_upload import (
    validate_upload_headers,
    read_bounded_audio,
)

from app.services.customer_idempotent_voice import (
    IdempotentCustomerVoiceOutcome,
)

from app.services.customer_idempotent_voice import (
    create_idempotent_customer_voice_service,
)


router = APIRouter(
    prefix=(
        "/api/organizations/{organization_id}"
        "/ai-employees/{employee_id}"
        "/conversations/{conversation_id}"
    ),
    tags=["Customer Voice"],
)


def _require_enabled():

    if (
        settings.customer_voice_api_enabled is not True
        or settings.voice_enabled is not True
        or settings.voice_stt_enabled is not True
        or settings.voice_stt_provider != "multilingual"
    ):

        raise CustomerVoiceDisabledError()


def _execute(
    *,
    scope,
    metadata,
    audio_request,
):

    _require_enabled()

    service = create_idempotent_customer_voice_service()

    return service.process(
        **scope,
        token=metadata.token,
        idempotency_key=metadata.idempotency_key,
        request=audio_request,
    )


def _response(outcome, *, conversation_id):

    if (
        type(outcome) is not IdempotentCustomerVoiceOutcome
        or type(outcome.operation_id) is not UUID
        or type(outcome.replayed) is not bool
        or type(outcome.status) is not str
        or type(conversation_id) is not UUID
    ):

        raise RuntimeError("Invalid voice outcome")

    headers = {
        "Cache-Control": "no-store",
        "Pragma": "no-cache",
    }

    if outcome.status == "completed":

        payload = outcome.payload

        if type(payload) is CustomerVoiceGeneratedResponse:

            payload = (
                CustomerVoiceGeneratedResponse
                .model_validate(payload)
            )

            if payload.conversation_id != conversation_id:

                raise RuntimeError("Invalid response scope")

            envelope = CustomerVoiceHTTPGenerated(
                operation_id=outcome.operation_id,
                replayed=outcome.replayed,
                result=payload,
            )

        elif type(payload) is CustomerConfirmationIssuedResponse:

            payload = (
                CustomerConfirmationIssuedResponse
                .model_validate(payload)
            )

            envelope = CustomerVoiceHTTPConfirmation(
                operation_id=outcome.operation_id,
                replayed=outcome.replayed,
                result=payload,
            )

        else:

            raise RuntimeError("Invalid response payload")

        return JSONResponse(
            content=envelope.model_dump(mode="json"),
            status_code=200,
            headers=headers,
        )

    if outcome.payload is not None or outcome.replayed:

        raise RuntimeError("Invalid operation state")

    envelope = CustomerVoiceHTTPIncomplete(
        operation_id=outcome.operation_id,
        status=outcome.status,
    )

    if outcome.status == "processing":

        headers["Retry-After"] = "5"

        status_code = 202

    else:

        status_code = 409

    return JSONResponse(
        content=envelope.model_dump(mode="json"),
        status_code=status_code,
        headers=headers,
    )


@router.post("/customer-voice")
async def customer_voice(
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    request: Request,
):

    scope = {
        "organization_id": organization_id,
        "employee_id": employee_id,
        "conversation_id": conversation_id,
    }

    try:

        _require_enabled()

        client_host = (
            request.client.host
            if request.client is not None
            else None
        )

        customer_voice_pre_auth.admit(client_host)

        metadata = parse_customer_voice_metadata(request)

        validate_upload_headers(
            request,
            max_bytes=settings.voice_max_audio_bytes,
        )

        with customer_voice_admission_capacity.acquire():

            await execute_customer_voice_work(
                admit_authenticated_customer_voice,
                **scope,
                token=metadata.token,
            )

        with customer_voice_capacity.acquire():

            audio = await read_bounded_audio(
                request,
                max_bytes=settings.voice_max_audio_bytes,
                timeout_seconds=(
                    settings.customer_voice_upload_timeout_seconds
                ),
            )

            audio_request = STTRequest(
                audio_data=audio,
                audio_format="wav",
                language=metadata.language,
                include_timestamps=False,
            )

            outcome = await execute_customer_voice_work(
                _execute,
                scope=scope,
                metadata=metadata,
                audio_request=audio_request,
            )

            return _response(
                outcome,
                conversation_id=conversation_id,
            )

    except PreAuthRateLimitError as error:

        raise HTTPException(
            status_code=429,
            detail="Too many requests.",
            headers={
                "Cache-Control": "no-store",
                "Pragma": "no-cache",
                "Retry-After": str(error.retry_after),
            },
        ) from None

    except PreAuthCapacityError:

        raise HTTPException(
            status_code=503,
            detail="Request admission unavailable.",
            headers={
                "Cache-Control": "no-store",
                "Pragma": "no-cache",
                "Retry-After": "5",
            },
        ) from None

    except Exception as error:

        raise customer_voice_http_error(error) from None
