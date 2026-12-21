"""Authenticated customer language confirmation endpoint."""

import asyncio

from starlette.requests import ClientDisconnect

from app.services.customer_voice_pre_auth import (
    CustomerVoicePreAuthLimiter,
    PreAuthRateLimitError,
    PreAuthCapacityError,
)

from app.services.customer_voice_capacity import (
    CustomerVoiceCapacity,
    CustomerVoiceCapacityError,
)

from typing import Optional
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
)

from fastapi.security import HTTPAuthorizationCredentials

from sqlalchemy.orm import Session

from app.core.customer_security import customer_bearer

from app.db.session import get_db

from app.services.customer_confirmation_admission import (
    admit_authenticated_customer_confirmation,
    configure_confirmation_transaction,
)

from app.services.customer_voice_rate_limit import (
    CustomerRateLimitError,
)



from app.schemas.customer_language_confirmation import (
    CustomerConfirmationConsumedResponse,
)

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    hash_customer_token,
)

from app.services.customer_language_confirmation import (
    CustomerConfirmationError,
    consume_language_confirmation,
)

from app.services.conversation_language_service import (
    ConversationLanguageConflictError,
    ConversationLanguageStateError,
    ConversationLanguageNotFoundError,
    ConversationLanguageState,
)


router = APIRouter(
    prefix=(
        "/api/organizations/{organization_id}"
        "/ai-employees/{employee_id}"
        "/conversations/{conversation_id}"
    ),
    tags=["Customer Language Confirmations"],
)


def _unauthorized():

    return HTTPException(
        status_code=401,
        detail="Invalid customer credentials.",
        headers={
            "WWW-Authenticate": "Bearer",
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
        },
    )


def _unavailable():

    return HTTPException(
        status_code=503,
        detail="Language confirmation unavailable.",
        headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
    )


def _rollback(db):

    try:
        db.rollback()
    except Exception:
        raise _unavailable() from None


def _extract_token(request, credentials):

    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or len(
            request.headers.getlist("authorization")
        ) != 1
    ):
        raise _unauthorized()

    token = credentials.credentials

    try:
        hash_customer_token(token)
    except CustomerAuthenticationError:
        raise _unauthorized() from None

    return token


def _admit_confirmation(
    *,
    organization_id,
    employee_id,
    conversation_id,
    token,
):

    try:

        admit_authenticated_customer_confirmation(
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
            token=token,
        )

    except CustomerAuthenticationError:

        raise _unauthorized() from None

    except CustomerRateLimitError as error:

        retry = error.retry_after

        if type(retry) is not int or not 1 <= retry <= 60:

            raise _unavailable() from None

        raise _request_error(
            429,
            "Confirmation request limit exceeded.",
            **{"Retry-After": str(retry)},
        ) from None

    except Exception:

        raise _unavailable() from None


CONFIRMATION_BODY_TIMEOUT_SECONDS = 5

confirmation_pre_auth = CustomerVoicePreAuthLimiter(
    client_limit=30,
    global_limit=180,
)

confirmation_capacity = CustomerVoiceCapacity(
    limit=4,
)


def _request_error(status_code, detail, **headers):

    return HTTPException(
        status_code=status_code,
        detail=detail,
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
            **headers,
        },
    )


async def _require_empty_body(request: Request):

    lengths = request.headers.getlist("content-length")

    if (
        len(lengths) > 1
        or any(value != "0" for value in lengths)
        or request.headers.getlist("transfer-encoding")
        or request.headers.getlist("content-encoding")
    ):

        raise _request_error(
            400,
            "Confirmation request body is not supported.",
        )

    async def verify():

        async for chunk in request.stream():

            if type(chunk) is not bytes or chunk:

                raise _request_error(
                    400,
                    "Confirmation request body is not supported.",
                )

    try:

        await asyncio.wait_for(
            verify(),
            timeout=CONFIRMATION_BODY_TIMEOUT_SECONDS,
        )

    except asyncio.TimeoutError:

        raise _request_error(
            408,
            "Confirmation request timed out.",
        ) from None

    except ClientDisconnect:

        raise _request_error(
            400,
            "Invalid confirmation request.",
        ) from None

    except HTTPException:

        raise

    except Exception:

        raise _unavailable() from None


async def _protect_confirmation_request(
    request: Request,
    credentials: Optional[
        HTTPAuthorizationCredentials
    ] = Depends(customer_bearer),
):

    try:

        confirmation_pre_auth.admit(
            request.client.host
            if request.client is not None
            else None
        )

    except PreAuthRateLimitError as error:

        retry = error.retry_after

        if type(retry) is not int or not 1 <= retry <= 60:

            raise _unavailable() from None

        raise _request_error(
            429,
            "Confirmation request limit exceeded.",
            **{"Retry-After": str(retry)},
        ) from None

    except PreAuthCapacityError:

        raise _request_error(
            503,
            "Confirmation admission unavailable.",
            **{"Retry-After": "5"},
        ) from None

    except Exception:

        raise _unavailable() from None

    lengths = request.headers.getlist("content-length")

    if (
        len(lengths) > 1
        or any(value != "0" for value in lengths)
        or request.headers.getlist("transfer-encoding")
        or request.headers.getlist("content-encoding")
    ):

        raise _request_error(
            400,
            "Confirmation request body is not supported.",
        )

    _extract_token(request, credentials)

    try:

        with confirmation_capacity.acquire():

            await _require_empty_body(request)

            yield

    except CustomerVoiceCapacityError:

        raise _request_error(
            503,
            "Confirmation service is busy.",
            **{"Retry-After": "5"},
        ) from None



@router.post(
    "/customer-language-confirmations/{confirmation_id}/confirm",
    response_model=CustomerConfirmationConsumedResponse,
    status_code=200,
    dependencies=[Depends(_protect_confirmation_request)],
)
def confirm_customer_language(
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    confirmation_id: UUID,
    request: Request,
    response: Response,
    credentials: Optional[
        HTTPAuthorizationCredentials
    ] = Depends(customer_bearer),
    db: Session = Depends(get_db),
):

    token = _extract_token(request, credentials)

    _admit_confirmation(
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        token=token,
    )



    try:

        configure_confirmation_transaction(db)

        state = consume_language_confirmation(
            db,
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
            token=token,
            confirmation_id=confirmation_id,
        )

        if (
            type(state) is not ConversationLanguageState
            or state.conversation_id != conversation_id
        ):
            raise ValueError(
                "Invalid confirmation result"
            )

        payload = CustomerConfirmationConsumedResponse(
            confirmation_id=confirmation_id,
            conversation_id=state.conversation_id,
            preferred_language=state.preferred_language,
            language_source=state.language_source,
            language_version=state.language_version,
            language_updated_at=state.language_updated_at,
        )

        payload.model_dump(mode="json")

        db.commit()

    except CustomerAuthenticationError:

        _rollback(db)

        raise _unauthorized() from None

    except (
        CustomerConfirmationError,
        ConversationLanguageConflictError,
        ConversationLanguageStateError,
        ConversationLanguageNotFoundError,
    ):

        _rollback(db)

        raise HTTPException(
            status_code=409,
            detail="Language confirmation unavailable.",
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        ) from None

    except Exception:

        _rollback(db)

        raise _unavailable() from None

    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"

    return payload



from app.schemas.customer_language_confirmation import (
    CustomerConfirmationDeclinedResponse,
)

from app.services.customer_language_confirmation import (
    DeclinedLanguageConfirmation,
    decline_language_confirmation,
)


@router.post(
    "/customer-language-confirmations/{confirmation_id}/decline",
    response_model=CustomerConfirmationDeclinedResponse,
    status_code=200,
    dependencies=[Depends(_protect_confirmation_request)],
)
def decline_customer_language(
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    confirmation_id: UUID,
    request: Request,
    response: Response,
    credentials: Optional[
        HTTPAuthorizationCredentials
    ] = Depends(customer_bearer),
    db: Session = Depends(get_db),
):

    token = _extract_token(request, credentials)

    _admit_confirmation(
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        token=token,
    )


    try:

        configure_confirmation_transaction(db)

        result = decline_language_confirmation(
            db,
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
            token=token,
            confirmation_id=confirmation_id,
        )

        if (
            type(result) is not DeclinedLanguageConfirmation
            or result.confirmation_id != confirmation_id
            or result.conversation_id != conversation_id
        ):
            raise ValueError("Invalid decline result")

        payload = CustomerConfirmationDeclinedResponse(
            confirmation_id=result.confirmation_id,
            conversation_id=result.conversation_id,
            declined_at=result.declined_at,
        )

        payload.model_dump(mode="json")

        db.commit()

    except CustomerAuthenticationError:

        _rollback(db)

        raise _unauthorized() from None

    except (
        CustomerConfirmationError,
        ConversationLanguageConflictError,
        ConversationLanguageStateError,
        ConversationLanguageNotFoundError,
    ):

        _rollback(db)

        raise HTTPException(
            status_code=409,
            detail="Language confirmation unavailable.",
            headers={"Cache-Control": "no-store", "Pragma": "no-cache"},
        ) from None

    except Exception:

        _rollback(db)

        raise _unavailable() from None

    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"

    return payload
