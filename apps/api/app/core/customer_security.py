from datetime import datetime, timezone
from typing import Optional
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.db.session import SessionLocal
from app.services.customer_credentials import (
    CustomerAuthenticationError,
    hash_customer_token,
)
from app.services.customer_session_service import (
    CustomerSessionIdentity,
    authenticate_customer_session,
)

customer_bearer = HTTPBearer(
    auto_error=False,
    scheme_name="CustomerBearer",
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


MAX_LIFECYCLE_VERSION = 9223372036854775807


def _validate_authenticated_identity(
    identity,
    *,
    organization_id,
    employee_id,
    conversation_id,
):

    if type(identity) is not CustomerSessionIdentity:
        raise ValueError("Invalid authenticated identity")

    for value in (
        identity.session_id,
        identity.organization_id,
        identity.employee_id,
        identity.conversation_id,
    ):
        if type(value) is not UUID:
            raise ValueError("Invalid session identity")

    if (
        identity.organization_id != organization_id
        or identity.employee_id != employee_id
        or identity.conversation_id != conversation_id
    ):
        raise CustomerAuthenticationError()

    for revision in (
        identity.employee_lifecycle_version,
        identity.conversation_lifecycle_version,
    ):
        if (
            type(revision) is not int
            or revision < 0
            or revision > MAX_LIFECYCLE_VERSION
        ):
            raise ValueError("Invalid lifecycle revision")

    expiry = identity.expires_at

    if (
        type(expiry) is not datetime
        or expiry.tzinfo is None
        or expiry.utcoffset() is None
    ):
        raise ValueError("Invalid session expiry")

    if datetime.now(timezone.utc) >= expiry:
        raise CustomerAuthenticationError()

    return identity


def require_customer_session(
    request: Request,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(
        customer_bearer
    ),
) -> CustomerSessionIdentity:

    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or len(request.headers.getlist("authorization")) != 1
    ):
        raise _unauthorized()

    try:
        token = credentials.credentials
        hash_customer_token(token)

        with SessionLocal() as db:
            with db.begin():
                identity = authenticate_customer_session(
                    db,
                    organization_id=organization_id,
                    employee_id=employee_id,
                    conversation_id=conversation_id,
                    token=token,
                )

        return _validate_authenticated_identity(
            identity,
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
        )

    except CustomerAuthenticationError:
        raise _unauthorized() from None

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Customer authentication unavailable.",
            headers={
                "Cache-Control": "no-store",
                "Pragma": "no-cache",
            },
        ) from None
