"""Scoped customer session management endpoints."""

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.orm import Session

from app.core.security import require_admin
from app.core.customer_security import require_customer_session
from app.db.session import get_db

from app.schemas.customer_session import (
    CustomerSessionResponse,
    CustomerSessionIssuedResponse,
)

from app.services.customer_credentials import (
    CustomerAuthenticationError,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
    issue_customer_session,
    revoke_customer_session,
)


router = APIRouter(
    prefix=(
        "/api/organizations/{organization_id}"
        "/ai-employees/{employee_id}"
        "/conversations/{conversation_id}"
    ),
    tags=["Customer Sessions"],
)


def _authorize_organization(organization_id, current_user):

    if current_user.organization_id != organization_id:

        raise HTTPException(
            status_code=403,
            detail="Access denied to this organization.",
        )


def _session_payload(identity):

    if type(identity) is not CustomerSessionIdentity:
        raise ValueError("Invalid session identity")

    return CustomerSessionResponse(
        session_id=identity.session_id,
        organization_id=identity.organization_id,
        employee_id=identity.employee_id,
        conversation_id=identity.conversation_id,
        expires_at=identity.expires_at,
    )


def _rollback(db):

    try:
        db.rollback()
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Customer session operation unavailable.",
        ) from None


@router.post(
    "/customer-sessions",
    status_code=201,
    response_model=CustomerSessionIssuedResponse,
)
def create_customer_session(
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    response: Response,
    db: Session = Depends(get_db),
    current_user=Depends(require_admin),
):

    _authorize_organization(
        organization_id,
        current_user,
    )

    try:

        issued = issue_customer_session(
            db,
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
        )

        identity = _session_payload(issued.identity)

        if (
            identity.organization_id != organization_id
            or identity.employee_id != employee_id
            or identity.conversation_id != conversation_id
        ):
            raise ValueError("Invalid issued session scope")

        payload = CustomerSessionIssuedResponse(
            **identity.model_dump(),
            access_token=issued.raw_token,
        )

        db.commit()

    except CustomerAuthenticationError:

        _rollback(db)

        raise HTTPException(
            status_code=404,
            detail="Customer session scope unavailable.",
        ) from None

    except Exception:

        _rollback(db)

        raise HTTPException(
            status_code=503,
            detail="Customer session operation unavailable.",
        ) from None

    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"

    return payload


@router.delete(
    "/customer-sessions/{session_id}",
    status_code=204,
    response_class=Response,
)
def delete_customer_session(
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    session_id: UUID,
    db: Session = Depends(get_db),
    current_user=Depends(require_admin),
):

    _authorize_organization(
        organization_id,
        current_user,
    )

    try:

        revoke_customer_session(
            db,
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
            session_id=session_id,
        )

        db.commit()

    except CustomerAuthenticationError:

        _rollback(db)

        raise HTTPException(
            status_code=404,
            detail="Customer session unavailable.",
        ) from None

    except Exception:

        _rollback(db)

        raise HTTPException(
            status_code=503,
            detail="Customer session operation unavailable.",
        ) from None

    return Response(
        status_code=204,
        headers={"Cache-Control": "no-store"},
    )


@router.get(
    "/customer-session",
    response_model=CustomerSessionResponse,
)
def get_customer_session(
    response: Response,
    identity: CustomerSessionIdentity = Depends(
        require_customer_session
    ),
):

    response.headers["Cache-Control"] = "no-store"

    return _session_payload(identity)
