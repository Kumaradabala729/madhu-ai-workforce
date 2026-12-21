"""Persistent customer voice operation reservation.

Callers own transaction commit and rollback.
Reservation must commit before starting AI inference.
"""

import re
import secrets

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models.customer_voice_operation import (
    CustomerVoiceOperation,
)

from app.schemas.voice import STTRequest

from app.services.customer_credentials import (
    CustomerAuthenticationError,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
    CustomerSessionPersistenceError,
    authenticate_customer_session,
)

from app.services.customer_operation_fingerprint import (
    CustomerOperationFingerprint,
    CustomerOperationRequestError,
    build_operation_fingerprint,
)


OPERATION_LEASE = timedelta(minutes=5)

HASH_PATTERN = re.compile(
    r"[0-9a-f]{64}",
    flags=re.ASCII,
)


class CustomerOperationError(Exception):

    def __init__(self):
        super().__init__("Customer operation unavailable.")


class CustomerOperationConflictError(CustomerOperationError):
    pass


class CustomerOperationOwnershipError(CustomerOperationError):
    pass


class CustomerOperationPersistenceError(CustomerOperationError):
    pass


@dataclass(frozen=True)
class CustomerOperationOwnership:

    operation_id: UUID

    execution_id: UUID

    identity: CustomerSessionIdentity = field(repr=False)

    fingerprint: CustomerOperationFingerprint = field(
        repr=False
    )


@dataclass(frozen=True)
class CustomerOperationReservation:

    status: Literal[
        "reserved",
        "processing",
        "completed",
        "failed",
        "recovery_required",
    ]

    operation_id: UUID

    ownership: Optional[
        CustomerOperationOwnership
    ] = field(default=None, repr=False)


def _utc_now():

    return datetime.now(timezone.utc)


def _validate_hash(value):

    if (
        type(value) is not str
        or HASH_PATTERN.fullmatch(value) is None
    ):
        raise CustomerOperationPersistenceError()


def _validate_timestamp(value):

    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise CustomerOperationPersistenceError()


def _validate_fingerprint(fingerprint):

    if type(fingerprint) is not CustomerOperationFingerprint:
        raise CustomerOperationPersistenceError()

    _validate_hash(fingerprint.idempotency_key_hash)

    _validate_hash(fingerprint.request_fingerprint)


def _validate_identity(identity, scope):

    if type(identity) is not CustomerSessionIdentity:
        raise CustomerAuthenticationError()

    if (
        type(identity.session_id) is not UUID
        or identity.organization_id != scope["organization_id"]
        or identity.employee_id != scope["employee_id"]
        or identity.conversation_id != scope["conversation_id"]
    ):
        raise CustomerAuthenticationError()

    _validate_timestamp(identity.expires_at)

    if identity.expires_at <= _utc_now():
        raise CustomerAuthenticationError()


def _validate_operation(
    row,
    *,
    identity,
    fingerprint,
    now,
):

    if (
        row is None
        or type(row.id) is not UUID
        or type(row.execution_id) is not UUID
        or row.customer_session_id != identity.session_id
    ):
        raise CustomerOperationPersistenceError()

    _validate_fingerprint(fingerprint)

    _validate_hash(row.idempotency_key_hash)
    _validate_hash(row.request_fingerprint)

    if not secrets.compare_digest(
        row.idempotency_key_hash,
        fingerprint.idempotency_key_hash,
    ):
        raise CustomerOperationPersistenceError()

    if not secrets.compare_digest(
        row.request_fingerprint,
        fingerprint.request_fingerprint,
    ):
        raise CustomerOperationConflictError()

    for value in (
        row.created_at,
        row.updated_at,
        row.lease_expires_at,
        row.expires_at,
    ):
        _validate_timestamp(value)

    if not (
        row.created_at <= row.updated_at <= now
        and row.created_at < row.lease_expires_at
        <= row.expires_at <= identity.expires_at
    ):
        raise CustomerOperationPersistenceError()

    if now >= row.expires_at:
        raise CustomerOperationOwnershipError()

    if row.status == "processing":

        if (
            row.response is not None
            or row.completed_at is not None
        ):
            raise CustomerOperationPersistenceError()

    elif row.status in ("completed", "failed"):

        _validate_timestamp(row.completed_at)

        if not (
            row.created_at <= row.completed_at
            <= row.updated_at
            and row.completed_at < row.expires_at
        ):
            raise CustomerOperationPersistenceError()

        if row.status == "completed":

            if type(row.response) is not dict:
                raise CustomerOperationPersistenceError()

        elif row.response is not None:

            raise CustomerOperationPersistenceError()

    else:

        raise CustomerOperationPersistenceError()


def _locked_operation(db, *, identity, fingerprint):

    statement = (
        select(CustomerVoiceOperation)
        .where(
            CustomerVoiceOperation.customer_session_id
            == identity.session_id,
            CustomerVoiceOperation.idempotency_key_hash
            == fingerprint.idempotency_key_hash,
        )
        .execution_options(populate_existing=True)
        .with_for_update()
    )

    return db.execute(
        statement
    ).scalar_one_or_none()


def reserve_customer_operation(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    token: str,
    idempotency_key: str,
    request: STTRequest,
) -> CustomerOperationReservation:

    scope = {
        "organization_id": organization_id,
        "employee_id": employee_id,
        "conversation_id": conversation_id,
    }

    fingerprint = build_operation_fingerprint(
        idempotency_key=idempotency_key,
        request=request,
    )

    try:

        # Parent locks are acquired before operation locks.
        identity = authenticate_customer_session(
            db,
            **scope,
            token=token,
        )

        _validate_identity(identity, scope)

        now = _utc_now()

        if now >= identity.expires_at:
            raise CustomerAuthenticationError()

        operation_id = uuid4()
        execution_id = uuid4()

        statement = (
            insert(CustomerVoiceOperation)
            .values(
                id=operation_id,
                customer_session_id=identity.session_id,
                idempotency_key_hash=(
                    fingerprint.idempotency_key_hash
                ),
                request_fingerprint=(
                    fingerprint.request_fingerprint
                ),
                execution_id=execution_id,
                status="processing",
                response=None,
                created_at=now,
                updated_at=now,
                lease_expires_at=min(
                    now + OPERATION_LEASE,
                    identity.expires_at,
                ),
                expires_at=identity.expires_at,
                completed_at=None,
            )
            .on_conflict_do_nothing(
                constraint="uq_customer_voice_operation_key"
            )
            .returning(CustomerVoiceOperation.id)
        )

        inserted_id = db.execute(
            statement
        ).scalar_one_or_none()

        row = _locked_operation(
            db,
            identity=identity,
            fingerprint=fingerprint,
        )

        now = _utc_now()

        _validate_operation(
            row,
            identity=identity,
            fingerprint=fingerprint,
            now=now,
        )

        if inserted_id is not None:

            if (
                inserted_id != operation_id
                or row.id != operation_id
                or row.execution_id != execution_id
                or row.status != "processing"
                or now >= row.lease_expires_at
            ):
                raise CustomerOperationPersistenceError()

            return CustomerOperationReservation(
                status="reserved",
                operation_id=row.id,
                ownership=CustomerOperationOwnership(
                    operation_id=row.id,
                    execution_id=row.execution_id,
                    identity=identity,
                    fingerprint=fingerprint,
                ),
            )

        status = row.status

        if (
            status == "processing"
            and now >= row.lease_expires_at
        ):
            status = "recovery_required"

        return CustomerOperationReservation(
            status=status,
            operation_id=row.id,
        )

    except (
        CustomerAuthenticationError,
        CustomerSessionPersistenceError,
        CustomerOperationError,
        CustomerOperationRequestError,
    ):
        raise

    except Exception:
        raise CustomerOperationPersistenceError() from None


def require_operation_ownership(
    db: Session,
    *,
    ownership: CustomerOperationOwnership,
    token: str,
) -> CustomerVoiceOperation:
    """Reauthorize and lock an existing processing operation."""

    if (
        type(ownership) is not CustomerOperationOwnership
        or type(ownership.operation_id) is not UUID
        or type(ownership.execution_id) is not UUID
        or type(ownership.identity) is not CustomerSessionIdentity
    ):
        raise CustomerOperationOwnershipError()

    _validate_fingerprint(ownership.fingerprint)

    expected = ownership.identity

    scope = {
        "organization_id": expected.organization_id,
        "employee_id": expected.employee_id,
        "conversation_id": expected.conversation_id,
    }

    try:

        identity = authenticate_customer_session(
            db,
            **scope,
            token=token,
        )

        _validate_identity(identity, scope)

        if identity != expected:
            raise CustomerAuthenticationError()

        row = _locked_operation(
            db,
            identity=identity,
            fingerprint=ownership.fingerprint,
        )

        now = _utc_now()

        _validate_operation(
            row,
            identity=identity,
            fingerprint=ownership.fingerprint,
            now=now,
        )

        if (
            row.id != ownership.operation_id
            or row.execution_id != ownership.execution_id
            or row.status != "processing"
            or now >= row.lease_expires_at
        ):
            raise CustomerOperationOwnershipError()

        return row

    except (
        CustomerAuthenticationError,
        CustomerSessionPersistenceError,
        CustomerOperationError,
    ):
        raise

    except Exception:
        raise CustomerOperationPersistenceError() from None

def complete_customer_operation(
    db: Session,
    *,
    ownership: CustomerOperationOwnership,
    token: str,
    payload,
) -> None:
    """Complete within the caller's business write transaction."""

    from app.services.customer_operation_response import (
        serialize_operation_response,
        CustomerOperationResponseError,
    )

    try:

        row = require_operation_ownership(
            db,
            ownership=ownership,
            token=token,
        )

        response = serialize_operation_response(
            payload,
            identity=ownership.identity,
        )

        now = _utc_now()

        if (
            now < row.updated_at
            or now >= row.lease_expires_at
            or now >= row.expires_at
        ):
            raise CustomerOperationOwnershipError()

        row.status = "completed"
        row.response = response
        row.completed_at = now
        row.updated_at = now

        _validate_operation(
            row,
            identity=ownership.identity,
            fingerprint=ownership.fingerprint,
            now=now,
        )

        db.flush()

    except (
        CustomerAuthenticationError,
        CustomerSessionPersistenceError,
        CustomerOperationError,
        CustomerOperationResponseError,
    ):
        raise

    except Exception:
        raise CustomerOperationPersistenceError() from None

class CustomerOperationReplayError(CustomerOperationError):
    pass


def replay_customer_operation(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    operation_id: UUID,
    token: str,
    idempotency_key: str,
    request: STTRequest,
):
    """Read a completed operation without repeating execution."""

    from app.services.customer_operation_replay import (
        validate_replay_record,
        CustomerReplayValidationError,
    )

    from app.services.customer_operation_response import (
        deserialize_operation_response,
        CustomerOperationResponseError,
    )

    if type(operation_id) is not UUID:
        raise CustomerOperationReplayError()

    scope = {
        "organization_id": organization_id,
        "employee_id": employee_id,
        "conversation_id": conversation_id,
    }

    fingerprint = build_operation_fingerprint(
        idempotency_key=idempotency_key,
        request=request,
    )

    try:

        identity = authenticate_customer_session(
            db,
            **scope,
            token=token,
        )

        _validate_identity(identity, scope)

        row = _locked_operation(
            db,
            identity=identity,
            fingerprint=fingerprint,
        )

        now = _utc_now()

        _validate_operation(
            row,
            identity=identity,
            fingerprint=fingerprint,
            now=now,
        )

        if (
            row.id != operation_id
            or row.status != "completed"
        ):
            raise CustomerOperationReplayError()

        payload = deserialize_operation_response(
            row.response,
            identity=identity,
        )

        validate_replay_record(
            db,
            identity=identity,
            payload=payload,
            completed_at=row.completed_at,
        )

        if _utc_now() >= identity.expires_at:
            raise CustomerAuthenticationError()

        return payload

    except (
        CustomerOperationResponseError,
        CustomerReplayValidationError,
    ):
        raise CustomerOperationReplayError() from None

    except (
        CustomerAuthenticationError,
        CustomerSessionPersistenceError,
        CustomerOperationError,
        CustomerOperationRequestError,
    ):
        raise

    except Exception:
        raise CustomerOperationPersistenceError() from None

def recover_interrupted_customer_operation(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    operation_id: UUID,
    token: str,
    idempotency_key: str,
    request: STTRequest,
) -> CustomerOperationReservation:

    """Finalize an expired operation without restarting execution.

    Caller owns the transaction.
    """

    if type(operation_id) is not UUID:
        raise CustomerOperationOwnershipError()

    scope = {
        "organization_id": organization_id,
        "employee_id": employee_id,
        "conversation_id": conversation_id,
    }

    fingerprint = build_operation_fingerprint(
        idempotency_key=idempotency_key,
        request=request,
    )

    try:

        identity = authenticate_customer_session(
            db,
            **scope,
            token=token,
        )

        _validate_identity(identity, scope)

        row = _locked_operation(
            db,
            identity=identity,
            fingerprint=fingerprint,
        )

        now = _utc_now()

        _validate_operation(
            row,
            identity=identity,
            fingerprint=fingerprint,
            now=now,
        )

        if row.id != operation_id:
            raise CustomerOperationOwnershipError()

        if row.status in ("completed", "failed"):

            return CustomerOperationReservation(
                status=row.status,
                operation_id=row.id,
            )

        if now < row.lease_expires_at:

            return CustomerOperationReservation(
                status="processing",
                operation_id=row.id,
            )

        row.status = "failed"
        row.response = None
        row.completed_at = now
        row.updated_at = now

        _validate_operation(
            row,
            identity=identity,
            fingerprint=fingerprint,
            now=now,
        )

        db.flush()

        return CustomerOperationReservation(
            status="failed",
            operation_id=row.id,
        )

    except (
        CustomerAuthenticationError,
        CustomerSessionPersistenceError,
        CustomerOperationError,
        CustomerOperationRequestError,
    ):
        raise

    except Exception:
        raise CustomerOperationPersistenceError() from None
