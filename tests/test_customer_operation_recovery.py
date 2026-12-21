"""Interrupted customer operation recovery tests."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.schemas.voice import STTRequest

from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services import customer_operation_service as service


@pytest.fixture
def context(monkeypatch):

    now = datetime.now(timezone.utc)

    scope = {
        "organization_id": uuid4(),
        "employee_id": uuid4(),
        "conversation_id": uuid4(),
    }

    identity = CustomerSessionIdentity(
        session_id=uuid4(),
        **scope,
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
        expires_at=now + timedelta(minutes=30),
    )

    request = STTRequest(
        audio_data=b"sample-audio",
        audio_format="wav",
        language="en",
    )

    key = "recovery-operation-test-12345"

    fingerprint = service.build_operation_fingerprint(
        idempotency_key=key,
        request=request,
    )

    row = SimpleNamespace(
        id=uuid4(),
        execution_id=uuid4(),
        customer_session_id=identity.session_id,
        idempotency_key_hash=fingerprint.idempotency_key_hash,
        request_fingerprint=fingerprint.request_fingerprint,
        status="processing",
        response=None,
        created_at=now - timedelta(minutes=10),
        updated_at=now - timedelta(minutes=10),
        lease_expires_at=now - timedelta(minutes=5),
        expires_at=identity.expires_at,
        completed_at=None,
    )

    authenticate = Mock(return_value=identity)
    locked = Mock(return_value=row)

    monkeypatch.setattr(
        service,
        "authenticate_customer_session",
        authenticate,
    )

    monkeypatch.setattr(
        service,
        "_locked_operation",
        locked,
    )

    monkeypatch.setattr(
        service,
        "_utc_now",
        lambda: now,
    )

    db = Mock()

    arguments = {
        **scope,
        "operation_id": row.id,
        "token": "internal-test-token",
        "idempotency_key": key,
        "request": request,
    }

    return SimpleNamespace(
        now=now,
        identity=identity,
        fingerprint=fingerprint,
        row=row,
        authenticate=authenticate,
        locked=locked,
        db=db,
        arguments=arguments,
    )


def recover(context, **changes):

    arguments = {
        **context.arguments,
        **changes,
    }

    return service.recover_interrupted_customer_operation(
        context.db,
        **arguments,
    )


def test_expired_operation_finalized(context):

    execution_id = context.row.execution_id

    outcome = recover(context)

    assert outcome.status == "failed"
    assert outcome.ownership is None
    assert context.row.status == "failed"
    assert context.row.completed_at == context.now
    assert context.row.updated_at == context.now
    assert context.row.response is None
    assert context.row.execution_id == execution_id

    context.db.flush.assert_called_once()
    context.db.commit.assert_not_called()


def test_active_operation_preserved(context):

    context.row.lease_expires_at = (
        context.now + timedelta(minutes=2)
    )

    outcome = recover(context)

    assert outcome.status == "processing"
    assert outcome.ownership is None
    assert context.row.completed_at is None

    context.db.flush.assert_not_called()


def test_exact_lease_boundary(context):

    context.row.lease_expires_at = context.now

    assert recover(context).status == "failed"


def test_completed_operation_preserved(context):

    response = {"version": 1}

    context.row.status = "completed"
    context.row.response = response
    context.row.completed_at = context.row.created_at

    outcome = recover(context)

    assert outcome.status == "completed"
    assert context.row.response is response

    context.db.flush.assert_not_called()


def test_repeated_recovery_is_idempotent(context):

    first = recover(context)
    second = recover(context)

    assert first == second

    context.db.flush.assert_called_once()


def test_wrong_operation_id(context):

    with pytest.raises(
        service.CustomerOperationOwnershipError
    ):

        recover(context, operation_id=uuid4())

    context.db.flush.assert_not_called()


def test_invalid_operation_id(context):

    with pytest.raises(
        service.CustomerOperationOwnershipError
    ):

        recover(context, operation_id="invalid")

    context.authenticate.assert_not_called()


def test_changed_audio_rejected(context):

    changed = context.arguments["request"].model_copy(
        update={"audio_data": b"changed-audio"}
    )

    with pytest.raises(
        service.CustomerOperationConflictError
    ):

        recover(context, request=changed)

    context.db.flush.assert_not_called()


def test_changed_key_rejected(context):

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):

        recover(
            context,
            idempotency_key="different-operation-12345",
        )

    context.db.flush.assert_not_called()


def test_revoked_session_rejected(context):

    context.authenticate.side_effect = (
        service.CustomerAuthenticationError()
    )

    with pytest.raises(
        service.CustomerAuthenticationError
    ):

        recover(context)

    context.locked.assert_not_called()
    context.db.flush.assert_not_called()


def test_cross_session_operation_rejected(context):

    context.row.customer_session_id = uuid4()

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):

        recover(context)

    context.db.flush.assert_not_called()


def test_corrupt_operation_rejected(context):

    context.row.response = {"unexpected": "response"}

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):

        recover(context)

    context.db.flush.assert_not_called()


def test_flush_failure_sanitized(context):

    context.db.flush.side_effect = RuntimeError(
        "private database failure"
    )

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ) as captured:

        recover(context)

    assert "private database failure" not in str(
        captured.value
    )

    context.db.commit.assert_not_called()
