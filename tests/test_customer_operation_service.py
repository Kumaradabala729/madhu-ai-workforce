"""Persistent customer operation security tests."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from sqlalchemy.dialects import postgresql

from app.schemas.voice import STTRequest

from app.services import customer_operation_service as service

from app.services.customer_credentials import (
    CustomerAuthenticationError,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services.customer_operation_fingerprint import (
    build_operation_fingerprint,
)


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

    voice_request = STTRequest(
        audio_data=b"sample-audio",
        audio_format="wav",
        language="en",
    )

    key = "customer-operation-123456789"

    fingerprint = build_operation_fingerprint(
        idempotency_key=key,
        request=voice_request,
    )

    row = SimpleNamespace(
        id=uuid4(),
        execution_id=uuid4(),
        customer_session_id=identity.session_id,
        idempotency_key_hash=fingerprint.idempotency_key_hash,
        request_fingerprint=fingerprint.request_fingerprint,
        status="processing",
        response=None,
        created_at=now - timedelta(seconds=10),
        updated_at=now - timedelta(seconds=10),
        lease_expires_at=now + timedelta(minutes=4),
        expires_at=identity.expires_at,
        completed_at=None,
    )

    ownership = service.CustomerOperationOwnership(
        operation_id=row.id,
        execution_id=row.execution_id,
        identity=identity,
        fingerprint=fingerprint,
    )

    authenticate = Mock(return_value=identity)

    monkeypatch.setattr(
        service,
        "authenticate_customer_session",
        authenticate,
    )

    monkeypatch.setattr(
        service,
        "_utc_now",
        lambda: now,
    )

    db = Mock()

    inserted = Mock()
    inserted.scalar_one_or_none.return_value = None

    selected = Mock()
    selected.scalar_one_or_none.return_value = row

    db.execute.side_effect = [inserted, selected]

    return SimpleNamespace(
        now=now,
        scope=scope,
        identity=identity,
        request=voice_request,
        key=key,
        fingerprint=fingerprint,
        row=row,
        ownership=ownership,
        authenticate=authenticate,
        db=db,
        inserted=inserted,
        selected=selected,
        token="internal-test-token",
    )


def reserve(context):

    return service.reserve_customer_operation(
        context.db,
        **context.scope,
        token=context.token,
        idempotency_key=context.key,
        request=context.request,
    )


def require_owner(context, ownership=None):

    context.db.execute.side_effect = None

    context.db.execute.return_value = context.selected

    return service.require_operation_ownership(
        context.db,
        ownership=(
            context.ownership
            if ownership is None
            else ownership
        ),
        token=context.token,
    )


def test_new_operation_reserved(context, monkeypatch):

    identifiers = iter([
        context.row.id,
        context.row.execution_id,
    ])

    monkeypatch.setattr(
        service,
        "uuid4",
        lambda: next(identifiers),
    )

    context.inserted.scalar_one_or_none.return_value = (
        context.row.id
    )

    outcome = reserve(context)

    assert outcome.status == "reserved"

    assert outcome.ownership == context.ownership

    context.db.commit.assert_not_called()
    context.db.rollback.assert_not_called()


def test_processing_duplicate(context):

    outcome = reserve(context)

    assert outcome.status == "processing"
    assert outcome.ownership is None


def test_completed_duplicate(context):

    context.row.status = "completed"

    context.row.response = {
        "status": "generated",
    }

    context.row.completed_at = context.row.updated_at

    outcome = reserve(context)

    assert outcome.status == "completed"
    assert outcome.ownership is None


def test_failed_duplicate(context):

    context.row.status = "failed"

    context.row.completed_at = context.row.updated_at

    outcome = reserve(context)

    assert outcome.status == "failed"
    assert outcome.ownership is None


def test_expired_lease_requires_recovery(context):

    context.row.lease_expires_at = context.now

    outcome = reserve(context)

    assert outcome.status == "recovery_required"

    assert outcome.ownership is None


def test_changed_request_rejected(context):

    context.row.request_fingerprint = "f" * 64

    with pytest.raises(
        service.CustomerOperationConflictError
    ):
        reserve(context)


def test_cross_session_operation_rejected(context):

    context.row.customer_session_id = uuid4()

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        reserve(context)


def test_missing_operation_rejected(context):

    context.selected.scalar_one_or_none.return_value = None

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        reserve(context)


def test_authentication_failure_prevents_reservation(context):

    context.authenticate.side_effect = (
        CustomerAuthenticationError()
    )

    with pytest.raises(CustomerAuthenticationError):
        reserve(context)

    context.db.execute.assert_not_called()


def test_expired_session_prevents_reservation(context):

    context.authenticate.return_value = replace(
        context.identity,
        expires_at=context.now,
    )

    with pytest.raises(CustomerAuthenticationError):
        reserve(context)

    context.db.execute.assert_not_called()


def test_valid_ownership(context):

    assert require_owner(context) is context.row

    context.db.commit.assert_not_called()
    context.db.rollback.assert_not_called()


@pytest.mark.parametrize(
    "field_name",
    ["operation_id", "execution_id"],
)
def test_stale_ownership_rejected(context, field_name):

    ownership = replace(
        context.ownership,
        **{field_name: uuid4()},
    )

    with pytest.raises(
        service.CustomerOperationOwnershipError
    ):
        require_owner(context, ownership)


def test_expired_ownership_rejected(context):

    context.row.lease_expires_at = context.now

    with pytest.raises(
        service.CustomerOperationOwnershipError
    ):
        require_owner(context)


@pytest.mark.parametrize(
    "status",
    ["completed", "failed"],
)
def test_terminal_operation_cannot_execute(context, status):

    context.row.status = status

    context.row.completed_at = context.row.updated_at

    if status == "completed":
        context.row.response = {"status": "generated"}

    with pytest.raises(
        service.CustomerOperationOwnershipError
    ):
        require_owner(context)


def test_changed_session_identity_rejected(context):

    context.authenticate.return_value = replace(
        context.identity,
        employee_lifecycle_version=99,
    )

    with pytest.raises(CustomerAuthenticationError):
        require_owner(context)

    context.db.execute.assert_not_called()


@pytest.mark.parametrize(
    "status",
    [None, "", "unknown", "pending"],
)
def test_invalid_operation_status(context, status):

    context.row.status = status

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        reserve(context)


def test_processing_response_rejected(context):

    context.row.response = {"unexpected": True}

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        reserve(context)


def test_invalid_fingerprint_rejected(context):

    context.row.request_fingerprint = "invalid"

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        reserve(context)


def test_operation_expiry_cannot_exceed_session(context):

    context.row.expires_at += timedelta(minutes=1)

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        reserve(context)


def test_database_error_is_sanitized(context):

    context.db.execute.side_effect = RuntimeError(
        "private database information"
    )

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ) as error:

        reserve(context)

    assert "private database information" not in str(
        error.value
    )


def test_postgresql_conflict_and_lock_statements(context):

    reserve(context)

    calls = context.db.execute.call_args_list

    insert_sql = str(
        calls[0].args[0].compile(
            dialect=postgresql.dialect()
        )
    )

    select_sql = str(
        calls[1].args[0].compile(
            dialect=postgresql.dialect()
        )
    )

    assert "ON CONFLICT ON CONSTRAINT" in insert_sql

    assert "uq_customer_voice_operation_key" in insert_sql

    assert "DO NOTHING" in insert_sql

    assert "RETURNING" in insert_sql

    assert "FOR UPDATE" in select_sql


def test_ownership_repr_is_private(context):

    representation = repr(context.ownership)

    assert context.key not in representation

    assert context.fingerprint.request_fingerprint not in (
        representation
    )

    assert "identity=" not in representation

    assert "fingerprint=" not in representation

def make_generated_payload(context):

    from app.schemas.customer_voice import (
        CustomerVoiceGeneratedResponse,
    )

    return CustomerVoiceGeneratedResponse(
        conversation_id=context.identity.conversation_id,
        message_id=uuid4(),
        language="en",
        message="Welcome to our course.",
        created_at=context.now,
    )


def complete_operation(context, payload=None):

    context.db.execute.side_effect = None
    context.db.execute.return_value = context.selected

    return service.complete_customer_operation(
        context.db,
        ownership=context.ownership,
        token=context.token,
        payload=(
            make_generated_payload(context)
            if payload is None
            else payload
        ),
    )


def test_complete_operation(context):

    complete_operation(context)

    assert context.row.status == "completed"
    assert context.row.completed_at == context.now
    assert context.row.updated_at == context.now
    assert context.row.response["status"] == "generated"

    context.db.flush.assert_called_once()
    context.db.commit.assert_not_called()
    context.db.rollback.assert_not_called()


def test_completion_rejects_expired_lease(context):

    context.row.lease_expires_at = context.now

    with pytest.raises(
        service.CustomerOperationOwnershipError
    ):
        complete_operation(context)

    assert context.row.status == "processing"

    context.db.flush.assert_not_called()


def test_completion_rejects_invalid_payload(context):

    from app.services.customer_operation_response import (
        CustomerOperationResponseError,
    )

    with pytest.raises(CustomerOperationResponseError):
        complete_operation(
            context,
            payload={"status": "generated"},
        )

    assert context.row.status == "processing"
    assert context.row.response is None

    context.db.flush.assert_not_called()


def test_completion_rejects_cross_conversation(context):

    from app.services.customer_operation_response import (
        CustomerOperationResponseError,
    )

    payload = make_generated_payload(context).model_copy(
        update={"conversation_id": uuid4()}
    )

    with pytest.raises(CustomerOperationResponseError):
        complete_operation(context, payload=payload)

    assert context.row.status == "processing"

    context.db.flush.assert_not_called()


def test_completion_rejects_revoked_session(context):

    context.authenticate.side_effect = (
        CustomerAuthenticationError()
    )

    with pytest.raises(CustomerAuthenticationError):
        complete_operation(context)

    context.db.flush.assert_not_called()


def test_completion_cannot_execute_twice(context):

    complete_operation(context)

    with pytest.raises(
        service.CustomerOperationOwnershipError
    ):
        complete_operation(context)

    assert context.db.flush.call_count == 1


def test_completion_flush_failure_is_sanitized(context):

    context.db.flush.side_effect = RuntimeError(
        "private database failure"
    )

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ) as error:

        complete_operation(context)

    assert "private database failure" not in str(
        error.value
    )

    context.db.commit.assert_not_called()


def test_completion_rejects_stale_execution(context):

    context.row.execution_id = uuid4()

    with pytest.raises(
        service.CustomerOperationOwnershipError
    ):
        complete_operation(context)

    assert context.row.status == "processing"
    assert context.row.response is None

    context.db.flush.assert_not_called()


def test_completion_rejects_changed_session(context):

    context.authenticate.return_value = replace(
        context.identity,
        conversation_lifecycle_version=99,
    )

    with pytest.raises(CustomerAuthenticationError):
        complete_operation(context)

    context.db.flush.assert_not_called()


def test_completion_rejects_changed_fingerprint(context):

    context.row.request_fingerprint = "f" * 64

    with pytest.raises(
        service.CustomerOperationConflictError
    ):
        complete_operation(context)

    context.db.flush.assert_not_called()

def replay_operation(context, **changes):

    context.db.execute.side_effect = None

    def execute_statement(statement):

        entity = statement.column_descriptions[0].get(
            "entity"
        )

        from app.models.message import Message

        from app.models.customer_language_confirmation import (
            CustomerLanguageConfirmation,
        )

        if entity is Message:

            selected = Mock()

            selected.scalar_one_or_none.return_value = (
                getattr(context, "message_row", None)
            )

            return selected

        if entity is CustomerLanguageConfirmation:

            selected = Mock()

            selected.scalar_one_or_none.return_value = (
                getattr(context, "confirmation_row", None)
            )

            return selected

        return context.selected

    context.db.execute.side_effect = execute_statement

    arguments = {
        **context.scope,
        "operation_id": context.row.id,
        "token": context.token,
        "idempotency_key": context.key,
        "request": context.request,
    }

    arguments.update(changes)

    return service.replay_customer_operation(
        context.db,
        **arguments,
    )


def prepare_completed_operation(context):

    payload = make_generated_payload(context)

    context.message_row = SimpleNamespace(
        id=payload.message_id,
        conversation_id=payload.conversation_id,
        role="assistant",
        content=payload.message,
        created_at=payload.created_at,
    )

    complete_operation(context, payload=payload)

    context.db.reset_mock()
    context.authenticate.reset_mock()

    return payload


def test_replay_completed_operation(context):

    expected = prepare_completed_operation(context)

    result = replay_operation(context)

    assert result == expected

    context.authenticate.assert_called_once()

    context.db.flush.assert_not_called()
    context.db.commit.assert_not_called()
    context.db.rollback.assert_not_called()


def test_repeated_replay_returns_same_response(context):

    expected = prepare_completed_operation(context)

    first = replay_operation(context)
    second = replay_operation(context)

    assert first == second == expected

    assert context.authenticate.call_count == 2

    context.db.flush.assert_not_called()


def test_replay_rejects_processing_operation(context):

    with pytest.raises(
        service.CustomerOperationReplayError
    ):
        replay_operation(context)


def test_replay_rejects_failed_operation(context):

    context.row.status = "failed"
    context.row.completed_at = context.row.updated_at

    with pytest.raises(
        service.CustomerOperationReplayError
    ):
        replay_operation(context)


def test_replay_rejects_wrong_operation_id(context):

    prepare_completed_operation(context)

    with pytest.raises(
        service.CustomerOperationReplayError
    ):
        replay_operation(
            context,
            operation_id=uuid4(),
        )


@pytest.mark.parametrize(
    "invalid_id",
    [None, True, 123, "invalid"],
)
def test_replay_rejects_invalid_operation_id(
    context,
    invalid_id,
):

    with pytest.raises(
        service.CustomerOperationReplayError
    ):
        replay_operation(
            context,
            operation_id=invalid_id,
        )

    context.authenticate.assert_not_called()


def test_replay_rejects_changed_request(context):

    prepare_completed_operation(context)

    changed = context.request.model_copy(
        update={"audio_data": b"changed-audio"}
    )

    with pytest.raises(
        service.CustomerOperationConflictError
    ):
        replay_operation(
            context,
            request=changed,
        )


def test_replay_rejects_changed_key(context):

    prepare_completed_operation(context)

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        replay_operation(
            context,
            idempotency_key=context.key + "2",
        )


def test_replay_rejects_revoked_session(context):

    prepare_completed_operation(context)

    context.authenticate.side_effect = (
        CustomerAuthenticationError()
    )

    with pytest.raises(CustomerAuthenticationError):
        replay_operation(context)

    context.db.execute.assert_not_called()


def test_replay_rejects_expired_session(context):

    prepare_completed_operation(context)

    context.authenticate.return_value = replace(
        context.identity,
        expires_at=context.now,
    )

    with pytest.raises(CustomerAuthenticationError):
        replay_operation(context)


def test_replay_rejects_cross_session_record(context):

    prepare_completed_operation(context)

    context.row.customer_session_id = uuid4()

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        replay_operation(context)


def test_replay_rejects_cross_conversation_payload(context):

    prepare_completed_operation(context)

    context.row.response["payload"]["conversation_id"] = (
        str(uuid4())
    )

    with pytest.raises(
        service.CustomerOperationReplayError
    ):
        replay_operation(context)


def test_replay_rejects_corrupted_response(context):

    prepare_completed_operation(context)

    context.row.response["version"] = 999

    with pytest.raises(
        service.CustomerOperationReplayError
    ):
        replay_operation(context)


def test_replay_rejects_private_extra_fields(context):

    prepare_completed_operation(context)

    context.row.response["payload"]["private"] = (
        "private-customer-value"
    )

    with pytest.raises(
        service.CustomerOperationReplayError
    ) as error:

        replay_operation(context)

    assert "private-customer-value" not in str(
        error.value
    )


def test_completed_response_survives_lease_expiry(
    context,
    monkeypatch,
):

    expected = prepare_completed_operation(context)

    later = (
        context.row.lease_expires_at
        + timedelta(seconds=1)
    )

    monkeypatch.setattr(
        service,
        "_utc_now",
        lambda: later,
    )

    assert replay_operation(context) == expected


def test_confirmation_replay_rejects_missing_record(
    context,
):

    from app.schemas.customer_language_confirmation import (
        CustomerConfirmationIssuedResponse,
    )

    from app.services.voice_language_confirmation import (
        MESSAGES,
    )

    payload = CustomerConfirmationIssuedResponse(
        confirmation_id=uuid4(),
        proposed_language="te",
        expected_version=0,
        message=MESSAGES["te"],
        expires_at=(
            context.now + timedelta(minutes=3)
        ),
    )

    complete_operation(context, payload=payload)

    with pytest.raises(
        service.CustomerOperationReplayError
    ):
        replay_operation(context)

def test_replay_rejects_deleted_message(context):

    prepare_completed_operation(context)

    context.message_row = None

    with pytest.raises(
        service.CustomerOperationReplayError
    ):
        replay_operation(context)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", uuid4()),
        ("conversation_id", uuid4()),
        ("role", "user"),
        ("content", "modified message"),
        ("created_at", None),
    ],
)
def test_replay_rejects_changed_message(
    context,
    field,
    value,
):

    prepare_completed_operation(context)

    setattr(context.message_row, field, value)

    with pytest.raises(
        service.CustomerOperationReplayError
    ):
        replay_operation(context)


def prepare_confirmation_replay(
    context,
    monkeypatch,
):

    from app.schemas.customer_language_confirmation import (
        CustomerConfirmationIssuedResponse,
    )

    from app.services.voice_language_confirmation import (
        MESSAGES,
    )

    from app.services.conversation_language_service import (
        ConversationLanguageState,
    )

    from app.services import customer_operation_replay

    payload = CustomerConfirmationIssuedResponse(
        confirmation_id=uuid4(),
        proposed_language="te",
        expected_version=1,
        message=MESSAGES["te"],
        expires_at=context.now + timedelta(minutes=3),
    )

    context.confirmation_row = SimpleNamespace(
        id=payload.confirmation_id,
        customer_session_id=context.identity.session_id,
        proposed_language="te",
        expected_language_version=1,
        employee_lifecycle_version=(
            context.identity.employee_lifecycle_version
        ),
        conversation_lifecycle_version=(
            context.identity.conversation_lifecycle_version
        ),
        created_at=context.now - timedelta(seconds=1),
        expires_at=payload.expires_at,
        consumed_at=None,
    )

    state = ConversationLanguageState(
        conversation_id=context.identity.conversation_id,
        preferred_language="en",
        language_source="explicit",
        language_updated_at=context.now,
        language_version=1,
        employee_lifecycle_version=(
            context.identity.employee_lifecycle_version
        ),
        conversation_lifecycle_version=(
            context.identity.conversation_lifecycle_version
        ),
    )

    monkeypatch.setattr(
        customer_operation_replay,
        "get_active_conversation_language",
        Mock(return_value=state),
    )

    monkeypatch.setattr(
        customer_operation_replay,
        "_utc_now",
        lambda: context.now,
    )

    complete_operation(context, payload=payload)

    context.db.reset_mock()

    return payload


def test_replay_valid_confirmation(
    context,
    monkeypatch,
):

    expected = prepare_confirmation_replay(
        context,
        monkeypatch,
    )

    assert replay_operation(context) == expected

    context.db.flush.assert_not_called()
    context.db.commit.assert_not_called()


def test_replay_rejects_consumed_confirmation(
    context,
    monkeypatch,
):

    prepare_confirmation_replay(
        context,
        monkeypatch,
    )

    context.confirmation_row.consumed_at = context.now

    with pytest.raises(
        service.CustomerOperationReplayError
    ):
        replay_operation(context)


@pytest.mark.parametrize(
    "field,value",
    [
        ("customer_session_id", uuid4()),
        ("proposed_language", "hi"),
        ("expected_language_version", 2),
        ("employee_lifecycle_version", 99),
        ("conversation_lifecycle_version", 99),
    ],
)
def test_replay_rejects_changed_confirmation(
    context,
    monkeypatch,
    field,
    value,
):

    prepare_confirmation_replay(
        context,
        monkeypatch,
    )

    setattr(
        context.confirmation_row,
        field,
        value,
    )

    with pytest.raises(
        service.CustomerOperationReplayError
    ):
        replay_operation(context)
