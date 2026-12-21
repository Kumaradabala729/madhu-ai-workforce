"""Database-backed replay security regression."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)

from app.schemas.customer_language_confirmation import (
    CustomerConfirmationIssuedResponse,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services.voice_language_confirmation import (
    MESSAGES,
)

from app.services import customer_operation_replay as service


@pytest.fixture
def context(monkeypatch):

    now = datetime.now(timezone.utc)

    identity = CustomerSessionIdentity(
        session_id=uuid4(),
        organization_id=uuid4(),
        employee_id=uuid4(),
        conversation_id=uuid4(),
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
        expires_at=now + timedelta(minutes=30),
    )

    generated = CustomerVoiceGeneratedResponse(
        conversation_id=identity.conversation_id,
        message_id=uuid4(),
        language="en",
        message="Welcome to our Python course.",
        created_at=now - timedelta(seconds=2),
    )

    confirmation = CustomerConfirmationIssuedResponse(
        confirmation_id=uuid4(),
        proposed_language="te",
        expected_version=1,
        message=MESSAGES["te"],
        expires_at=now + timedelta(minutes=3),
    )

    message_row = SimpleNamespace(
        id=generated.message_id,
        conversation_id=identity.conversation_id,
        role="assistant",
        content=generated.message,
        created_at=generated.created_at,
    )

    confirmation_row = SimpleNamespace(
        id=confirmation.confirmation_id,
        customer_session_id=identity.session_id,
        proposed_language="te",
        expected_language_version=1,
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
        created_at=now - timedelta(seconds=2),
        expires_at=confirmation.expires_at,
        consumed_at=None,
    )

    state = SimpleNamespace(
        conversation_id=identity.conversation_id,
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
        language_version=1,
        preferred_language="en",
    )

    monkeypatch.setattr(
        service,
        "_utc_now",
        lambda: now,
    )

    monkeypatch.setattr(
        service,
        "get_active_conversation_language",
        Mock(return_value=state),
    )

    monkeypatch.setattr(
        service,
        "require_trusted_language_state",
        lambda value: value,
    )

    db = Mock()

    return SimpleNamespace(
        now=now,
        identity=identity,
        generated=generated,
        confirmation=confirmation,
        message_row=message_row,
        confirmation_row=confirmation_row,
        state=state,
        db=db,
    )


def validate(context, *, confirmation=False):

    row = (
        context.confirmation_row
        if confirmation
        else context.message_row
    )

    payload = (
        context.confirmation
        if confirmation
        else context.generated
    )

    context.db.execute.return_value.scalar_one_or_none.return_value = row

    return service.validate_replay_record(
        context.db,
        identity=context.identity,
        payload=payload,
        completed_at=context.now,
    )


def test_valid_message(context):

    validate(context)

    context.db.commit.assert_not_called()
    context.db.flush.assert_not_called()


@pytest.mark.parametrize(
    "field_name,value",
    [
        ("id", uuid4()),
        ("conversation_id", uuid4()),
        ("role", "user"),
        ("content", "changed content"),
        ("created_at", None),
    ],
)
def test_invalid_message_record(
    context,
    field_name,
    value,
):

    setattr(context.message_row, field_name, value)

    with pytest.raises(service.CustomerReplayValidationError):
        validate(context)


def test_missing_message(context):

    context.message_row = None

    with pytest.raises(service.CustomerReplayValidationError):
        validate(context)


def test_valid_confirmation(context):

    validate(context, confirmation=True)

    context.db.commit.assert_not_called()
    context.db.flush.assert_not_called()


@pytest.mark.parametrize(
    "field_name,value",
    [
        ("id", uuid4()),
        ("customer_session_id", uuid4()),
        ("proposed_language", "hi"),
        ("expected_language_version", 2),
        ("employee_lifecycle_version", 9),
        ("conversation_lifecycle_version", 9),
        ("created_at", None),
        ("expires_at", None),
    ],
)
def test_invalid_confirmation_record(
    context,
    field_name,
    value,
):

    setattr(
        context.confirmation_row,
        field_name,
        value,
    )

    with pytest.raises(service.CustomerReplayValidationError):
        validate(context, confirmation=True)


def test_consumed_confirmation(context):

    context.confirmation_row.consumed_at = context.now

    with pytest.raises(service.CustomerReplayValidationError):
        validate(context, confirmation=True)


def test_expired_confirmation(context):

    context.confirmation_row.expires_at = context.now

    context.confirmation = context.confirmation.model_copy(
        update={"expires_at": context.now}
    )

    with pytest.raises(service.CustomerReplayValidationError):
        validate(context, confirmation=True)


def test_missing_confirmation(context):

    context.confirmation_row = None

    with pytest.raises(service.CustomerReplayValidationError):
        validate(context, confirmation=True)


@pytest.mark.parametrize(
    "field_name,value",
    [
        ("conversation_id", uuid4()),
        ("language_version", 2),
        ("preferred_language", "te"),
        ("employee_lifecycle_version", 99),
        ("conversation_lifecycle_version", 99),
    ],
)
def test_changed_conversation_state(
    context,
    field_name,
    value,
):

    setattr(context.state, field_name, value)

    with pytest.raises(service.CustomerReplayValidationError):
        validate(context, confirmation=True)


def test_database_failure_is_sanitized(context):

    context.db.execute.side_effect = RuntimeError(
        "private database information"
    )

    with pytest.raises(
        service.CustomerReplayValidationError
    ) as error:

        validate(context)

    assert "private database information" not in str(
        error.value
    )


def test_expired_customer_session(context):

    from dataclasses import replace

    context.identity = replace(
        context.identity,
        expires_at=context.now,
    )

    with pytest.raises(service.CustomerReplayValidationError):
        validate(context)

    context.db.execute.assert_not_called()


def test_invalid_payload(context):

    with pytest.raises(service.CustomerReplayValidationError):

        service.validate_replay_record(
            context.db,
            identity=context.identity,
            payload={"status": "generated"},
            completed_at=context.now,
        )
