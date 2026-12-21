from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from pydantic import ValidationError

from app.services import customer_language_confirmation as service

from app.schemas.customer_language_confirmation import (
    CustomerConfirmationDeclinedResponse,
)


@pytest.fixture
def context(monkeypatch):

    now = datetime.now(timezone.utc)

    scope = {
        "organization_id": uuid4(),
        "employee_id": uuid4(),
        "conversation_id": uuid4(),
    }

    confirmation_id = uuid4()

    identity = SimpleNamespace(
        session_id=uuid4(),
        expires_at=now + timedelta(minutes=10),
    )

    state = SimpleNamespace(
        preferred_language="en",
        language_version=2,
    )

    row = SimpleNamespace(
        id=confirmation_id,
        created_at=now - timedelta(seconds=10),
        expires_at=now + timedelta(minutes=2),
        consumed_at=None,
        proposed_language="te",
    )

    db = Mock()

    lock = Mock(return_value=(identity, state, row))

    update = Mock()

    monkeypatch.setattr(
        service,
        "_lock_valid_confirmation",
        lock,
    )

    monkeypatch.setattr(
        service,
        "_utc_now",
        lambda: now,
    )

    monkeypatch.setattr(
        service,
        "set_explicit_conversation_language",
        update,
    )

    return SimpleNamespace(
        now=now,
        scope=scope,
        confirmation_id=confirmation_id,
        identity=identity,
        state=state,
        row=row,
        db=db,
        lock=lock,
        update=update,
    )


def decline(context):

    return service.decline_language_confirmation(
        context.db,
        **context.scope,
        token="test-token",
        confirmation_id=context.confirmation_id,
    )


def test_decline_preserves_language(context):

    result = decline(context)

    assert result.confirmation_id == context.confirmation_id

    assert (
        result.conversation_id
        == context.scope["conversation_id"]
    )

    assert result.declined_at == context.now

    assert context.row.consumed_at == context.now
    assert context.state.preferred_language == "en"
    assert context.state.language_version == 2

    context.update.assert_not_called()
    context.db.flush.assert_called_once()
    context.db.commit.assert_not_called()

    context.lock.assert_called_once_with(
        context.db,
        **context.scope,
        token="test-token",
        confirmation_id=context.confirmation_id,
    )


def test_invalid_confirmation_rejected(context):

    context.lock.side_effect = (
        service.CustomerConfirmationError()
    )

    with pytest.raises(service.CustomerConfirmationError):

        decline(context)

    assert context.row.consumed_at is None

    context.db.flush.assert_not_called()
    context.update.assert_not_called()


def test_expiry_after_lock_rejected(context):

    context.row.expires_at = context.now

    with pytest.raises(service.CustomerConfirmationError):

        decline(context)

    assert context.row.consumed_at is None

    context.db.flush.assert_not_called()


def test_session_expiry_after_lock_rejected(context):

    context.identity.expires_at = context.now

    with pytest.raises(service.CustomerConfirmationError):

        decline(context)

    assert context.row.consumed_at is None

    context.db.flush.assert_not_called()


def test_future_creation_rejected(context):

    context.row.created_at = (
        context.now + timedelta(seconds=1)
    )

    with pytest.raises(service.CustomerConfirmationError):

        decline(context)

    context.db.flush.assert_not_called()


def test_flush_failure_not_reported_as_success(context):

    context.db.flush.side_effect = RuntimeError(
        "Database failure"
    )

    with pytest.raises(RuntimeError):

        decline(context)

    context.db.commit.assert_not_called()
    context.update.assert_not_called()


def test_decline_response(context):

    result = decline(context)

    response = CustomerConfirmationDeclinedResponse(
        confirmation_id=result.confirmation_id,
        conversation_id=result.conversation_id,
        declined_at=result.declined_at,
    )

    assert response.status == "declined"


def test_naive_timestamp_rejected(context):

    with pytest.raises(ValidationError):

        CustomerConfirmationDeclinedResponse(
            confirmation_id=context.confirmation_id,
            conversation_id=context.scope["conversation_id"],
            declined_at=context.now.replace(tzinfo=None),
        )


def test_extra_fields_rejected(context):

    with pytest.raises(ValidationError):

        CustomerConfirmationDeclinedResponse(
            confirmation_id=context.confirmation_id,
            conversation_id=context.scope["conversation_id"],
            declined_at=context.now,
            token="private-token",
        )
