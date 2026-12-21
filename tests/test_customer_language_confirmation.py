from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.services import customer_language_confirmation as service

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    generate_customer_credential,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services.conversation_language_service import (
    ConversationLanguageState,
)

from app.services.conversation_voice_service import (
    ConversationVoiceResult,
)

from app.services.voice_language_persistence_policy import (
    LanguagePersistenceDecision,
)

from app.services.voice_language_confirmation import (
    LanguageConfirmationPrompt,
)

from app.models.customer_language_confirmation import (
    CustomerLanguageConfirmation,
)


@pytest.fixture
def context(monkeypatch):

    now = datetime(
        2026, 12, 15, 12, 0,
        tzinfo=timezone.utc,
    )

    organization_id = uuid4()
    employee_id = uuid4()
    conversation_id = uuid4()

    identity = CustomerSessionIdentity(
        session_id=uuid4(),
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
        expires_at=now + timedelta(minutes=60),
    )

    state = ConversationLanguageState(
        conversation_id=conversation_id,
        preferred_language="en",
        language_source="explicit",
        language_updated_at=now - timedelta(minutes=10),
        language_version=1,
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
    )

    updated = replace(
        state,
        preferred_language="te",
        language_source="explicit",
        language_version=2,
        language_updated_at=now,
    )

    result = ConversationVoiceResult(
        transcription=Mock(),
        language_state=state,
        language_decision=LanguagePersistenceDecision(
            action="confirm",
            language="te",
        ),
        organization_id=organization_id,
        employee_id=employee_id,
    )

    prompt = LanguageConfirmationPrompt(
        conversation_id=conversation_id,
        proposed_language="te",
        expected_version=1,
        message="Continue in Telugu?",
    )

    row = CustomerLanguageConfirmation(
        id=uuid4(),
        customer_session_id=identity.session_id,
        proposed_language="te",
        expected_language_version=1,
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
        created_at=now - timedelta(minutes=1),
        expires_at=now + timedelta(minutes=4),
        consumed_at=None,
    )

    db = Mock()

    db.execute.return_value.scalar_one_or_none.return_value = row

    authenticate = Mock(return_value=identity)
    read_state = Mock(return_value=state)
    build_prompt = Mock(return_value=prompt)
    setter = Mock(return_value=updated)
    clock = Mock(return_value=now)

    monkeypatch.setattr(
        service, "authenticate_customer_session",
        authenticate,
    )

    monkeypatch.setattr(
        service, "get_active_conversation_language",
        read_state,
    )

    monkeypatch.setattr(
        service, "build_language_confirmation",
        build_prompt,
    )

    monkeypatch.setattr(
        service, "set_explicit_conversation_language",
        setter,
    )

    monkeypatch.setattr(
        service, "_utc_now", clock
    )

    scope = {
        "organization_id": organization_id,
        "employee_id": employee_id,
        "conversation_id": conversation_id,
        "token": generate_customer_credential().raw_token,
    }

    return SimpleNamespace(
        now=now,
        identity=identity,
        state=state,
        updated=updated,
        result=result,
        prompt=prompt,
        row=row,
        db=db,
        authenticate=authenticate,
        read_state=read_state,
        build_prompt=build_prompt,
        setter=setter,
        clock=clock,
        scope=scope,
    )


def issue(context):

    return service.issue_language_confirmation(
        context.db,
        **context.scope,
        voice_result=context.result,
    )


def consume(context):

    return service.consume_language_confirmation(
        context.db,
        **context.scope,
        confirmation_id=context.row.id,
    )


def assert_no_write(context):

    context.setter.assert_not_called()
    context.db.add.assert_not_called()
    context.db.flush.assert_not_called()
    context.db.commit.assert_not_called()


def test_issue_confirmation(context):

    issued = issue(context)

    row = context.db.add.call_args.args[0]

    assert issued.confirmation_id == row.id
    assert issued.proposed_language == "te"
    assert issued.expected_version == 1
    assert issued.message == context.prompt.message

    assert row.customer_session_id == (
        context.identity.session_id
    )

    assert row.created_at == context.now

    assert row.expires_at == (
        context.now + timedelta(minutes=5)
    )

    assert row.consumed_at is None

    assert row.employee_lifecycle_version == 2
    assert row.conversation_lifecycle_version == 3

    context.authenticate.assert_called_once_with(
        context.db,
        **context.scope,
    )

    context.db.flush.assert_called_once()
    context.db.commit.assert_not_called()
    context.setter.assert_not_called()


def test_issue_expiry_capped_by_session(context):

    expiry = context.now + timedelta(seconds=30)

    context.authenticate.return_value = replace(
        context.identity,
        expires_at=expiry,
    )

    issued = issue(context)

    assert issued.expires_at == expiry


def test_issue_expired_session_rejected(context):

    context.authenticate.return_value = replace(
        context.identity,
        expires_at=context.now,
    )

    with pytest.raises(service.CustomerConfirmationError):
        issue(context)

    assert_no_write(context)


@pytest.mark.parametrize(
    "field",
    ["organization_id", "employee_id"],
)
def test_issue_wrong_voice_scope(context, field):

    context.result = replace(
        context.result,
        **{field: uuid4()},
    )

    with pytest.raises(service.CustomerConfirmationError):
        issue(context)

    assert_no_write(context)


def test_issue_stale_voice_state(context):

    context.result = replace(
        context.result,
        language_state=replace(
            context.state,
            language_version=2,
        ),
    )

    with pytest.raises(service.CustomerConfirmationError):
        issue(context)

    assert_no_write(context)


def test_issue_untrusted_result_type(context):

    context.result = {"language": "te"}

    with pytest.raises(service.CustomerConfirmationError):
        issue(context)

    assert_no_write(context)


@pytest.mark.parametrize(
    "field, value",
    [
        ("proposed_language", "fr"),
        ("proposed_language", "en"),
        ("expected_version", 2),
    ],
)
def test_issue_invalid_prompt(context, field, value):

    context.build_prompt.return_value = replace(
        context.prompt,
        **{field: value},
    )

    with pytest.raises(service.CustomerConfirmationError):
        issue(context)

    assert_no_write(context)


def test_issue_wrong_prompt_conversation(context):

    context.build_prompt.return_value = replace(
        context.prompt,
        conversation_id=uuid4(),
    )

    with pytest.raises(service.CustomerConfirmationError):
        issue(context)

    assert_no_write(context)


def test_consume_confirmation(context):

    result = consume(context)

    assert result == context.updated
    assert context.row.consumed_at == context.now

    context.authenticate.assert_called_once_with(
        context.db,
        **context.scope,
    )

    context.setter.assert_called_once_with(
        context.db,
        organization_id=context.scope["organization_id"],
        employee_id=context.scope["employee_id"],
        conversation_id=context.scope["conversation_id"],
        language="te",
        expected_version=1,
    )

    context.db.flush.assert_called_once()
    context.db.commit.assert_not_called()


def test_confirmation_replay_rejected(context):

    consume(context)

    context.setter.reset_mock()
    context.db.flush.reset_mock()

    with pytest.raises(service.CustomerConfirmationError):
        consume(context)

    context.setter.assert_not_called()
    context.db.flush.assert_not_called()


def test_missing_confirmation_rejected(context):

    context.db.execute.return_value.scalar_one_or_none.return_value = None

    with pytest.raises(service.CustomerConfirmationError):
        consume(context)

    assert_no_write(context)


@pytest.mark.parametrize(
    "field",
    ["id", "customer_session_id"],
)
def test_wrong_confirmation_identity(context, field):

    original_id = context.row.id

    setattr(context.row, field, uuid4())

    with pytest.raises(service.CustomerConfirmationError):

        service.consume_language_confirmation(
            context.db,
            **context.scope,
            confirmation_id=original_id,
        )

    assert_no_write(context)


@pytest.mark.parametrize(
    "field, value",
    [
        ("expected_language_version", 0),
        ("expected_language_version", 2),
        ("expected_language_version", True),
        ("employee_lifecycle_version", 1),
        ("employee_lifecycle_version", 3),
        ("conversation_lifecycle_version", 2),
        ("conversation_lifecycle_version", 4),
        ("proposed_language", "fr"),
        ("proposed_language", "en"),
    ],
)
def test_invalid_confirmation_state(context, field, value):

    setattr(context.row, field, value)

    with pytest.raises(service.CustomerConfirmationError):
        consume(context)

    assert_no_write(context)


@pytest.mark.parametrize("offset", [-1, 0])
def test_expired_confirmation_rejected(context, offset):

    context.row.expires_at = (
        context.now + timedelta(seconds=offset)
    )

    with pytest.raises(service.CustomerConfirmationError):
        consume(context)

    assert_no_write(context)


def test_future_confirmation_rejected(context):

    context.row.created_at = (
        context.now + timedelta(seconds=1)
    )

    with pytest.raises(service.CustomerConfirmationError):
        consume(context)

    assert_no_write(context)


def test_excessive_confirmation_ttl_rejected(context):

    context.row.expires_at = (
        context.row.created_at + timedelta(minutes=6)
    )

    with pytest.raises(service.CustomerConfirmationError):
        consume(context)

    assert_no_write(context)


def test_confirmation_outlives_session_rejected(context):

    context.authenticate.return_value = replace(
        context.identity,
        expires_at=context.now + timedelta(seconds=30),
    )

    with pytest.raises(service.CustomerConfirmationError):
        consume(context)

    assert_no_write(context)


@pytest.mark.parametrize(
    "field",
    ["created_at", "expires_at"],
)
@pytest.mark.parametrize(
    "value",
    [None, "invalid", datetime(2026, 12, 15)],
)
def test_invalid_confirmation_timestamp(
    context, field, value,
):

    setattr(context.row, field, value)

    with pytest.raises(service.CustomerConfirmationError):
        consume(context)

    assert_no_write(context)


@pytest.mark.parametrize("operation", [issue, consume])
def test_authentication_failure_blocks_operation(
    context, operation,
):

    context.authenticate.side_effect = (
        CustomerAuthenticationError()
    )

    with pytest.raises(CustomerAuthenticationError):
        operation(context)

    context.read_state.assert_not_called()

    assert_no_write(context)


@pytest.mark.parametrize(
    "field",
    [
        "organization_id",
        "employee_id",
        "conversation_id",
        "employee_lifecycle_version",
        "conversation_lifecycle_version",
    ],
)
@pytest.mark.parametrize("operation", [issue, consume])
def test_authenticated_scope_or_revision_mismatch(
    context, field, operation,
):

    value = (
        99
        if field.endswith("_version")
        else uuid4()
    )

    context.authenticate.return_value = replace(
        context.identity,
        **{field: value},
    )

    with pytest.raises(service.CustomerConfirmationError):
        operation(context)

    assert_no_write(context)


def test_language_update_failure(context):

    context.setter.side_effect = RuntimeError(
        "private-update-failure"
    )

    with pytest.raises(RuntimeError):
        consume(context)

    assert context.row.consumed_at is None

    context.db.flush.assert_not_called()
    context.db.commit.assert_not_called()


@pytest.mark.parametrize(
    "field, value",
    [
        ("preferred_language", "hi"),
        ("language_source", "automatic"),
        ("language_version", 1),
    ],
)
def test_invalid_language_update_result(
    context, field, value,
):

    context.setter.return_value = replace(
        context.updated,
        **{field: value},
    )

    with pytest.raises(service.CustomerConfirmationError):
        consume(context)

    assert context.row.consumed_at is None

    context.db.flush.assert_not_called()
    context.db.commit.assert_not_called()


def test_expiry_during_language_update(context):

    context.clock.side_effect = [
        context.now,
        context.row.expires_at,
    ]

    with pytest.raises(service.CustomerConfirmationError):
        consume(context)

    assert context.row.consumed_at is None

    context.db.flush.assert_not_called()
    context.db.commit.assert_not_called()


def test_consumption_flush_failure(context):

    context.db.flush.side_effect = RuntimeError(
        "private-flush-failure"
    )

    with pytest.raises(RuntimeError):
        consume(context)

    context.db.commit.assert_not_called()


def test_confirmation_query_uses_row_lock(context):

    from sqlalchemy.dialects import postgresql

    consume(context)

    statement = context.db.execute.call_args.args[0]

    sql = str(
        statement.compile(
            dialect=postgresql.dialect()
        )
    )

    assert "FOR UPDATE" in sql

    assert (
        "customer_language_confirmations.customer_session_id"
        in sql
    )

    assert (
        "customer_language_confirmations.id"
        in sql
    )

    assert statement.get_execution_options()[
        "populate_existing"
    ] is True
