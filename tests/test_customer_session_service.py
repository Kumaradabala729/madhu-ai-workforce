from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.models import CustomerSession

from app.services import customer_session_service as service

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    generate_customer_credential,
)

from app.services.conversation_language_service import (
    ConversationLanguageState,
    ConversationLanguageStateError,
    ConversationLanguageNotFoundError,
    ConversationLanguagePersistenceError,
)


@pytest.fixture
def context(monkeypatch):

    now = datetime(
        2026, 12, 15, 10, 0,
        tzinfo=timezone.utc,
    )

    scope = {
        "organization_id": uuid4(),
        "employee_id": uuid4(),
        "conversation_id": uuid4(),
    }

    state = ConversationLanguageState(
        conversation_id=scope["conversation_id"],
        preferred_language=None,
        language_source=None,
        language_updated_at=None,
        language_version=0,
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
    )

    credential = generate_customer_credential()

    row = CustomerSession(
        id=uuid4(),
        organization_id=scope["organization_id"],
        ai_employee_id=scope["employee_id"],
        conversation_id=scope["conversation_id"],
        token_hash=credential.token_hash,
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
        created_at=now - timedelta(minutes=10),
        expires_at=now + timedelta(minutes=50),
        revoked_at=None,
    )

    db = Mock()

    db.execute.return_value.scalar_one_or_none.return_value = row

    reader = Mock(return_value=state)

    monkeypatch.setattr(
        service,
        "get_active_conversation_language",
        reader,
    )

    monkeypatch.setattr(
        service,
        "_utc_now",
        lambda: now,
    )

    return SimpleNamespace(
        now=now,
        scope=scope,
        state=state,
        credential=credential,
        row=row,
        db=db,
        reader=reader,
    )


def authenticate(context):

    return service.authenticate_customer_session(
        context.db,
        **context.scope,
        token=context.credential.raw_token,
    )


def revoke(context):

    return service.revoke_customer_session(
        context.db,
        **context.scope,
        session_id=context.row.id,
    )


def test_issue_customer_session(context):

    result = service.issue_customer_session(
        context.db,
        **context.scope,
    )

    row = context.db.add.call_args.args[0]

    assert row.token_hash == service.hash_customer_token(
        result.raw_token
    )

    assert row.created_at == context.now
    assert row.expires_at == (
        context.now + timedelta(minutes=60)
    )

    assert row.employee_lifecycle_version == 2
    assert row.conversation_lifecycle_version == 3

    assert row.revoked_at is None
    assert result.identity.session_id == row.id
    assert result.raw_token not in repr(result)

    context.reader.assert_called_once_with(
        context.db,
        **context.scope,
        lock=True,
    )

    context.db.flush.assert_called_once()
    context.db.commit.assert_not_called()
    context.db.rollback.assert_not_called()


def test_authenticate_valid_session(context):

    result = authenticate(context)

    assert result.session_id == context.row.id
    assert result.organization_id == (
        context.scope["organization_id"]
    )

    assert result.employee_lifecycle_version == 2
    assert result.conversation_lifecycle_version == 3

    assert context.db.execute.call_count == 2

    context.reader.assert_called_once_with(
        context.db,
        **context.scope,
        lock=True,
    )

    context.db.commit.assert_not_called()
    context.db.flush.assert_not_called()


def test_authentication_lock_order(context):

    events = []

    def execute(statement):

        locked = statement._for_update_arg is not None

        events.append(
            "session_locked" if locked else "lookup"
        )

        result = Mock()
        result.scalar_one_or_none.return_value = context.row

        return result

    def read(*args, **kwargs):

        events.append("employee_conversation_locked")
        assert kwargs["lock"] is True

        return context.state

    context.db.execute.side_effect = execute
    context.reader.side_effect = read

    authenticate(context)

    assert events == [
        "lookup",
        "employee_conversation_locked",
        "session_locked",
    ]


@pytest.mark.parametrize(
    "token",
    [None, True, "", "invalid", "mdcs_" + "B" * 43],
)
def test_invalid_token_blocks_database_access(
    context,
    token,
):

    with pytest.raises(CustomerAuthenticationError):

        service.authenticate_customer_session(
            context.db,
            **context.scope,
            token=token,
        )

    context.db.execute.assert_not_called()
    context.reader.assert_not_called()


@pytest.mark.parametrize(
    "field",
    ["organization_id", "employee_id", "conversation_id"],
)
def test_invalid_scope_id(context, field):

    scope = dict(context.scope)
    scope[field] = "invalid"

    with pytest.raises(CustomerAuthenticationError):

        service.authenticate_customer_session(
            context.db,
            **scope,
            token=context.credential.raw_token,
        )

    context.db.execute.assert_not_called()


@pytest.mark.parametrize(
    "field",
    ["organization_id", "ai_employee_id", "conversation_id"],
)
def test_cross_scope_session_rejected(context, field):

    setattr(context.row, field, uuid4())

    with pytest.raises(CustomerAuthenticationError):

        authenticate(context)

    context.reader.assert_not_called()


def test_unknown_session_rejected(context):

    context.db.execute.return_value.scalar_one_or_none.return_value = None

    with pytest.raises(CustomerAuthenticationError):

        authenticate(context)

    context.reader.assert_not_called()


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_expiry_boundary(context, offset):

    context.row.expires_at = (
        context.now + timedelta(seconds=offset)
    )

    if offset <= 0:

        with pytest.raises(CustomerAuthenticationError):

            authenticate(context)

    else:

        assert authenticate(context).session_id == context.row.id


def test_revoked_session_rejected(context):

    context.row.revoked_at = context.now

    with pytest.raises(CustomerAuthenticationError):

        authenticate(context)


@pytest.mark.parametrize(
    "field",
    [
        "employee_lifecycle_version",
        "conversation_lifecycle_version",
    ],
)
def test_stale_lifecycle_rejected(context, field):

    context.reader.return_value = replace(
        context.state,
        **{field: 10},
    )

    with pytest.raises(CustomerAuthenticationError):

        authenticate(context)


@pytest.mark.parametrize(
    "error",
    [
        ConversationLanguageStateError,
        ConversationLanguageNotFoundError,
    ],
)
def test_unavailable_conversation_rejected(context, error):

    context.reader.side_effect = error("Unavailable")

    with pytest.raises(CustomerAuthenticationError):

        authenticate(context)


def test_invalid_token_hash_rejected(context):

    context.row.token_hash = (
        generate_customer_credential().token_hash
    )

    with pytest.raises(CustomerAuthenticationError):

        authenticate(context)


@pytest.mark.parametrize(
    "field,value",
    [
        ("employee_lifecycle_version", True),
        ("employee_lifecycle_version", -1),
        ("conversation_lifecycle_version", None),
        ("conversation_lifecycle_version", 9223372036854775808),
        ("created_at", None),
        ("expires_at", None),
        ("expires_at", datetime(2026, 12, 15)),
    ],
)
def test_corrupted_session_rejected(context, field, value):

    setattr(context.row, field, value)

    with pytest.raises(CustomerAuthenticationError):

        authenticate(context)


def test_session_disappears_before_lock(context):

    first = Mock()
    first.scalar_one_or_none.return_value = context.row

    second = Mock()
    second.scalar_one_or_none.return_value = None

    context.db.execute.side_effect = [first, second]

    with pytest.raises(CustomerAuthenticationError):

        authenticate(context)


def test_revoke_session(context):

    assert revoke(context) is True

    assert context.row.revoked_at == context.now

    context.db.flush.assert_called_once()
    context.db.commit.assert_not_called()


def test_revoke_is_idempotent(context):

    context.row.revoked_at = context.now - timedelta(seconds=1)

    previous = context.row.revoked_at

    assert revoke(context) is False

    assert context.row.revoked_at == previous

    context.db.flush.assert_not_called()


def test_revoke_does_not_require_active_conversation(context):

    context.reader.side_effect = (
        ConversationLanguageStateError("Closed")
    )

    assert revoke(context) is True

    context.reader.assert_not_called()


def test_revoke_cross_tenant_rejected(context):

    context.row.organization_id = uuid4()

    with pytest.raises(CustomerAuthenticationError):

        revoke(context)

    context.db.flush.assert_not_called()


def test_revoked_session_cannot_authenticate(context):

    assert revoke(context) is True

    with pytest.raises(CustomerAuthenticationError):

        authenticate(context)


def test_database_error_is_sanitized(context):

    context.db.execute.side_effect = RuntimeError(
        "private-database-information"
    )

    with pytest.raises(
        service.CustomerSessionPersistenceError
    ) as error:

        authenticate(context)

    assert str(error.value) == (
        "Unable to process customer session."
    )

    assert error.value.__suppress_context__ is True


def test_conversation_database_failure(context):

    context.reader.side_effect = (
        ConversationLanguagePersistenceError(
            "private-database-information"
        )
    )

    with pytest.raises(
        service.CustomerSessionPersistenceError
    ):

        authenticate(context)


def test_issuance_flush_failure(context):

    context.db.flush.side_effect = RuntimeError(
        "private-database-information"
    )

    with pytest.raises(
        service.CustomerSessionPersistenceError
    ):

        service.issue_customer_session(
            context.db,
            **context.scope,
        )

    context.db.commit.assert_not_called()


def test_inactive_conversation_blocks_issuance(context):

    context.reader.side_effect = (
        ConversationLanguageStateError("Inactive")
    )

    with pytest.raises(CustomerAuthenticationError):

        service.issue_customer_session(
            context.db,
            **context.scope,
        )

    context.db.add.assert_not_called()
    context.db.flush.assert_not_called()
