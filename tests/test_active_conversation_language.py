
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from sqlalchemy.dialects import postgresql

from app.services.conversation_language_service import (
    get_active_conversation_language,
    ConversationLanguageValidationError,
    ConversationLanguageNotFoundError,
    ConversationLanguageStateError,
    ConversationLanguagePersistenceError,
)


@pytest.fixture
def context():

    scope = {
        "organization_id": uuid4(),
        "employee_id": uuid4(),
        "conversation_id": uuid4(),
    }

    conversation = SimpleNamespace(
        id=scope["conversation_id"],
        organization_id=scope["organization_id"],
        ai_employee_id=scope["employee_id"],
        status="active",
        lifecycle_version=0,
        preferred_language=None,
        language_source=None,
        language_updated_at=None,
        language_version=0,
    )

    employee = SimpleNamespace(
        id=scope["employee_id"],
        organization_id=scope["organization_id"],
        status="active",
        lifecycle_version=0,
    )

    db = Mock()

    employee_result = Mock()
    employee_result.scalar_one_or_none.return_value = employee

    conversation_result = Mock()
    conversation_result.scalar_one_or_none.return_value = conversation

    db.execute.side_effect = [
        employee_result,
        conversation_result,
    ]

    return SimpleNamespace(
        scope=scope,
        conversation=conversation,
        employee=employee,
        employee_result=employee_result,
        conversation_result=conversation_result,
        db=db,
    )


@pytest.mark.parametrize("lock", [True, False])
def test_active_reader(context, lock):

    result = get_active_conversation_language(
        context.db,
        **context.scope,
        lock=lock,
    )

    assert result.conversation_id == (
        context.scope["conversation_id"]
    )

    assert result.language_version == 0

    assert result.employee_lifecycle_version == 0
    assert result.conversation_lifecycle_version == 0

    statement = context.db.execute.call_args.args[0]

    compiled = statement.compile(
        dialect=postgresql.dialect()
    )

    assert ("FOR UPDATE" in str(compiled)) == lock

    for value in context.scope.values():

        assert value in compiled.params.values()

    context.db.commit.assert_not_called()
    context.db.rollback.assert_not_called()


@pytest.mark.parametrize(
    "field",
    ["id", "organization_id", "ai_employee_id"],
)
def test_identity_mismatch(context, field):

    setattr(context.conversation, field, uuid4())

    with pytest.raises(
        ConversationLanguagePersistenceError
    ):

        get_active_conversation_language(
            context.db,
            **context.scope,
        )


@pytest.mark.parametrize(
    "status",
    ["closed", "paused", "", None],
)
def test_inactive_conversation(context, status):

    context.conversation.status = status

    with pytest.raises(
        ConversationLanguageStateError
    ):

        get_active_conversation_language(
            context.db,
            **context.scope,
        )


def test_missing_conversation(context):

    context.conversation_result.scalar_one_or_none.return_value = None

    with pytest.raises(
        ConversationLanguageNotFoundError
    ):

        get_active_conversation_language(
            context.db,
            **context.scope,
        )


@pytest.mark.parametrize(
    "lock",
    [1, 0, "true", None, []],
)
def test_invalid_lock(context, lock):

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        get_active_conversation_language(
            context.db,
            **context.scope,
            lock=lock,
        )

    context.db.execute.assert_not_called()


def test_database_error_sanitized(context):

    context.db.execute.side_effect = RuntimeError(
        "private-database-information"
    )

    with pytest.raises(
        ConversationLanguagePersistenceError
    ) as error:

        get_active_conversation_language(
            context.db,
            **context.scope,
        )

    assert "private-database-information" not in str(
        error.value
    )


def test_invalid_stored_language_state(context):

    context.conversation.language_version = 1

    with pytest.raises(
        ConversationLanguageStateError
    ):

        get_active_conversation_language(
            context.db,
            **context.scope,
        )


@pytest.mark.parametrize("lock", [True, False])
def test_employee_first_lock_order(context, lock):

    get_active_conversation_language(
        context.db,
        **context.scope,
        lock=lock,
    )

    calls = context.db.execute.call_args_list

    assert len(calls) == 2

    employee_query = calls[0].args[0].compile(
        dialect=postgresql.dialect()
    )

    conversation_query = calls[1].args[0].compile(
        dialect=postgresql.dialect()
    )

    assert "FROM ai_employees" in str(employee_query)
    assert "FROM conversations" in str(conversation_query)

    assert ("FOR UPDATE" in str(employee_query)) == lock
    assert ("FOR UPDATE" in str(conversation_query)) == lock

    assert context.scope["organization_id"] in (
        employee_query.params.values()
    )

    assert context.scope["employee_id"] in (
        employee_query.params.values()
    )

    context.db.commit.assert_not_called()
    context.db.rollback.assert_not_called()


@pytest.mark.parametrize(
    "status",
    ["draft", "paused", "closed", "", None],
)
def test_inactive_employee_blocks_conversation(
    context,
    status,
):

    context.employee.status = status

    with pytest.raises(ConversationLanguageStateError):

        get_active_conversation_language(
            context.db,
            **context.scope,
        )

    assert context.db.execute.call_count == 1


@pytest.mark.parametrize(
    "field",
    ["id", "organization_id"],
)
def test_employee_identity_mismatch(context, field):

    setattr(context.employee, field, uuid4())

    with pytest.raises(
        ConversationLanguagePersistenceError
    ):

        get_active_conversation_language(
            context.db,
            **context.scope,
        )

    assert context.db.execute.call_count == 1


def test_missing_employee_blocks_conversation(context):

    context.employee_result.scalar_one_or_none.return_value = None

    with pytest.raises(
        ConversationLanguageNotFoundError
    ):

        get_active_conversation_language(
            context.db,
            **context.scope,
        )

    assert context.db.execute.call_count == 1


def test_conversation_query_failure_sanitized(context):

    context.db.execute.side_effect = [
        context.employee_result,
        RuntimeError("private-database-information"),
    ]

    with pytest.raises(
        ConversationLanguagePersistenceError
    ) as error:

        get_active_conversation_language(
            context.db,
            **context.scope,
            lock=True,
        )

    assert "private-database-information" not in str(
        error.value
    )

    assert context.db.execute.call_count == 2


@pytest.mark.parametrize(
    "target",
    ["employee", "conversation"],
)
@pytest.mark.parametrize(
    "invalid",
    [
        None,
        True,
        False,
        -1,
        "0",
        1.5,
        9223372036854775808,
    ],
)
def test_invalid_database_lifecycle_revision(
    context,
    target,
    invalid,
):

    setattr(
        getattr(context, target),
        "lifecycle_version",
        invalid,
    )

    with pytest.raises(
        ConversationLanguageStateError,
        match="Invalid lifecycle revision",
    ):

        get_active_conversation_language(
            context.db,
            **context.scope,
            lock=True,
        )

    context.db.commit.assert_not_called()


@pytest.mark.parametrize("lock", [True, False])
def test_nonzero_database_lifecycle_snapshot(
    context,
    lock,
):

    context.employee.lifecycle_version = 5
    context.conversation.lifecycle_version = 8

    result = get_active_conversation_language(
        context.db,
        **context.scope,
        lock=lock,
    )

    assert result.employee_lifecycle_version == 5
    assert result.conversation_lifecycle_version == 8

    context.db.commit.assert_not_called()


def test_maximum_database_lifecycle_revision(context):

    maximum = 9223372036854775807

    context.employee.lifecycle_version = maximum
    context.conversation.lifecycle_version = maximum

    result = get_active_conversation_language(
        context.db,
        **context.scope,
        lock=True,
    )

    assert result.employee_lifecycle_version == maximum
    assert result.conversation_lifecycle_version == maximum
