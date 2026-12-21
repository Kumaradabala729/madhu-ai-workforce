
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from sqlalchemy.dialects import postgresql

from app.services.conversation_language_service import (
    ConversationLanguageValidationError,
    ConversationLanguageNotFoundError,
    ConversationLanguageStateError,
    ConversationLanguageConflictError,
    ConversationLanguagePersistenceError,
    get_conversation_language,
    set_explicit_conversation_language,
)


@pytest.fixture
def scope():

    return {
        "organization_id": uuid4(),
        "employee_id": uuid4(),
        "conversation_id": uuid4(),
    }


@pytest.fixture
def conversation(scope):

    return SimpleNamespace(
        id=scope["conversation_id"],
        organization_id=scope["organization_id"],
        ai_employee_id=scope["employee_id"],
        status="active",
        preferred_language=None,
        language_source=None,
        language_updated_at=None,
        language_version=0,
        updated_at=datetime.now(timezone.utc),
    )


def result(value):

    response = Mock()

    response.scalar_one_or_none.return_value = value

    return response


def make_db(*values):

    db = Mock()

    db.execute.side_effect = [
        result(value) for value in values
    ]

    return db


def test_read_initial_state(scope, conversation):

    db = make_db(conversation)

    state = get_conversation_language(db, **scope)

    assert state.preferred_language is None
    assert state.language_version == 0

    db.commit.assert_not_called()


@pytest.mark.parametrize("language", ["en", "te", "hi"])
def test_explicit_language_update(
    scope,
    conversation,
    language,
):

    db = make_db(
        conversation,
        conversation.id,
    )

    state = set_explicit_conversation_language(
        db,
        **scope,
        language=language,
        expected_version=0,
    )

    assert state.preferred_language == language
    assert state.language_source == "explicit"
    assert state.language_version == 1

    assert state.language_updated_at > conversation.updated_at

    assert db.execute.call_count == 2

    db.expire.assert_called_once_with(conversation)

    db.commit.assert_not_called()
    db.rollback.assert_not_called()


def test_sql_contains_scope_and_version(
    scope,
    conversation,
):

    db = make_db(
        conversation,
        conversation.id,
    )

    set_explicit_conversation_language(
        db,
        **scope,
        language="te",
        expected_version=0,
    )

    dialect = postgresql.dialect()

    read_sql = str(
        db.execute.call_args_list[0].args[0].compile(
            dialect=dialect
        )
    )

    write_sql = str(
        db.execute.call_args_list[1].args[0].compile(
            dialect=dialect
        )
    )

    assert "FOR UPDATE" in read_sql

    for field in (
        "conversations.organization_id",
        "conversations.ai_employee_id",
        "conversations.id",
    ):

        assert field in read_sql
        assert field in write_sql

    where_sql = write_sql.split("WHERE", 1)[1]

    assert "conversations.language_version" in where_sql
    assert "conversations.status" in where_sql
    assert "RETURNING" in write_sql


@pytest.mark.parametrize(
    "language",
    ["fr", "EN", "", None, True, 1, []],
)
def test_invalid_language(scope, language):

    db = Mock()

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        set_explicit_conversation_language(
            db,
            **scope,
            language=language,
            expected_version=0,
        )

    db.execute.assert_not_called()


@pytest.mark.parametrize(
    "version",
    [-1, True, "0", 0.0, None, 2147483648],
)
def test_invalid_version(scope, version):

    db = Mock()

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        set_explicit_conversation_language(
            db,
            **scope,
            language="en",
            expected_version=version,
        )

    db.execute.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "organization_id",
        "employee_id",
        "conversation_id",
    ],
)
def test_invalid_scope(scope, field):

    scope[field] = "invalid"

    db = Mock()

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        get_conversation_language(db, **scope)

    db.execute.assert_not_called()


def test_missing_conversation_read(scope):

    db = make_db(None)

    with pytest.raises(
        ConversationLanguageNotFoundError
    ):

        get_conversation_language(db, **scope)


def test_missing_conversation_update(scope):

    db = make_db(None)

    with pytest.raises(
        ConversationLanguageNotFoundError
    ):

        set_explicit_conversation_language(
            db,
            **scope,
            language="en",
            expected_version=0,
        )

    assert db.execute.call_count == 1


def test_closed_conversation(scope, conversation):

    conversation.status = "closed"

    db = make_db(conversation)

    with pytest.raises(
        ConversationLanguageStateError
    ):

        set_explicit_conversation_language(
            db,
            **scope,
            language="te",
            expected_version=0,
        )

    assert db.execute.call_count == 1


def test_stale_version(scope, conversation):

    db = make_db(conversation)

    with pytest.raises(
        ConversationLanguageConflictError
    ):

        set_explicit_conversation_language(
            db,
            **scope,
            language="hi",
            expected_version=1,
        )

    assert db.execute.call_count == 1


def test_atomic_update_conflict(scope, conversation):

    db = make_db(conversation, None)

    with pytest.raises(
        ConversationLanguageConflictError
    ):

        set_explicit_conversation_language(
            db,
            **scope,
            language="en",
            expected_version=0,
        )

    db.expire.assert_not_called()


def set_existing_language(
    conversation,
    *,
    language="en",
    source="explicit",
    version=1,
):

    conversation.preferred_language = language
    conversation.language_source = source
    conversation.language_version = version

    conversation.language_updated_at = datetime.now(
        timezone.utc
    )


def test_idempotent_update(scope, conversation):

    set_existing_language(conversation)

    db = make_db(conversation)

    state = set_explicit_conversation_language(
        db,
        **scope,
        language="en",
        expected_version=1,
    )

    assert state.language_version == 1

    assert db.execute.call_count == 1


def test_explicit_language_switch(scope, conversation):

    set_existing_language(conversation)

    db = make_db(
        conversation,
        conversation.id,
    )

    state = set_explicit_conversation_language(
        db,
        **scope,
        language="te",
        expected_version=1,
    )

    assert state.preferred_language == "te"
    assert state.language_version == 2


def test_confirm_automatic_language(scope, conversation):

    set_existing_language(
        conversation,
        language="hi",
        source="automatic",
    )

    db = make_db(
        conversation,
        conversation.id,
    )

    state = set_explicit_conversation_language(
        db,
        **scope,
        language="hi",
        expected_version=1,
    )

    assert state.language_source == "explicit"
    assert state.language_version == 2


def test_version_exhaustion(scope, conversation):

    set_existing_language(
        conversation,
        version=2147483647,
    )

    db = make_db(conversation)

    with pytest.raises(
        ConversationLanguageStateError
    ):

        set_explicit_conversation_language(
            db,
            **scope,
            language="te",
            expected_version=2147483647,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"language_version": -1},
        {"language_version": True},
        {"preferred_language": "en"},
        {"language_source": "automatic"},
        {"language_version": 1},
    ],
)
def test_invalid_stored_state(
    scope,
    conversation,
    changes,
):

    for key, value in changes.items():

        setattr(conversation, key, value)

    db = make_db(conversation)

    with pytest.raises(
        ConversationLanguageStateError
    ):

        get_conversation_language(db, **scope)


def test_database_error_sanitized(scope):

    db = Mock()

    db.execute.side_effect = RuntimeError(
        "private-database-information"
    )

    with pytest.raises(
        ConversationLanguagePersistenceError
    ) as error:

        get_conversation_language(db, **scope)

    assert "private-database-information" not in str(
        error.value
    )


def test_write_error_sanitized(scope, conversation):

    db = Mock()

    db.execute.side_effect = [
        result(conversation),
        RuntimeError("private-database-information"),
    ]

    with pytest.raises(
        ConversationLanguagePersistenceError
    ) as error:

        set_explicit_conversation_language(
            db,
            **scope,
            language="hi",
            expected_version=0,
        )

    assert "private-database-information" not in str(
        error.value
    )

    db.commit.assert_not_called()


def test_sql_scope_parameter_values(
    scope,
    conversation,
):

    db = make_db(conversation, conversation.id)

    set_explicit_conversation_language(
        db,
        **scope,
        language="te",
        expected_version=0,
    )

    dialect = postgresql.dialect()

    read_statement = db.execute.call_args_list[0].args[0]

    write_statement = db.execute.call_args_list[1].args[0]

    read = read_statement.compile(dialect=dialect)

    write = write_statement.compile(dialect=dialect)

    for field, value in (
        ("organization_id_1", scope["organization_id"]),
        ("ai_employee_id_1", scope["employee_id"]),
        ("id_1", scope["conversation_id"]),
    ):

        assert read.params[field] == value
        assert write.params[field] == value

    assert write.params["language_version_1"] == 0

    assert write.params["status_1"] == "active"

    assert write.params["preferred_language"] == "te"

    assert write.params["language_source"] == "explicit"

    assert write.params["language_version"] == 1

    for compiled in (read, write):

        where_sql = str(compiled).split("WHERE", 1)[1]

        for field in (
            "organization_id",
            "ai_employee_id",
            "id",
        ):

            assert f"conversations.{field} =" in where_sql


def test_unexpected_returned_identity(
    scope,
    conversation,
):

    db = make_db(conversation, uuid4())

    with pytest.raises(
        ConversationLanguagePersistenceError
    ):

        set_explicit_conversation_language(
            db,
            **scope,
            language="en",
            expected_version=0,
        )

    db.expire.assert_not_called()
    db.commit.assert_not_called()


def test_invalid_conversation_timestamp(
    scope,
    conversation,
):

    conversation.updated_at = datetime.now()

    db = make_db(conversation)

    with pytest.raises(
        ConversationLanguageStateError
    ):

        set_explicit_conversation_language(
            db,
            **scope,
            language="en",
            expected_version=0,
        )

    assert db.execute.call_count == 1


def test_stale_idempotent_request_rejected(
    scope,
    conversation,
):

    set_existing_language(conversation)

    db = make_db(conversation)

    with pytest.raises(
        ConversationLanguageConflictError
    ):

        set_explicit_conversation_language(
            db,
            **scope,
            language="en",
            expected_version=0,
        )

    assert db.execute.call_count == 1


from app.services.conversation_language_service import (
    ConversationLanguageConfirmationRequiredError,
    set_automatic_conversation_language,
)


@pytest.mark.parametrize("language", ["en", "te", "hi"])
def test_automatic_initial_language(
    scope,
    conversation,
    language,
):

    db = make_db(conversation, conversation.id)

    state = set_automatic_conversation_language(
        db,
        **scope,
        language=language,
        expected_version=0,
    )

    assert state.preferred_language == language
    assert state.language_source == "automatic"
    assert state.language_version == 1

    compiled = db.execute.call_args_list[1].args[0].compile(
        dialect=postgresql.dialect()
    )

    assert compiled.params["language_source"] == "automatic"
    assert compiled.params["preferred_language"] == language

    db.commit.assert_not_called()
    db.rollback.assert_not_called()


@pytest.mark.parametrize("language", ["en", "te", "hi"])
@pytest.mark.parametrize("source", ["explicit", "automatic"])
def test_automatic_same_language_preserved(
    scope,
    conversation,
    language,
    source,
):

    set_existing_language(
        conversation,
        language=language,
        source=source,
    )

    db = make_db(conversation)

    state = set_automatic_conversation_language(
        db,
        **scope,
        language=language,
        expected_version=1,
    )

    assert state.preferred_language == language
    assert state.language_source == source
    assert state.language_version == 1

    assert db.execute.call_count == 1

    db.expire.assert_not_called()
    db.commit.assert_not_called()


@pytest.mark.parametrize("source", ["explicit", "automatic"])
@pytest.mark.parametrize(
    "existing,detected",
    [
        ("en", "te"),
        ("en", "hi"),
        ("te", "en"),
        ("te", "hi"),
        ("hi", "en"),
        ("hi", "te"),
    ],
)
def test_automatic_language_change_requires_confirmation(
    scope,
    conversation,
    source,
    existing,
    detected,
):

    set_existing_language(
        conversation,
        language=existing,
        source=source,
    )

    db = make_db(conversation)

    with pytest.raises(
        ConversationLanguageConfirmationRequiredError
    ):

        set_automatic_conversation_language(
            db,
            **scope,
            language=detected,
            expected_version=1,
        )

    assert db.execute.call_count == 1

    db.expire.assert_not_called()
    db.commit.assert_not_called()


def test_automatic_stale_version(
    scope,
    conversation,
):

    set_existing_language(conversation)

    db = make_db(conversation)

    with pytest.raises(
        ConversationLanguageConflictError
    ):

        set_automatic_conversation_language(
            db,
            **scope,
            language="en",
            expected_version=0,
        )

    assert db.execute.call_count == 1


def test_automatic_closed_conversation(
    scope,
    conversation,
):

    conversation.status = "closed"

    db = make_db(conversation)

    with pytest.raises(
        ConversationLanguageStateError
    ):

        set_automatic_conversation_language(
            db,
            **scope,
            language="en",
            expected_version=0,
        )

    assert db.execute.call_count == 1


def test_automatic_missing_conversation(scope):

    db = make_db(None)

    with pytest.raises(
        ConversationLanguageNotFoundError
    ):

        set_automatic_conversation_language(
            db,
            **scope,
            language="en",
            expected_version=0,
        )

    assert db.execute.call_count == 1


@pytest.mark.parametrize(
    "language",
    ["fr", "EN", "", None, True, 1, []],
)
def test_automatic_invalid_language(scope, language):

    db = Mock()

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        set_automatic_conversation_language(
            db,
            **scope,
            language=language,
            expected_version=0,
        )

    db.execute.assert_not_called()


def test_automatic_atomic_update_conflict(
    scope,
    conversation,
):

    db = make_db(conversation, None)

    with pytest.raises(
        ConversationLanguageConflictError
    ):

        set_automatic_conversation_language(
            db,
            **scope,
            language="te",
            expected_version=0,
        )

    db.expire.assert_not_called()
    db.commit.assert_not_called()
