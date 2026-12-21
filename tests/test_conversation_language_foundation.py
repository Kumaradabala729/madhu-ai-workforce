
from datetime import datetime, timezone

import pytest

from pydantic import ValidationError

from sqlalchemy import (
    CheckConstraint,
    Column,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    insert,
    select,
)

from sqlalchemy.exc import IntegrityError

from app.models.conversation import Conversation

from app.schemas.conversation import (
    ConversationLanguageUpdateRequest,
)


@pytest.fixture
def language_table():

    engine = create_engine("sqlite:///:memory:")

    metadata = MetaData()

    original = Conversation.__table__

    constraints = [
        CheckConstraint(
            str(constraint.sqltext),
            name=constraint.name,
        )
        for constraint in original.constraints
        if isinstance(constraint, CheckConstraint)
        and constraint.name.startswith(
            "ck_conversation_language_"
        )
    ]

    table = Table(
        "language_test",
        metadata,
        Column("preferred_language", String(8)),
        Column("language_source", String(20)),
        Column("language_updated_at", String(50)),
        Column(
            "language_version",
            Integer,
            nullable=False,
            server_default="0",
        ),
        *constraints,
    )

    metadata.create_all(engine)

    try:
        yield engine, table

    finally:
        engine.dispose()


def test_model_language_columns():

    columns = Conversation.__table__.columns

    assert columns.preferred_language.nullable
    assert columns.language_source.nullable
    assert columns.language_updated_at.nullable

    assert columns.language_updated_at.type.timezone

    assert not columns.language_version.nullable
    assert columns.language_version.default.arg == 0


def test_model_language_constraints():

    names = {
        constraint.name
        for constraint in Conversation.__table__.constraints
    }

    assert "ck_conversation_language_state" in names
    assert "ck_conversation_language_version" in names


def test_initial_language_state(language_table):

    engine, table = language_table

    with engine.begin() as connection:

        connection.execute(insert(table).values())

        row = connection.execute(
            select(table)
        ).mappings().one()

        assert row["preferred_language"] is None
        assert row["language_source"] is None
        assert row["language_updated_at"] is None
        assert row["language_version"] == 0


@pytest.mark.parametrize("language", ["en", "te", "hi"])
@pytest.mark.parametrize("source", ["explicit", "automatic"])
def test_valid_language_state(
    language_table,
    language,
    source,
):

    engine, table = language_table

    with engine.begin() as connection:

        connection.execute(
            insert(table).values(
                preferred_language=language,
                language_source=source,
                language_updated_at=datetime.now(
                    timezone.utc
                ).isoformat(),
                language_version=1,
            )
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"preferred_language": "fr"},
        {"preferred_language": ""},
        {"preferred_language": "EN"},
        {"preferred_language": None},
        {"language_source": None},
        {"language_source": "conversation"},
        {"language_source": "unknown"},
        {"language_updated_at": None},
        {"language_version": 0},
        {"language_version": -1},
        {"language_version": None},
    ],
)
def test_invalid_language_state(
    language_table,
    changes,
):

    engine, table = language_table

    values = {
        "preferred_language": "en",
        "language_source": "explicit",
        "language_updated_at": "2026-12-15T10:00:00+00:00",
        "language_version": 1,
    }

    values.update(changes)

    with pytest.raises(IntegrityError):

        with engine.begin() as connection:

            connection.execute(
                insert(table).values(**values)
            )


@pytest.mark.parametrize(
    "changes",
    [
        {"preferred_language": "en"},
        {"language_source": "explicit"},
        {"language_updated_at": "2026-12-15"},
        {"language_version": 1},
    ],
)
def test_incomplete_initial_state(
    language_table,
    changes,
):

    engine, table = language_table

    with pytest.raises(IntegrityError):

        with engine.begin() as connection:

            connection.execute(
                insert(table).values(**changes)
            )


@pytest.mark.parametrize("language", ["en", "te", "hi"])
def test_valid_language_request(language):

    request = ConversationLanguageUpdateRequest(
        language=language,
        expected_version=0,
    )

    assert request.language == language
    assert request.expected_version == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"language": "fr"},
        {"language": "EN"},
        {"language": ""},
        {"language": None},
        {"language": True},
        {"expected_version": -1},
        {"expected_version": True},
        {"expected_version": "0"},
        {"expected_version": 0.0},
        {"expected_version": 2147483647},
        {"language_source": "automatic"},
        {"language_updated_at": "2026-12-15"},
        {"language_version": 99},
        {"organization_id": "forged"},
        {"conversation_language": "hi"},
    ],
)
def test_invalid_language_request(changes):

    values = {
        "language": "en",
        "expected_version": 0,
    }

    values.update(changes)

    with pytest.raises(ValidationError):

        ConversationLanguageUpdateRequest(**values)


@pytest.mark.parametrize(
    "missing",
    ["language", "expected_version"],
)
def test_required_language_request_fields(missing):

    values = {
        "language": "en",
        "expected_version": 0,
    }

    values.pop(missing)

    with pytest.raises(ValidationError):

        ConversationLanguageUpdateRequest(**values)
