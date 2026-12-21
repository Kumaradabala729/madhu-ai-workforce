from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from sqlalchemy.dialects import postgresql

from app.services import customer_voice_rate_limit as service


@pytest.fixture
def context(monkeypatch):

    now = datetime(
        2026, 12, 17, 10, 0, 25,
        tzinfo=timezone.utc,
    )

    db = MagicMock()

    monkeypatch.setattr(
        service,
        "_database_now",
        lambda db: now,
    )

    return db, now, uuid4(), uuid4()


def result(value):

    response = MagicMock()

    response.scalar_one_or_none.return_value = value

    return response


def admit(context, **kwargs):

    db, _, organization_id, session_id = context

    return service.admit_customer_voice_request(
        db,
        organization_id=organization_id,
        session_id=session_id,
        **kwargs,
    )


def test_successful_admission(context):

    db, now, _, _ = context

    db.execute.side_effect = [
        result(10),
        result(3),
    ]

    admission = admit(context)

    assert admission.organization_count == 10
    assert admission.session_count == 3

    assert admission.window_start == (
        int(now.timestamp()) // 60
    ) * 60

    db.commit.assert_not_called()
    db.rollback.assert_not_called()


def test_atomic_upsert_and_scope_order(context):

    db, _, organization_id, session_id = context

    db.execute.side_effect = [
        result(1),
        result(1),
    ]

    admit(context)

    first = db.execute.call_args_list[0].args[0]
    second = db.execute.call_args_list[1].args[0]

    compiled = first.compile(
        dialect=postgresql.dialect()
    )

    sql = str(compiled).upper()

    assert "ON CONFLICT" in sql
    assert "DO UPDATE" in sql
    assert "WHERE" in sql
    assert "RETURNING" in sql

    assert compiled.params["scope"] == "organization"
    assert compiled.params["scope_id"] == organization_id

    params = second.compile(
        dialect=postgresql.dialect()
    ).params

    assert params["scope"] == "session"
    assert params["scope_id"] == session_id


def test_organization_limit_blocks_session(context):

    db, _, _, _ = context

    db.execute.return_value = result(None)

    with pytest.raises(service.CustomerRateLimitError) as error:

        admit(context)

    assert error.value.retry_after == 35

    db.execute.assert_called_once()
    db.commit.assert_not_called()


def test_session_limit_requires_rollback(context):

    db, _, _, _ = context

    db.execute.side_effect = [
        result(5),
        result(None),
    ]

    with pytest.raises(service.CustomerRateLimitError):

        admit(context)

    assert db.execute.call_count == 2

    db.commit.assert_not_called()


@pytest.mark.parametrize(
    "value",
    [0, -1, True, None, "6", 10001],
)
@pytest.mark.parametrize(
    "field",
    ["session_limit", "organization_limit"],
)
def test_invalid_limits(context, field, value):

    db, _, _, _ = context

    with pytest.raises(
        service.CustomerRateLimitPersistenceError
    ):

        admit(context, **{field: value})

    db.execute.assert_not_called()


@pytest.mark.parametrize(
    "count",
    [0, -1, True, "1", 31],
)
def test_invalid_database_count(context, count):

    db, _, _, _ = context

    db.execute.return_value = result(count)

    with pytest.raises(
        service.CustomerRateLimitPersistenceError
    ):

        admit(context)

    db.commit.assert_not_called()


def test_database_error_sanitized(context):

    db, _, _, _ = context

    db.execute.side_effect = RuntimeError(
        "private-database-credential"
    )

    with pytest.raises(
        service.CustomerRateLimitPersistenceError
    ) as error:

        admit(context)

    assert "private-" not in str(error.value)

    db.commit.assert_not_called()


def test_invalid_scope(context):

    db, _, _, session_id = context

    with pytest.raises(
        service.CustomerRateLimitPersistenceError
    ):

        service.admit_customer_voice_request(
            db,
            organization_id="invalid",
            session_id=session_id,
        )

    db.execute.assert_not_called()


def test_exact_limit_is_allowed(context):

    db, _, _, _ = context

    db.execute.side_effect = [
        result(30),
        result(6),
    ]

    admission = admit(context)

    assert admission.organization_count == 30
    assert admission.session_count == 6
