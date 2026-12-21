from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from sqlalchemy.dialects import postgresql

from app.services import customer_rate_limit_retention as service


def rows(values):

    result = MagicMock()
    result.all.return_value = values

    return result


@pytest.fixture
def context():

    db = MagicMock()

    clock = MagicMock()

    clock.scalar_one.return_value = datetime.now(
        timezone.utc
    )

    key = ("session", uuid4(), 60)

    return db, clock, key


def test_empty_cleanup(context):

    db, clock, _ = context

    db.execute.side_effect = [
        clock,
        rows([]),
    ]

    assert service.cleanup_expired_rate_limits(db) == 0

    db.flush.assert_not_called()
    db.commit.assert_not_called()


def test_bounded_cleanup(context):

    db, clock, key = context

    db.execute.side_effect = [
        clock,
        rows([key]),
        rows([key]),
    ]

    assert service.cleanup_expired_rate_limits(db) == 1

    db.flush.assert_called_once()
    db.commit.assert_not_called()
    db.rollback.assert_not_called()


def test_cleanup_sql_safety(context):

    db, clock, key = context

    db.execute.side_effect = [
        clock,
        rows([key]),
        rows([key]),
    ]

    service.cleanup_expired_rate_limits(
        db,
        batch_size=10,
    )

    selection = db.execute.call_args_list[1].args[0]

    sql = str(
        selection.compile(
            dialect=postgresql.dialect()
        )
    ).upper()

    assert "FOR UPDATE" in sql
    assert "SKIP LOCKED" in sql
    assert "EXPIRES_AT" in sql
    assert "LIMIT" in sql

    deletion = db.execute.call_args_list[2].args[0]

    sql = str(
        deletion.compile(
            dialect=postgresql.dialect()
        )
    ).upper()

    assert "DELETE FROM" in sql
    assert "EXPIRES_AT" in sql
    assert "RETURNING" in sql


@pytest.mark.parametrize(
    "size",
    [0, -1, True, None, "100", 101],
)
def test_invalid_batch_size(context, size):

    db, _, _ = context

    with pytest.raises(service.CustomerRetentionError):

        service.cleanup_expired_rate_limits(
            db,
            batch_size=size,
        )

    db.execute.assert_not_called()


def test_duplicate_selected_keys_rejected(context):

    db, clock, key = context

    db.execute.side_effect = [
        clock,
        rows([key, key]),
    ]

    with pytest.raises(service.CustomerRetentionError):

        service.cleanup_expired_rate_limits(db)

    assert db.execute.call_count == 2


def test_unexpected_deleted_key_rejected(context):

    db, clock, key = context

    db.execute.side_effect = [
        clock,
        rows([key]),
        rows([("session", uuid4(), 60)]),
    ]

    with pytest.raises(service.CustomerRetentionError):

        service.cleanup_expired_rate_limits(db)

    db.flush.assert_not_called()


def test_database_error_sanitized(context):

    db, _, _ = context

    db.execute.side_effect = RuntimeError(
        "private-database-information"
    )

    with pytest.raises(service.CustomerRetentionError) as error:

        service.cleanup_expired_rate_limits(db)

    assert "private-" not in str(error.value)


def test_expiry_recheck_can_skip_deletion(context):

    db, clock, key = context

    db.execute.side_effect = [
        clock,
        rows([key]),
        rows([]),
    ]

    assert service.cleanup_expired_rate_limits(db) == 0


def test_mixed_voice_and_confirmation_batch(context):
    db, clock, _ = context
    identity = uuid4()
    keys = [
        (scope, identity, 60)
        for scope in ("organization", "session", "confirm_org", "confirm_session")
    ]
    db.execute.side_effect = [clock, rows(keys), rows(list(reversed(keys)))]

    assert service.cleanup_expired_rate_limits(db, batch_size=4) == 4
    db.flush.assert_called_once_with()
    db.commit.assert_not_called()
    db.rollback.assert_not_called()


@pytest.mark.parametrize("scope", ["confirm", "confirm_user", "SESSION", None, 1])
def test_invalid_scope_aborts_entire_batch(context, scope):
    db, clock, key = context
    db.execute.side_effect = [clock, rows([key, (scope, uuid4(), 60)])]
    with pytest.raises(service.CustomerRetentionError):
        service.cleanup_expired_rate_limits(db)
    assert db.execute.call_count == 2
    db.flush.assert_not_called()


def test_oversized_mixed_selection_rejected_before_delete(context):
    db, clock, key = context
    db.execute.side_effect = [clock, rows([key, ("confirm_session", uuid4(), 60)])]
    with pytest.raises(service.CustomerRetentionError):
        service.cleanup_expired_rate_limits(db, batch_size=1)
    assert db.execute.call_count == 2
    db.flush.assert_not_called()
