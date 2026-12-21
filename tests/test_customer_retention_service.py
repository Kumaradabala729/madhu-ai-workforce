from datetime import datetime, timezone
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from sqlalchemy.dialects import postgresql

from app.services import customer_retention_service as service


@pytest.fixture
def context(monkeypatch):

    now = datetime(
        2026, 12, 17, 10, 0,
        tzinfo=timezone.utc,
    )

    monkeypatch.setattr(
        service,
        "_utc_now",
        lambda: now,
    )

    db = MagicMock()

    return db, now


def result(values):

    response = MagicMock()

    response.scalars.return_value.all.return_value = values

    return response


def sql(statement):

    return str(
        statement.compile(
            dialect=postgresql.dialect()
        )
    ).upper()


def test_empty_cleanup(context):

    db, now = context

    db.execute.return_value = result([])

    outcome = service.cleanup_expired_customer_sessions(db)

    assert outcome.deleted_sessions == 0
    assert outcome.cutoff == now - service.RETENTION_GRACE

    db.execute.assert_called_once()
    db.flush.assert_not_called()
    db.commit.assert_not_called()


def test_bounded_cleanup(context):

    db, now = context

    ids = [uuid4(), uuid4()]

    db.execute.side_effect = [
        result(ids),
        result(ids),
    ]

    outcome = service.cleanup_expired_customer_sessions(
        db,
        batch_size=2,
    )

    assert outcome.deleted_sessions == 2

    db.flush.assert_called_once()
    db.commit.assert_not_called()
    db.rollback.assert_not_called()


def test_cleanup_selection_protections(context):

    db, _ = context

    db.execute.return_value = result([])

    service.cleanup_expired_customer_sessions(
        db,
        batch_size=10,
    )

    statement = db.execute.call_args.args[0]

    compiled = sql(statement)

    assert "FOR UPDATE OF CUSTOMER_SESSIONS SKIP LOCKED" in compiled
    assert "LIMIT" in compiled
    assert "CUSTOMER_SESSIONS.EXPIRES_AT <=" in compiled
    assert "CUSTOMER_VOICE_OPERATIONS" in compiled
    assert "CUSTOMER_LANGUAGE_CONFIRMATIONS" in compiled
    assert "LEASE_EXPIRES_AT" in compiled
    assert "NOT (EXISTS" in compiled or "NOT EXISTS" in compiled


def test_cleanup_rechecks_eligibility(context):

    db, _ = context

    identifier = uuid4()

    db.execute.side_effect = [
        result([identifier]),
        result([identifier]),
    ]

    service.cleanup_expired_customer_sessions(db)

    statement = db.execute.call_args_list[1].args[0]

    compiled = sql(statement)

    assert "DELETE FROM CUSTOMER_SESSIONS" in compiled
    assert "CUSTOMER_SESSIONS.EXPIRES_AT <=" in compiled
    assert "CUSTOMER_VOICE_OPERATIONS" in compiled
    assert "CUSTOMER_LANGUAGE_CONFIRMATIONS" in compiled
    assert "RETURNING" in compiled


@pytest.mark.parametrize(
    "batch_size",
    [0, -1, 101, True, None, "10", 1.5],
)
def test_invalid_batch_size(context, batch_size):

    db, _ = context

    with pytest.raises(service.CustomerRetentionError):

        service.cleanup_expired_customer_sessions(
            db,
            batch_size=batch_size,
        )

    db.execute.assert_not_called()


@pytest.mark.parametrize(
    "variant",
    ["duplicate", "invalid_type", "oversized"],
)
def test_invalid_selected_ids(context, variant):

    db, _ = context

    identifier = uuid4()

    values = {
        "duplicate": [identifier, identifier],
        "invalid_type": ["invalid"],
        "oversized": [uuid4() for _ in range(3)],
    }[variant]

    db.execute.return_value = result(values)

    with pytest.raises(service.CustomerRetentionError):

        service.cleanup_expired_customer_sessions(
            db,
            batch_size=2,
        )

    db.execute.assert_called_once()
    db.commit.assert_not_called()


def test_unexpected_deleted_id(context):

    db, _ = context

    db.execute.side_effect = [
        result([uuid4()]),
        result([uuid4()]),
    ]

    with pytest.raises(service.CustomerRetentionError):

        service.cleanup_expired_customer_sessions(db)

    db.commit.assert_not_called()


def test_partial_deletion(context):

    db, _ = context

    identifiers = [uuid4(), uuid4()]

    db.execute.side_effect = [
        result(identifiers),
        result(identifiers[:1]),
    ]

    outcome = service.cleanup_expired_customer_sessions(db)

    assert outcome.deleted_sessions == 1


def test_database_failure_is_sanitized(context):

    db, _ = context

    db.execute.side_effect = RuntimeError(
        "private database details"
    )

    with pytest.raises(service.CustomerRetentionError) as error:

        service.cleanup_expired_customer_sessions(db)

    assert str(error.value) == (
        "Customer retention cleanup failed."
    )

    db.commit.assert_not_called()


def test_flush_failure_requires_caller_rollback(context):

    db, _ = context

    identifier = uuid4()

    db.execute.side_effect = [
        result([identifier]),
        result([identifier]),
    ]

    db.flush.side_effect = RuntimeError("flush failed")

    with pytest.raises(service.CustomerRetentionError):

        service.cleanup_expired_customer_sessions(db)

    db.commit.assert_not_called()
    db.rollback.assert_not_called()
