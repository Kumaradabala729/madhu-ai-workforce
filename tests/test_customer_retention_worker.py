from datetime import datetime, timezone
from unittest.mock import MagicMock, Mock

import pytest

from app.workers import customer_retention_worker as worker


@pytest.fixture
def context(monkeypatch):

    db = MagicMock()

    factory = MagicMock()

    factory.return_value.__enter__.return_value = db

    result = worker.CustomerRetentionResult(
        deleted_sessions=3,
        cutoff=datetime.now(timezone.utc),
    )

    cleanup = Mock(return_value=result)

    monkeypatch.setattr(
        worker,
        "cleanup_expired_customer_sessions",
        cleanup,
    )

    monkeypatch.setattr(
        worker,
        "cleanup_expired_rate_limits",
        Mock(return_value=2),
    )

    return db, factory, result, cleanup


def test_successful_transaction(context):

    db, factory, result, cleanup = context

    outcome = worker.run_retention_cycle(
        session_factory=factory,
    )

    assert outcome.deleted_sessions == result.deleted_sessions
    assert outcome.cutoff == result.cutoff
    assert outcome.deleted_counters == 2

    cleanup.assert_called_once_with(db)

    db.begin.assert_called_once()

    db.begin.return_value.__exit__.assert_called_once_with(
        None, None, None,
    )

    factory.return_value.__exit__.assert_called_once()


def test_failed_transaction(context):

    db, factory, _, cleanup = context

    error = RuntimeError("Private database information")

    cleanup.side_effect = error

    with pytest.raises(RuntimeError):

        worker.run_retention_cycle(
            session_factory=factory,
        )

    assert (
        db.begin.return_value.__exit__.call_args.args[1]
        is error
    )

    factory.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize(
    "count",
    [-1, 101, True, None, "3"],
)
def test_invalid_cleanup_result(context, count):

    db, factory, result, cleanup = context

    cleanup.return_value = worker.CustomerRetentionResult(
        deleted_sessions=count,
        cutoff=result.cutoff,
    )

    with pytest.raises(RuntimeError):

        worker.run_retention_cycle(
            session_factory=factory,
        )

    assert (
        db.begin.return_value.__exit__.call_args.args[0]
        is RuntimeError
    )


def test_disabled_worker_does_not_access_database(context):

    _, factory, _, cleanup = context

    stop = MagicMock()

    worker.run_retention_worker(
        stop_event=stop,
        session_factory=factory,
    )

    factory.assert_not_called()
    cleanup.assert_not_called()


def test_worker_success_interval(context):

    _, factory, _, cleanup = context

    stop = MagicMock()

    stop.is_set.return_value = False
    stop.wait.return_value = True

    worker.run_retention_worker(
        stop_event=stop,
        enabled=True,
        session_factory=factory,
    )

    cleanup.assert_called_once()
    stop.wait.assert_called_once_with(900)


def test_worker_failure_retry(context, caplog):

    _, factory, _, cleanup = context

    cleanup.side_effect = RuntimeError(
        "private-credential-value"
    )

    stop = MagicMock()

    stop.is_set.return_value = False
    stop.wait.return_value = True

    worker.run_retention_worker(
        stop_event=stop,
        enabled=True,
        session_factory=factory,
    )

    stop.wait.assert_called_once_with(60)

    assert "private-credential-value" not in caplog.text
    assert "Customer retention cycle failed" in caplog.text


def test_worker_already_stopped(context):

    _, factory, _, cleanup = context

    stop = MagicMock()

    stop.is_set.return_value = True

    worker.run_retention_worker(
        stop_event=stop,
        enabled=True,
        session_factory=factory,
    )

    factory.assert_not_called()
    cleanup.assert_not_called()


@pytest.mark.parametrize(
    "value",
    [0, -1, True, None, "900", 86401],
)
def test_invalid_interval(value):

    with pytest.raises(ValueError):

        worker.run_retention_worker(
            stop_event=MagicMock(),
            interval_seconds=value,
        )


@pytest.mark.parametrize(
    "value",
    [1, None, "true"],
)
def test_invalid_enabled_state(value):

    with pytest.raises(ValueError):

        worker.run_retention_worker(
            stop_event=MagicMock(),
            enabled=value,
        )



def test_counter_cleanup_connected(context):

    db, factory, result, _ = context

    outcome = worker.run_retention_cycle(
        session_factory=factory,
    )

    assert outcome.deleted_sessions == result.deleted_sessions
    assert outcome.cutoff == result.cutoff
    assert outcome.deleted_counters == 2

    worker.cleanup_expired_rate_limits.assert_called_once_with(db)


def test_counter_cleanup_failure_rolls_back(context):

    db, factory, _, _ = context

    worker.cleanup_expired_rate_limits.side_effect = RuntimeError(
        "Counter cleanup failed"
    )

    with pytest.raises(RuntimeError):

        worker.run_retention_cycle(
            session_factory=factory,
        )

    assert (
        db.begin.return_value.__exit__.call_args.args[0]
        is RuntimeError
    )


@pytest.mark.parametrize(
    "count",
    [-1, 101, True, None, "2"],
)
def test_invalid_counter_cleanup_result(context, count):

    db, factory, _, _ = context

    worker.cleanup_expired_rate_limits.return_value = count

    with pytest.raises(RuntimeError):

        worker.run_retention_cycle(
            session_factory=factory,
        )

    assert (
        db.begin.return_value.__exit__.call_args.args[0]
        is RuntimeError
    )
