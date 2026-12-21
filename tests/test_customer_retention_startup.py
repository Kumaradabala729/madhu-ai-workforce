import json

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from app.workers import customer_retention_worker as worker

from app.workers.customer_retention_heartbeat import (
    write_retention_heartbeat,
)


def test_success_heartbeat(tmp_path):

    path = tmp_path / "retention.heartbeat"

    write_retention_heartbeat(
        path,
        status="success",
        deleted_sessions=3,
    )

    payload = json.loads(path.read_text())

    assert payload["status"] == "success"
    assert payload["deleted_sessions"] == 3
    assert payload["consecutive_failures"] == 0
    assert payload["last_error"] is None
    assert payload["last_success_at"] is not None

    assert len(list(tmp_path.iterdir())) == 1


def test_failure_preserves_success(tmp_path):

    path = tmp_path / "retention.heartbeat"

    write_retention_heartbeat(
        path,
        status="success",
        deleted_sessions=1,
    )

    original = json.loads(path.read_text())

    for _ in range(2):

        write_retention_heartbeat(
            path,
            status="error",
        )

    payload = json.loads(path.read_text())

    assert payload["consecutive_failures"] == 2
    assert payload["deleted_sessions"] is None

    assert (
        payload["last_success_at"]
        == original["last_success_at"]
    )


def test_success_resets_failures(tmp_path):

    path = tmp_path / "retention.heartbeat"

    write_retention_heartbeat(path, status="error")

    write_retention_heartbeat(
        path,
        status="success",
        deleted_sessions=0,
    )

    payload = json.loads(path.read_text())

    assert payload["consecutive_failures"] == 0
    assert payload["last_error"] is None


def test_corrupted_heartbeat_recovered(tmp_path):

    path = tmp_path / "retention.heartbeat"

    path.write_text("invalid json")

    write_retention_heartbeat(
        path,
        status="success",
        deleted_sessions=0,
    )

    assert json.loads(path.read_text())["status"] == "success"


def test_previous_sensitive_fields_not_preserved(tmp_path):

    path = tmp_path / "retention.heartbeat"

    path.write_text(json.dumps({
        "last_success_at": "private-token",
        "last_error": "private-password",
        "unknown": "private-audio",
    }))

    write_retention_heartbeat(path, status="error")

    assert "private-" not in path.read_text()


@pytest.mark.parametrize(
    "status,count",
    [
        ("invalid", None),
        ("success", None),
        ("success", True),
        ("success", -1),
        ("success", 101),
        ("error", 0),
    ],
)
def test_invalid_heartbeat(tmp_path, status, count):

    path = tmp_path / "retention.heartbeat"

    with pytest.raises(ValueError):

        write_retention_heartbeat(
            path,
            status=status,
            deleted_sessions=count,
        )

    assert not path.exists()


@pytest.fixture
def startup(monkeypatch, tmp_path):

    configuration = SimpleNamespace(
        customer_retention_worker_enabled=True,
        customer_retention_worker_interval_seconds=900,
        customer_retention_worker_retry_interval_seconds=60,
        customer_retention_worker_lock_path=tmp_path / "lock",
        customer_retention_worker_heartbeat_path=(
            tmp_path / "heartbeat"
        ),
    )

    lock = MagicMock()
    run = Mock()
    logging = Mock()
    signals = Mock()

    monkeypatch.setattr(worker, "settings", configuration)
    monkeypatch.setattr(worker, "acquire_worker_lock", lock)
    monkeypatch.setattr(worker, "run_retention_worker", run)
    monkeypatch.setattr(worker, "configure_worker_logging", logging)
    monkeypatch.setattr(worker.signal, "signal", signals)

    return configuration, lock, run, logging, signals


def test_disabled_startup(startup):

    configuration, lock, run, logging, signals = startup

    configuration.customer_retention_worker_enabled = False

    worker.main()

    lock.assert_not_called()
    run.assert_not_called()
    logging.assert_not_called()
    signals.assert_not_called()


def test_enabled_startup(startup):

    configuration, lock, run, logging, signals = startup

    worker.main()

    lock.assert_called_once_with(
        configuration.customer_retention_worker_lock_path
    )

    logging.assert_called_once()
    run.assert_called_once()

    options = run.call_args.kwargs

    assert options["enabled"] is True
    assert options["interval_seconds"] == 900
    assert options["retry_interval_seconds"] == 60

    assert (
        options["heartbeat_path"]
        == configuration.customer_retention_worker_heartbeat_path
    )

    assert signals.call_count == 2

    lock.return_value.__exit__.assert_called_once()


def test_duplicate_worker_rejected(startup):

    _, lock, run, logging, _ = startup

    lock.side_effect = worker.WorkerAlreadyRunningError(
        "private-path"
    )

    with pytest.raises(SystemExit) as error:

        worker.main()

    assert "private-path" not in str(error.value)

    run.assert_not_called()
    logging.assert_not_called()


def test_startup_failure_sanitized(startup):

    _, lock, run, logging, _ = startup

    logging.side_effect = RuntimeError("private-credential")

    with pytest.raises(SystemExit) as error:

        worker.main()

    assert "private-credential" not in str(error.value)

    run.assert_not_called()

    lock.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("failed", [False, True])
def test_worker_heartbeat_integration(
    monkeypatch,
    tmp_path,
    failed,
):

    from datetime import datetime, timezone

    cycle = Mock(
        return_value=worker.CustomerRetentionResult(
            deleted_sessions=2,
            cutoff=datetime.now(timezone.utc),
        )
    )

    if failed:
        cycle.side_effect = RuntimeError("private-error")

    monkeypatch.setattr(worker, "run_retention_cycle", cycle)

    stop = MagicMock()
    stop.is_set.return_value = False
    stop.wait.return_value = True

    path = tmp_path / "heartbeat"

    worker.run_retention_worker(
        stop_event=stop,
        enabled=True,
        heartbeat_path=path,
    )

    payload = json.loads(path.read_text())

    assert payload["status"] == (
        "error" if failed else "success"
    )

    assert payload["deleted_sessions"] == (
        None if failed else 2
    )

    assert "private-error" not in path.read_text()
