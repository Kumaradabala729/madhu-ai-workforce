from unittest.mock import Mock

import pytest

from app.workers import notification_worker
from app.workers.worker_lock import (
    acquire_worker_lock,
)


@pytest.fixture
def startup_environment(monkeypatch, tmp_path):
    lock_path = tmp_path / "notification_worker.lock"

    monkeypatch.setattr(
        notification_worker.settings,
        "notification_worker_lock_path",
        lock_path,
    )

    configure_logging = Mock()
    run_worker = Mock()
    register_signal = Mock()

    monkeypatch.setattr(
        notification_worker,
        "configure_worker_logging",
        configure_logging,
    )

    monkeypatch.setattr(
        notification_worker,
        "run_reminder_worker",
        run_worker,
    )

    monkeypatch.setattr(
        notification_worker.signal,
        "signal",
        register_signal,
    )

    return lock_path, configure_logging, run_worker, register_signal


def test_worker_main_starts_with_process_lock(startup_environment):
    lock_path, configure_logging, run_worker, _ = (
        startup_environment
    )

    notification_worker.main()

    assert lock_path.exists()
    configure_logging.assert_called_once()
    run_worker.assert_called_once()

    kwargs = run_worker.call_args.kwargs

    assert not kwargs["stop_event"].is_set()

    assert kwargs["retry_interval_seconds"] == (
        notification_worker.settings
        .notification_worker_retry_interval_seconds
    )


def test_worker_main_rejects_duplicate_process(startup_environment):
    lock_path, configure_logging, run_worker, _ = (
        startup_environment
    )

    with acquire_worker_lock(lock_path):
        with pytest.raises(
            SystemExit,
            match="Notification worker startup rejected",
        ):
            notification_worker.main()

    configure_logging.assert_not_called()
    run_worker.assert_not_called()


def test_worker_main_releases_lock_after_shutdown(startup_environment):
    lock_path, _, run_worker, _ = startup_environment

    notification_worker.main()

    run_worker.assert_called_once()

    with acquire_worker_lock(lock_path):
        assert lock_path.exists()


def test_worker_main_releases_lock_after_failure(startup_environment):
    lock_path, _, run_worker, _ = startup_environment

    run_worker.side_effect = RuntimeError(
        "Unexpected worker failure"
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected worker failure",
    ):
        notification_worker.main()

    with acquire_worker_lock(lock_path):
        assert lock_path.exists()


def test_worker_main_releases_lock_after_logging_failure(
    startup_environment,
):
    lock_path, configure_logging, run_worker, _ = (
        startup_environment
    )

    configure_logging.side_effect = RuntimeError(
        "Logging configuration failed"
    )

    with pytest.raises(
        RuntimeError,
        match="Logging configuration failed",
    ):
        notification_worker.main()

    run_worker.assert_not_called()

    with acquire_worker_lock(lock_path):
        assert lock_path.exists()


def test_worker_main_registers_shutdown_signals(startup_environment):
    _, _, run_worker, register_signal = startup_environment

    notification_worker.main()

    assert register_signal.call_count == 2

    handlers = {
        call.args[0]: call.args[1]
        for call in register_signal.call_args_list
    }

    assert notification_worker.signal.SIGINT in handlers
    assert notification_worker.signal.SIGTERM in handlers

    stop_event = run_worker.call_args.kwargs["stop_event"]

    handlers[notification_worker.signal.SIGINT](
        notification_worker.signal.SIGINT,
        None,
    )

    assert stop_event.is_set()