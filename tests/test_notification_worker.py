
from threading import Event
from unittest.mock import MagicMock, patch

import pytest
import json
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from app.workers.notification_worker import (
    configure_worker_logging,
    run_reminder_worker,
    write_worker_heartbeat,
)


SUCCESS_RESULT = {
    "checked_count": 3,
    "created_count": 2,
    "upcoming_count": 2,
    "overdue_count": 1,
}


class StopAfterFirstWait(Event):
    def __init__(self):
        super().__init__()
        self.wait_timeout = None

    def wait(self, timeout=None):
        self.wait_timeout = timeout
        self.set()
        return True


def test_worker_runs_immediately_and_closes_database_session():
    stop_event = StopAfterFirstWait()
    db = MagicMock()
    session_factory = MagicMock(return_value=db)

    with patch(
        "app.workers.notification_worker.generate_follow_up_reminders",
        return_value=SUCCESS_RESULT,
    ) as generate:
        run_reminder_worker(
            stop_event=stop_event,
            interval_seconds=60,
            session_factory=session_factory,
        )

    session_factory.assert_called_once()
    generate.assert_called_once_with(db)
    db.close.assert_called_once()


def test_worker_continues_after_generation_failure():
    stop_event = StopAfterFirstWait()
    db = MagicMock()
    session_factory = MagicMock(return_value=db)

    with patch(
        "app.workers.notification_worker.generate_follow_up_reminders",
        side_effect=RuntimeError("Database unavailable"),
    ) as generate:
        run_reminder_worker(
            stop_event=stop_event,
            interval_seconds=60,
            session_factory=session_factory,
        )

    generate.assert_called_once_with(db)
    db.close.assert_called_once()


def test_worker_rejects_non_positive_interval():
    with pytest.raises(ValueError, match="positive"):
        run_reminder_worker(
            stop_event=Event(),
            interval_seconds=0,
        )
def test_worker_uses_normal_interval_after_success():
    stop_event = StopAfterFirstWait()
    db = MagicMock()

    with patch(
        "app.workers.notification_worker.generate_follow_up_reminders",
        return_value=SUCCESS_RESULT,
    ):
        run_reminder_worker(
            stop_event=stop_event,
            interval_seconds=300,
            retry_interval_seconds=60,
            session_factory=MagicMock(return_value=db),
        )

    assert stop_event.wait_timeout == 300


def test_worker_uses_retry_interval_after_failure():
    stop_event = StopAfterFirstWait()
    db = MagicMock()

    with patch(
        "app.workers.notification_worker.generate_follow_up_reminders",
        side_effect=RuntimeError("Database unavailable"),
    ):
        run_reminder_worker(
            stop_event=stop_event,
            interval_seconds=300,
            retry_interval_seconds=60,
            session_factory=MagicMock(return_value=db),
        )

    assert stop_event.wait_timeout == 60
    db.close.assert_called_once()


def test_worker_rejects_non_positive_retry_interval():
    with pytest.raises(ValueError, match="retry interval must be positive"):
        run_reminder_worker(
            stop_event=Event(),
            interval_seconds=300,
            retry_interval_seconds=0,
        )

def test_worker_uses_configured_interval_when_not_provided():
    stop_event = StopAfterFirstWait()
    db = MagicMock()

    with (
        patch(
            "app.workers.notification_worker.settings"
        ) as mock_settings,
        patch(
            "app.workers.notification_worker.SessionLocal",
            return_value=db,
        ),
        patch(
            "app.workers.notification_worker.generate_follow_up_reminders",
            return_value=SUCCESS_RESULT,
        ) as generate,
    ):
        mock_settings.notification_worker_interval_seconds = 45
        mock_settings.notification_worker_retry_interval_seconds = 60

        run_reminder_worker(
            stop_event=stop_event,
        )

    generate.assert_called_once_with(db)
    db.close.assert_called_once()


def test_worker_does_not_create_session_if_already_stopped():
    stop_event = Event()
    stop_event.set()

    session_factory = MagicMock()

    run_reminder_worker(
        stop_event=stop_event,
        interval_seconds=60,
        session_factory=session_factory,
    )

    session_factory.assert_not_called()


def test_worker_closes_session_when_generation_raises():
    stop_event = StopAfterFirstWait()
    db = MagicMock()
    session_factory = MagicMock(return_value=db)

    with patch(
        "app.workers.notification_worker.generate_follow_up_reminders",
        side_effect=Exception("Unexpected failure"),
    ):
        run_reminder_worker(
            stop_event=stop_event,
            interval_seconds=60,
            session_factory=session_factory,
        )

    db.close.assert_called_once()

def test_heartbeat_writes_success_result(tmp_path):
    heartbeat_path = tmp_path / "worker.heartbeat"
    fixed_time = datetime(
        2026, 12, 3, 12, 0, tzinfo=timezone.utc
    )

    write_worker_heartbeat(
        heartbeat_path,
        status="success",
        result=SUCCESS_RESULT,
        now=fixed_time,
    )

    heartbeat = json.loads(
        heartbeat_path.read_text(encoding="utf-8")
    )

    assert heartbeat["status"] == "success"
    assert heartbeat["last_cycle_at"] == fixed_time.isoformat()
    assert heartbeat["checked_count"] == 3
    assert heartbeat["created_count"] == 2
    assert heartbeat["upcoming_count"] == 2
    assert heartbeat["overdue_count"] == 1


def test_heartbeat_writes_error_status(tmp_path):
    heartbeat_path = tmp_path / "worker.heartbeat"

    write_worker_heartbeat(
        heartbeat_path,
        status="error",
    )

    heartbeat = json.loads(
        heartbeat_path.read_text(encoding="utf-8")
    )

    assert heartbeat["status"] == "error"
    assert heartbeat["checked_count"] is None
    assert heartbeat["created_count"] is None


def test_heartbeat_replaces_previous_file_atomically(tmp_path):
    heartbeat_path = tmp_path / "worker.heartbeat"

    write_worker_heartbeat(
        heartbeat_path,
        status="success",
        result=SUCCESS_RESULT,
    )

    write_worker_heartbeat(
        heartbeat_path,
        status="error",
    )

    heartbeat = json.loads(
        heartbeat_path.read_text(encoding="utf-8")
    )

    assert heartbeat["status"] == "error"
    assert not Path(str(heartbeat_path) + ".tmp").exists()


def test_worker_writes_success_heartbeat(tmp_path):
    stop_event = StopAfterFirstWait()
    db = MagicMock()
    heartbeat_path = tmp_path / "worker.heartbeat"

    with patch(
        "app.workers.notification_worker.generate_follow_up_reminders",
        return_value=SUCCESS_RESULT,
    ):
        run_reminder_worker(
            stop_event=stop_event,
            interval_seconds=60,
            session_factory=MagicMock(return_value=db),
            heartbeat_path=heartbeat_path,
        )

    heartbeat = json.loads(
        heartbeat_path.read_text(encoding="utf-8")
    )

    assert heartbeat["status"] == "success"
    assert heartbeat["created_count"] == 2
    db.close.assert_called_once()


def test_worker_writes_error_heartbeat_after_failure(tmp_path):
    stop_event = StopAfterFirstWait()
    db = MagicMock()
    heartbeat_path = tmp_path / "worker.heartbeat"

    with patch(
        "app.workers.notification_worker.generate_follow_up_reminders",
        side_effect=RuntimeError("Database unavailable"),
    ):
        run_reminder_worker(
            stop_event=stop_event,
            interval_seconds=60,
            session_factory=MagicMock(return_value=db),
            heartbeat_path=heartbeat_path,
        )

    heartbeat = json.loads(
        heartbeat_path.read_text(encoding="utf-8")
    )

    assert heartbeat["status"] == "error"
    db.close.assert_called_once()


def test_configure_worker_logging_creates_rotating_log(tmp_path):
    log_path = tmp_path / "logs" / "notification_worker.log"

    with (
        patch(
            "app.workers.notification_worker.settings"
        ) as mock_settings,
        patch(
            "app.workers.notification_worker.logging.basicConfig"
        ) as basic_config,
    ):
        mock_settings.notification_worker_log_path = log_path

        configure_worker_logging()

        basic_config.assert_called_once()

        handlers = basic_config.call_args.kwargs["handlers"]

        file_handlers = [
            handler
            for handler in handlers
            if isinstance(handler, RotatingFileHandler)
        ]

        assert len(file_handlers) == 1

        file_handler = file_handlers[0]

        assert file_handler.maxBytes == 5 * 1024 * 1024
        assert file_handler.backupCount == 3
        assert log_path.exists()

        for handler in handlers:
            handler.close()
def test_heartbeat_preserves_last_success_after_failure(tmp_path):
    heartbeat_path = tmp_path / "worker.heartbeat"

    success_time = datetime(
        2026, 12, 4, 10, 0, tzinfo=timezone.utc
    )
    failure_time = datetime(
        2026, 12, 4, 10, 5, tzinfo=timezone.utc
    )

    write_worker_heartbeat(
        heartbeat_path,
        status="success",
        result=SUCCESS_RESULT,
        now=success_time,
    )

    write_worker_heartbeat(
        heartbeat_path,
        status="error",
        error="Database unavailable",
        now=failure_time,
    )

    heartbeat = json.loads(
        heartbeat_path.read_text(encoding="utf-8")
    )

    assert heartbeat["status"] == "error"
    assert heartbeat["last_success_at"] == success_time.isoformat()
    assert heartbeat["last_error"] == "Database unavailable"


def test_heartbeat_clears_previous_error_after_success(tmp_path):
    heartbeat_path = tmp_path / "worker.heartbeat"

    write_worker_heartbeat(
        heartbeat_path,
        status="error",
        error="Database unavailable",
    )

    success_time = datetime(
        2026, 12, 4, 11, 0, tzinfo=timezone.utc
    )

    write_worker_heartbeat(
        heartbeat_path,
        status="success",
        result=SUCCESS_RESULT,
        now=success_time,
    )

    heartbeat = json.loads(
        heartbeat_path.read_text(encoding="utf-8")
    )

    assert heartbeat["status"] == "success"
    assert heartbeat["last_success_at"] == success_time.isoformat()
    assert heartbeat["last_error"] is None