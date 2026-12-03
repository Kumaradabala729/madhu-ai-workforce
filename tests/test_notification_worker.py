
from threading import Event
from unittest.mock import MagicMock, patch

import pytest

from app.workers.notification_worker import (
    run_reminder_worker,
)


SUCCESS_RESULT = {
    "checked_count": 3,
    "created_count": 2,
    "upcoming_count": 2,
    "overdue_count": 1,
}


class StopAfterFirstWait(Event):
    def wait(self, timeout=None):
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
