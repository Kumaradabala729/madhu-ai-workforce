
import logging
import signal
import threading
from typing import Callable, Optional

from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import SessionLocal
from app.services.notification_service import (
    generate_follow_up_reminders,
)


logger = logging.getLogger(__name__)


def run_reminder_worker(
    *,
    stop_event: threading.Event,
    interval_seconds: Optional[int] = None,
    session_factory: Optional[Callable[[], Session]] = None,
) -> None:
    """
    Run the reminder-generation service periodically.

    The first execution happens immediately. Each execution gets
    its own database session, which is always closed afterward.
    Individual failures are logged without terminating the worker.
    """

    interval = (
        interval_seconds
        if interval_seconds is not None
        else settings.notification_worker_interval_seconds
    )

    if interval <= 0:
        raise ValueError("Worker interval must be positive")
    if session_factory is None:
        session_factory = SessionLocal
    logger.info(
        "Notification worker started. Interval: %s seconds",
        interval,
    )

    while not stop_event.is_set():
        db = None

        try:
            db = session_factory()

            result = generate_follow_up_reminders(db)

            logger.info(
                "Reminder generation completed: "
                "checked=%s created=%s upcoming_candidates=%s "
                "overdue_candidates=%s",
                result["checked_count"],
                result["created_count"],
                result["upcoming_count"],
                result["overdue_count"],
            )

        except Exception:
            logger.exception(
                "Reminder generation failed. "
                "The worker will retry on its next cycle."
            )

        finally:
            if db is not None:
                try:
                    db.close()
                except Exception:
                    logger.exception(
                        "Failed to close notification worker database session"
                    )

        if stop_event.wait(interval):
            break

    logger.info("Notification worker stopped.")


def main() -> None:
    """Start the worker as a standalone process."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s %(levelname)s "
            "%(name)s - %(message)s"
        ),
    )

    stop_event = threading.Event()

    def request_shutdown(signum, frame):
        logger.info(
            "Shutdown signal received: %s",
            signum,
        )
        stop_event.set()

    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)

    run_reminder_worker(
        stop_event=stop_event,
    )


if __name__ == "__main__":
    main()
