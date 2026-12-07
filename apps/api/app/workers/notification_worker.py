
import json
import logging
import signal
import threading

from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable, Optional

from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import SessionLocal
from app.services.notification_service import (
    generate_follow_up_reminders,
)
from app.workers.worker_lock import (
    WorkerAlreadyRunningError,
    acquire_worker_lock,
)

logger = logging.getLogger(__name__)


def write_worker_heartbeat(
    path: Path,
    *,
    status: str,
    result: Optional[dict] = None,
    error: Optional[str] = None,
    now: Optional[datetime] = None,
) -> None:
    """Atomically write worker status while preserving execution history."""

    timestamp = now or datetime.now(timezone.utc)

    previous = {}

    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(previous, dict):
                previous = {}
        except (OSError, json.JSONDecodeError):
            previous = {}

    last_success_at = previous.get("last_success_at")
    last_error = previous.get("last_error")

    consecutive_failures = previous.get("consecutive_failures", 0)

    if (
        type(consecutive_failures) is not int
        or consecutive_failures < 0
    ):
        consecutive_failures = 0

    if status == "success":
        last_success_at = timestamp.isoformat()
        last_error = None
        consecutive_failures = 0

    elif status == "error":
        last_error = error or "Reminder generation failed"
        consecutive_failures += 1

    heartbeat = {
        "last_cycle_at": timestamp.isoformat(),
        "last_success_at": last_success_at,
        "last_error": last_error,
        "consecutive_failures": consecutive_failures,
        "status": status,
        "checked_count": None,
        "created_count": None,
        "upcoming_count": None,
        "overdue_count": None,
    }

    if result is not None:
        heartbeat.update({
            "checked_count": result["checked_count"],
            "created_count": result["created_count"],
            "upcoming_count": result["upcoming_count"],
            "overdue_count": result["overdue_count"],
        })

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_name(path.name + ".tmp")

    temporary_path.write_text(
        json.dumps(heartbeat, indent=2),
        encoding="utf-8",
    )

    temporary_path.replace(path)


def configure_worker_logging() -> None:
    """Configure console and rotating file logging."""
    log_path = settings.notification_worker_log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s - %(message)s"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logging.basicConfig(
        level=logging.INFO,
        handlers=[console_handler, file_handler],
        force=True,
    )



def run_reminder_worker(
    *,
    stop_event: threading.Event,
    interval_seconds: Optional[int] = None,
    retry_interval_seconds: Optional[int] = None,
    session_factory: Optional[Callable[[], Session]] = None,
    heartbeat_path: Optional[Path] = None,
) -> None:
    """
    Run reminder generation periodically.

    The first execution happens immediately. Successful cycles
    use the normal interval, while failed cycles use the retry
    interval. Each cycle gets its own database session.
    """
    interval = (
        interval_seconds
        if interval_seconds is not None
        else settings.notification_worker_interval_seconds
    )

    retry_interval = (
        retry_interval_seconds
        if retry_interval_seconds is not None
        else settings.notification_worker_retry_interval_seconds
    )

    if interval <= 0:
        raise ValueError("Worker interval must be positive")

    if retry_interval <= 0:
        raise ValueError("Worker retry interval must be positive")

    if session_factory is None:
        session_factory = SessionLocal

    if heartbeat_path is None:
        heartbeat_path = settings.notification_worker_heartbeat_path

    logger.info(
        "Notification worker started. "
        "Interval: %s seconds, retry interval: %s seconds",
        interval,
        retry_interval,
    )

    while not stop_event.is_set():
        db = None
        next_interval = interval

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

            try:
                write_worker_heartbeat(
                    heartbeat_path,
                    status="success",
                    result=result,
                )
            except Exception:
                logger.exception("Failed to write worker heartbeat")

        except Exception as exc:
            next_interval = retry_interval

            logger.exception(
                "Reminder generation failed. "
                "Retrying in %s seconds.",
                retry_interval,
            )

            try:
                write_worker_heartbeat(
                    heartbeat_path,
                    status="error",
                    error=str(exc),
                )
            except Exception:
                logger.exception("Failed to write error heartbeat")

        finally:
            if db is not None:
                try:
                    db.close()
                except Exception:
                    logger.exception(
                        "Failed to close notification worker database session"
                    )

        if stop_event.wait(next_interval):
            break

    logger.info("Notification worker stopped.")



def main() -> None:
    """Start the worker as a standalone, single-instance process."""
    stop_event = threading.Event()

    def request_shutdown(signum, frame):
        logger.info("Shutdown signal received: %s", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)

    try:
        with acquire_worker_lock(
            settings.notification_worker_lock_path
        ):
            configure_worker_logging()

            logger.info(
                "Worker process lock acquired: %s",
                settings.notification_worker_lock_path,
            )

            try:
                run_reminder_worker(
                    stop_event=stop_event,
                    retry_interval_seconds=(
                        settings.notification_worker_retry_interval_seconds
                    ),
                )
            finally:
                logger.info("Releasing worker process lock")

    except WorkerAlreadyRunningError as exc:
        raise SystemExit(
            f"Notification worker startup rejected: {exc}"
        ) from exc


if __name__ == "__main__":
    main()
