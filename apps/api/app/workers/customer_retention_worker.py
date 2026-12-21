"""Scheduled cleanup of expired customer access records."""

import logging
from dataclasses import replace
import threading
import signal

from pathlib import Path
from logging.handlers import RotatingFileHandler

from app.core.config import settings

from app.workers.worker_lock import (
    acquire_worker_lock,
    WorkerAlreadyRunningError,
)

from app.workers.customer_retention_heartbeat import (
    write_retention_heartbeat,
)

from typing import Callable, Optional

from app.db.session import SessionLocal

from app.services.customer_retention_service import (
    CustomerRetentionResult,
    cleanup_expired_customer_sessions,
)


from app.services.customer_rate_limit_retention import (
    cleanup_expired_rate_limits,
)


logger = logging.getLogger(__name__)

DEFAULT_INTERVAL = 900
DEFAULT_RETRY_INTERVAL = 60


def _validate_interval(value: int) -> None:

    if type(value) is not int or not 1 <= value <= 86400:

        raise ValueError("Invalid retention worker interval")


def run_retention_cycle(
    *,
    session_factory: Optional[Callable] = None,
) -> CustomerRetentionResult:

    """Run one bounded cleanup transaction."""

    factory = (
        SessionLocal
        if session_factory is None
        else session_factory
    )

    if not callable(factory):
        raise ValueError("Invalid retention session factory")

    with factory() as db:

        with db.begin():

            result = cleanup_expired_customer_sessions(db)

            if (
                type(result) is not CustomerRetentionResult
                or type(result.deleted_sessions) is not int
                or not 0 <= result.deleted_sessions <= 100
            ):

                raise RuntimeError("Invalid retention result")

            deleted_counters = cleanup_expired_rate_limits(db)

            if (
                type(deleted_counters) is not int
                or not 0 <= deleted_counters <= 100
            ):

                raise RuntimeError("Invalid counter retention result")


        return replace(
            result,
            deleted_counters=deleted_counters,
        )


def run_retention_worker(
    *,
    stop_event: threading.Event,
    enabled: bool = False,
    interval_seconds: int = DEFAULT_INTERVAL,
    retry_interval_seconds: int = DEFAULT_RETRY_INTERVAL,
    session_factory: Optional[Callable] = None,
    heartbeat_path: Optional[Path] = None,
) -> None:

    """Execute bounded cleanup cycles until shutdown."""

    if type(enabled) is not bool:
        raise ValueError("Invalid retention worker state")

    _validate_interval(interval_seconds)
    _validate_interval(retry_interval_seconds)

    if not enabled:

        logger.info("Customer retention worker disabled.")
        return

    logger.info("Customer retention worker started.")

    while not stop_event.is_set():

        next_interval = interval_seconds
        status = "error"
        deleted_sessions = None
        deleted_counters = None

        try:

            result = run_retention_cycle(
                session_factory=session_factory,
            )

            status = "success"
            deleted_sessions = result.deleted_sessions
            deleted_counters = result.deleted_counters

            logger.info(
                "Customer retention completed: "
                "deleted_sessions=%s deleted_counters=%s",
                result.deleted_sessions,
                result.deleted_counters,
            )

        except Exception:

            status = "error"
            deleted_sessions = None
            deleted_counters = None
            next_interval = retry_interval_seconds

            logger.error(
                "Customer retention cycle failed. "
                "Retrying in %s seconds.",
                retry_interval_seconds,
            )

        if heartbeat_path is not None:

            try:

                write_retention_heartbeat(
                    heartbeat_path,
                    status=status,
                    deleted_sessions=deleted_sessions,
                    deleted_counters=deleted_counters,
                )

            except Exception:

                logger.error(
                    "Customer retention heartbeat failed."
                )

        if stop_event.wait(next_interval):
            break

    logger.info("Customer retention worker stopped.")


def configure_worker_logging() -> None:

    path = settings.customer_retention_worker_log_path

    path.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s - %(message)s"
    )

    console = logging.StreamHandler()
    console.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        path,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )

    file_handler.setFormatter(formatter)

    logging.basicConfig(
        level=logging.INFO,
        handlers=[console, file_handler],
        force=True,
    )


def main() -> None:

    if settings.customer_retention_worker_enabled is not True:

        logger.warning("Customer retention worker disabled.")
        return

    stop_event = threading.Event()

    def request_shutdown(signum, frame):

        stop_event.set()

    signal.signal(signal.SIGINT, request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)

    try:

        with acquire_worker_lock(
            settings.customer_retention_worker_lock_path
        ):

            configure_worker_logging()

            run_retention_worker(
                stop_event=stop_event,
                enabled=True,
                interval_seconds=(
                    settings.customer_retention_worker_interval_seconds
                ),
                retry_interval_seconds=(
                    settings.customer_retention_worker_retry_interval_seconds
                ),
                heartbeat_path=(
                    settings.customer_retention_worker_heartbeat_path
                ),
            )

    except WorkerAlreadyRunningError:

        raise SystemExit(
            "Customer retention worker already running."
        ) from None

    except Exception:

        raise SystemExit(
            "Customer retention worker startup failed."
        ) from None


if __name__ == "__main__":

    main()
