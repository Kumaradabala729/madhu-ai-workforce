
from datetime import datetime, timezone
from pathlib import Path

from app.services.notification_worker_health import get_worker_health


def get_worker_diagnostics(
    heartbeat_path: Path,
    log_path: Path,
    *,
    interval_seconds: int,
    stale_after_seconds: int,
) -> dict:
    """Return operational diagnostics for the notification worker."""

    if interval_seconds <= 0:
        raise ValueError("Worker interval must be positive")

    if stale_after_seconds <= 0:
        raise ValueError("Stale threshold must be positive")

    heartbeat_exists = heartbeat_path.is_file()

    health = get_worker_health(
        heartbeat_path,
        stale_after_seconds=stale_after_seconds,
    )

    log_exists = False
    log_size_bytes = None
    log_last_modified_at = None
    log_available = True

    try:
        log_stat = log_path.stat()
        log_exists = log_path.is_file()

        if log_exists:
            log_size_bytes = log_stat.st_size
            log_last_modified_at = datetime.fromtimestamp(
                log_stat.st_mtime,
                tz=timezone.utc,
            ).isoformat()

    except FileNotFoundError:
        pass
    except OSError:
        log_available = False

    return {
        "worker": {
            "interval_seconds": interval_seconds,
            "stale_after_seconds": stale_after_seconds,
        },
        "heartbeat": {
            "exists": heartbeat_exists,
            "health": health,
        },
        "log": {
            "available": log_available,
            "exists": log_exists,
            "size_bytes": log_size_bytes,
            "last_modified_at": log_last_modified_at,
        },
    }
