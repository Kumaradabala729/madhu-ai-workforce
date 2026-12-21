"""Sanitized local notification worker diagnostics."""

import json

from app.core.config import settings

from app.services.notification_worker_diagnostics import (
    get_worker_diagnostics,
)


ALLOWED_STATUSES = {
    "healthy",
    "failed",
    "stale",
    "not_started",
}


def _safe_count(value):

    if type(value) is int and value >= 0:
        return value

    return None


def build_local_status():

    diagnostics = get_worker_diagnostics(
        heartbeat_path=settings.notification_worker_heartbeat_path,
        log_path=settings.notification_worker_log_path,
        interval_seconds=settings.notification_worker_interval_seconds,
        stale_after_seconds=settings.notification_worker_stale_after_seconds,
    )

    if type(diagnostics) is not dict:
        raise ValueError("Invalid diagnostics")

    worker = diagnostics["worker"]
    heartbeat = diagnostics["heartbeat"]
    health = heartbeat["health"]
    log = diagnostics["log"]

    if any(
        type(value) is not dict
        for value in (worker, heartbeat, health, log)
    ):
        raise ValueError("Invalid diagnostics structure")

    status = health.get("status")

    if type(status) is not str or status not in ALLOWED_STATUSES:
        raise ValueError("Invalid worker status")

    return {
        "worker": "notification",
        "status": status,
        "interval_seconds": _safe_count(
            worker.get("interval_seconds")
        ),
        "stale_after_seconds": _safe_count(
            worker.get("stale_after_seconds")
        ),
        "age_seconds": _safe_count(
            health.get("age_seconds")
        ),
        "checked_count": _safe_count(
            health.get("checked_count")
        ),
        "created_count": _safe_count(
            health.get("created_count")
        ),
        "upcoming_count": _safe_count(
            health.get("upcoming_count")
        ),
        "overdue_count": _safe_count(
            health.get("overdue_count")
        ),
        "heartbeat_exists": heartbeat.get("exists") is True,
        "log_exists": log.get("exists") is True,
        "log_size_bytes": _safe_count(
            log.get("size_bytes")
        ),
    }


def main():

    try:

        result = build_local_status()

        print(
            json.dumps(
                result,
                indent=2,
                allow_nan=False,
            )
        )

        return 0

    except Exception:

        print("Notification worker diagnostics unavailable.")

        return 1


if __name__ == "__main__":

    raise SystemExit(main())
