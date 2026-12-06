import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from app.core.config import settings


def get_worker_health(
    heartbeat_path: Path,
    *,
    stale_after_seconds: Optional[int] = None,
    now: Optional[datetime] = None,
) -> dict:
    """Return the notification worker's health from its heartbeat."""

    if stale_after_seconds is None:
        stale_after_seconds = (
            settings.notification_worker_stale_after_seconds
        )

    if stale_after_seconds <= 0:
        raise ValueError("Stale threshold must be positive")

    current_time = now or datetime.now(timezone.utc)

    if current_time.tzinfo is None:
        raise ValueError("Current time must be timezone-aware")

    if not heartbeat_path.exists():
        return {
            "status": "not_started",
            "last_cycle_at": None,
            "last_success_at": None,
            "last_error": None,
            "consecutive_failures": None,
            "age_seconds": None,
            "stale_after_seconds": stale_after_seconds,
        }

    try:
        heartbeat = json.loads(
            heartbeat_path.read_text(encoding="utf-8")
        )

        if not isinstance(heartbeat, dict):
            raise ValueError("Heartbeat must contain a JSON object")

        last_cycle_raw = heartbeat.get("last_cycle_at")

        if not last_cycle_raw:
            raise ValueError("Heartbeat is missing last_cycle_at")

        last_cycle_at = datetime.fromisoformat(last_cycle_raw)

        if last_cycle_at.tzinfo is None:
            raise ValueError(
                "Heartbeat timestamp must be timezone-aware"
            )

    except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
        return {
            "status": "failed",
            "last_cycle_at": None,
            "last_success_at": None,
            "last_error": f"Invalid heartbeat: {exc}",
            "consecutive_failures": None,
            "age_seconds": None,
            "stale_after_seconds": stale_after_seconds,
        }

    consecutive_failures = heartbeat.get("consecutive_failures", 0)

    if (
        type(consecutive_failures) is not int
        or consecutive_failures < 0
    ):
        consecutive_failures = None

    age_seconds = max(
        0,
        int((current_time - last_cycle_at).total_seconds()),
    )

    if age_seconds > stale_after_seconds:
        status = "stale"
    elif heartbeat.get("status") == "success":
        status = "healthy"
    else:
        status = "failed"

    return {
        "status": status,
        "last_cycle_at": heartbeat.get("last_cycle_at"),
        "last_success_at": heartbeat.get("last_success_at"),
        "last_error": heartbeat.get("last_error"),
        "consecutive_failures": consecutive_failures,
        "age_seconds": age_seconds,
        "stale_after_seconds": stale_after_seconds,
        "checked_count": heartbeat.get("checked_count"),
        "created_count": heartbeat.get("created_count"),
        "upcoming_count": heartbeat.get("upcoming_count"),
        "overdue_count": heartbeat.get("overdue_count"),
    }
