"""Privacy-safe customer retention health monitoring."""

import json

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


MAX_HEARTBEAT_BYTES = 16384


def _timestamp(value):

    if type(value) is not str:
        raise ValueError("Invalid timestamp")

    parsed = datetime.fromisoformat(value)

    if (
        parsed.tzinfo is None
        or parsed.utcoffset() is None
    ):
        raise ValueError("Timezone required")

    return parsed.astimezone(timezone.utc)


def _count(value, maximum):

    if (
        type(value) is not int
        or not 0 <= value <= maximum
    ):
        raise ValueError("Invalid heartbeat count")

    return value


def get_customer_retention_health(
    heartbeat_path: Path,
    *,
    enabled: bool,
    stale_after_seconds: int,
    now: Optional[datetime] = None,
) -> dict:

    if type(enabled) is not bool:
        raise ValueError("Invalid worker state")

    if (
        type(stale_after_seconds) is not int
        or not 1 <= stale_after_seconds <= 604800
    ):
        raise ValueError("Invalid stale threshold")

    current = (
        datetime.now(timezone.utc)
        if now is None
        else now
    )

    if (
        type(current) is not datetime
        or current.tzinfo is None
        or current.utcoffset() is None
    ):
        raise ValueError("Invalid current time")

    result = {
        "status": "not_started",
        "enabled": enabled,
        "last_cycle_at": None,
        "last_success_at": None,
        "last_error": None,
        "consecutive_failures": None,
        "deleted_sessions": None,
        "deleted_counters": None,
        "age_seconds": None,
        "stale_after_seconds": stale_after_seconds,
    }

    if not enabled:

        result["status"] = "disabled"
        return result

    try:

        with Path(heartbeat_path).open("rb") as handle:

            raw = handle.read(
                MAX_HEARTBEAT_BYTES + 1
            )

        if len(raw) > MAX_HEARTBEAT_BYTES:
            raise ValueError("Heartbeat too large")

        payload = json.loads(raw)

        if type(payload) is not dict:
            raise ValueError("Invalid heartbeat")

        status = payload.get("status")

        if status not in ("success", "error"):
            raise ValueError("Invalid cycle status")

        cycle = _timestamp(
            payload.get("last_cycle_at")
        )

        if cycle > current:
            raise ValueError("Future cycle")

        success_raw = payload.get("last_success_at")

        success = (
            None
            if success_raw is None
            else _timestamp(success_raw)
        )

        if success is not None and success > cycle:
            raise ValueError("Invalid success timestamp")

        failures = _count(
            payload.get("consecutive_failures"),
            2147483647,
        )

        sessions = payload.get("deleted_sessions")
        counters = payload.get("deleted_counters")

        if status == "success":

            sessions = _count(sessions, 100)
            counters = _count(counters, 100)

            if failures != 0 or success != cycle:
                raise ValueError("Invalid successful cycle")

            if payload.get("last_error") is not None:
                raise ValueError("Invalid successful error")

        else:

            if (
                failures == 0
                or sessions is not None
                or counters is not None
            ):
                raise ValueError("Invalid failed cycle")

        age = int(
            (current - cycle).total_seconds()
        )

        health = (
            "healthy"
            if status == "success"
            else "failed"
        )

        if age > stale_after_seconds:
            health = "stale"

        result.update({
            "status": health,
            "last_cycle_at": cycle.isoformat(),
            "last_success_at": (
                success.isoformat()
                if success is not None
                else None
            ),
            "last_error": (
                None
                if status == "success"
                else "Customer retention cycle failed."
            ),
            "consecutive_failures": failures,
            "deleted_sessions": sessions,
            "deleted_counters": counters,
            "age_seconds": age,
        })

    except FileNotFoundError:

        return result

    except (
        OSError,
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
    ):

        result["status"] = "invalid"
        result["last_error"] = (
            "Customer retention heartbeat invalid."
        )

    return result
