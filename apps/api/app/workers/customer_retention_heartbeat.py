"""Privacy-safe customer retention worker heartbeat."""

import json
import os
import tempfile

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


def write_retention_heartbeat(
    path: Path,
    *,
    status: str,
    deleted_sessions: Optional[int] = None,
    deleted_counters: Optional[int] = None,
) -> None:

    if status not in ("success", "error"):
        raise ValueError("Invalid retention heartbeat status")

    if status == "success":

        if (
            type(deleted_sessions) is not int
            or not 0 <= deleted_sessions <= 100
        ):
            raise ValueError("Invalid retention count")

        if deleted_counters is None:
            deleted_counters = 0

        if (
            type(deleted_counters) is not int
            or not 0 <= deleted_counters <= 100
        ):
            raise ValueError("Invalid counter retention count")

    elif (
        deleted_sessions is not None
        or deleted_counters is not None
    ):

        raise ValueError("Invalid failed retention count")

    path = Path(path)

    previous = {}

    try:

        if path.exists() and path.stat().st_size <= 16384:

            candidate = json.loads(
                path.read_text(encoding="utf-8")
            )

            if isinstance(candidate, dict):
                previous = candidate

    except (OSError, ValueError):

        previous = {}

    now = datetime.now(timezone.utc)

    last_success = previous.get("last_success_at")

    try:

        parsed = datetime.fromisoformat(last_success)

        if (
            parsed.tzinfo is None
            or parsed.utcoffset() is None
            or parsed > now
        ):
            last_success = None
        else:
            last_success = parsed.isoformat()

    except (TypeError, ValueError, OverflowError):

        last_success = None

    failures = previous.get("consecutive_failures", 0)

    if (
        type(failures) is not int
        or not 0 <= failures <= 2147483647
    ):
        failures = 0

    if status == "success":

        last_success = now.isoformat()
        failures = 0

    else:

        failures = min(failures + 1, 2147483647)

    payload = {
        "status": status,
        "last_cycle_at": now.isoformat(),
        "last_success_at": last_success,
        "consecutive_failures": failures,
        "deleted_sessions": deleted_sessions,
        "deleted_counters": deleted_counters,
        "last_error": (
            None
            if status == "success"
            else "Customer retention cycle failed."
        ),
    }

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:

            temporary = Path(handle.name)

            json.dump(payload, handle, indent=2)

            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary, path)

    finally:

        if temporary is not None:

            temporary.unlink(missing_ok=True)
