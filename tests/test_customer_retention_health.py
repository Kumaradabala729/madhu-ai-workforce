import json

from datetime import datetime, timedelta, timezone

import pytest

from app.services.customer_retention_health import (
    get_customer_retention_health,
)

from app.workers.customer_retention_heartbeat import (
    write_retention_heartbeat,
)


def health(path, **kwargs):

    options = {
        "enabled": True,
        "stale_after_seconds": 1800,
    }

    options.update(kwargs)

    return get_customer_retention_health(
        path,
        **options,
    )


def test_disabled_worker(tmp_path):

    result = health(
        tmp_path / "heartbeat",
        enabled=False,
    )

    assert result["status"] == "disabled"


def test_missing_heartbeat(tmp_path):

    assert health(
        tmp_path / "heartbeat"
    )["status"] == "not_started"


def test_healthy_worker(tmp_path):

    path = tmp_path / "heartbeat"

    write_retention_heartbeat(
        path,
        status="success",
        deleted_sessions=3,
        deleted_counters=7,
    )

    result = health(path)

    assert result["status"] == "healthy"
    assert result["deleted_sessions"] == 3
    assert result["deleted_counters"] == 7
    assert result["consecutive_failures"] == 0


def test_failed_worker(tmp_path):

    path = tmp_path / "heartbeat"

    write_retention_heartbeat(
        path,
        status="error",
    )

    result = health(path)

    assert result["status"] == "failed"
    assert result["deleted_sessions"] is None
    assert result["deleted_counters"] is None
    assert result["consecutive_failures"] == 1


def test_stale_worker(tmp_path):

    path = tmp_path / "heartbeat"

    write_retention_heartbeat(
        path,
        status="success",
        deleted_sessions=0,
        deleted_counters=0,
    )

    result = health(
        path,
        now=(
            datetime.now(timezone.utc)
            + timedelta(hours=1)
        ),
    )

    assert result["status"] == "stale"


@pytest.mark.parametrize(
    "value",
    [True, -1, 101, "5", 1.5],
)
def test_invalid_counter_write(tmp_path, value):

    path = tmp_path / "heartbeat"

    with pytest.raises(ValueError):

        write_retention_heartbeat(
            path,
            status="success",
            deleted_sessions=0,
            deleted_counters=value,
        )

    assert not path.exists()


def test_failed_counter_rejected(tmp_path):

    with pytest.raises(ValueError):

        write_retention_heartbeat(
            tmp_path / "heartbeat",
            status="error",
            deleted_counters=1,
        )


@pytest.mark.parametrize(
    "raw",
    [
        "invalid json",
        "[]",
        "{}",
        "a" * 16385,
    ],
)
def test_invalid_heartbeat(tmp_path, raw):

    path = tmp_path / "heartbeat"

    path.write_text(raw, encoding="utf-8")

    assert health(path)["status"] == "invalid"


def test_private_fields_not_disclosed(tmp_path):

    path = tmp_path / "heartbeat"

    write_retention_heartbeat(
        path,
        status="error",
    )

    payload = json.loads(path.read_text())

    payload["last_error"] = "private-password"
    payload["unknown"] = "private-token"

    path.write_text(json.dumps(payload))

    result = health(path)

    assert result["status"] == "failed"
    assert "private-" not in repr(result)


def test_future_timestamp_rejected(tmp_path):

    path = tmp_path / "heartbeat"

    write_retention_heartbeat(
        path,
        status="success",
        deleted_sessions=0,
    )

    result = health(
        path,
        now=(
            datetime.now(timezone.utc)
            - timedelta(minutes=1)
        ),
    )

    assert result["status"] == "invalid"


@pytest.mark.parametrize(
    "field,value",
    [
        ("deleted_counters", True),
        ("deleted_sessions", -1),
        ("consecutive_failures", 1),
        ("last_success_at", None),
        ("last_error", "private-value"),
    ],
)
def test_inconsistent_success_rejected(
    tmp_path,
    field,
    value,
):

    path = tmp_path / "heartbeat"

    write_retention_heartbeat(
        path,
        status="success",
        deleted_sessions=0,
        deleted_counters=0,
    )

    payload = json.loads(path.read_text())
    payload[field] = value

    path.write_text(json.dumps(payload))

    result = health(path)

    assert result["status"] == "invalid"
    assert "private-value" not in repr(result)
