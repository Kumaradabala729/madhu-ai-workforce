import json
from datetime import datetime, timedelta, timezone

import pytest

from app.services.notification_worker_health import get_worker_health


def test_health_returns_not_started_when_heartbeat_missing(tmp_path):
    result = get_worker_health(tmp_path / "missing.heartbeat")

    assert result["status"] == "not_started"
    assert result["last_cycle_at"] is None
    assert result["last_success_at"] is None


def test_health_returns_healthy_for_recent_success(tmp_path):
    path = tmp_path / "worker.heartbeat"
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)

    path.write_text(json.dumps({
        "last_cycle_at": now.isoformat(),
        "last_success_at": now.isoformat(),
        "last_error": None,
        "status": "success",
        "checked_count": 3,
        "created_count": 2,
        "upcoming_count": 2,
        "overdue_count": 1,
    }), encoding="utf-8")

    result = get_worker_health(path, now=now)

    assert result["status"] == "healthy"
    assert result["age_seconds"] == 0
    assert result["last_success_at"] == now.isoformat()
    assert result["created_count"] == 2


def test_health_returns_failed_for_recent_error(tmp_path):
    path = tmp_path / "worker.heartbeat"
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)

    path.write_text(json.dumps({
        "last_cycle_at": now.isoformat(),
        "last_success_at": "2026-12-04T11:00:00+00:00",
        "last_error": "Database unavailable",
        "status": "error",
    }), encoding="utf-8")

    result = get_worker_health(path, now=now)

    assert result["status"] == "failed"
    assert result["last_error"] == "Database unavailable"
    assert result["last_success_at"] == "2026-12-04T11:00:00+00:00"


def test_health_returns_stale_for_old_heartbeat(tmp_path):
    path = tmp_path / "worker.heartbeat"
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    old_time = now - timedelta(minutes=20)

    path.write_text(json.dumps({
        "last_cycle_at": old_time.isoformat(),
        "last_success_at": old_time.isoformat(),
        "last_error": None,
        "status": "success",
    }), encoding="utf-8")

    result = get_worker_health(
        path,
        stale_after_seconds=900,
        now=now,
    )

    assert result["status"] == "stale"
    assert result["age_seconds"] == 1200


def test_health_handles_invalid_heartbeat(tmp_path):
    path = tmp_path / "worker.heartbeat"
    path.write_text("invalid json", encoding="utf-8")

    result = get_worker_health(path)

    assert result["status"] == "failed"
    assert "Invalid heartbeat" in result["last_error"]


def test_health_rejects_non_positive_stale_threshold(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        get_worker_health(
            tmp_path / "worker.heartbeat",
            stale_after_seconds=0,
        )


def test_health_rejects_naive_current_time(tmp_path):
    naive_time = datetime(2026, 12, 4, 12, 0)

    with pytest.raises(ValueError, match="timezone-aware"):
        get_worker_health(
            tmp_path / "worker.heartbeat",
            now=naive_time,
        )
def test_health_handles_valid_json_with_wrong_structure(tmp_path):
    path = tmp_path / "worker.heartbeat"
    path.write_text('["invalid", "structure"]', encoding="utf-8")

    result = get_worker_health(path)

    assert result["status"] == "failed"
    assert "JSON object" in result["last_error"]
@pytest.mark.parametrize(
    "heartbeat_status,failure_count,expected_status",
    [
        ("success", 0, "healthy"),
        ("error", 1, "failed"),
        ("error", 3, "failed"),
    ],
)
def test_health_returns_consecutive_failures(
    tmp_path,
    heartbeat_status,
    failure_count,
    expected_status,
):
    path = tmp_path / "worker.heartbeat"
    now = datetime.now(timezone.utc)

    path.write_text(json.dumps({
        "last_cycle_at": now.isoformat(),
        "status": heartbeat_status,
        "consecutive_failures": failure_count,
    }), encoding="utf-8")

    result = get_worker_health(path, now=now)

    assert result["status"] == expected_status
    assert result["consecutive_failures"] == failure_count


def test_health_preserves_failure_count_when_stale(tmp_path):
    path = tmp_path / "worker.heartbeat"
    now = datetime.now(timezone.utc)
    old_time = now - timedelta(minutes=20)

    path.write_text(json.dumps({
        "last_cycle_at": old_time.isoformat(),
        "status": "error",
        "consecutive_failures": 4,
    }), encoding="utf-8")

    result = get_worker_health(
        path,
        stale_after_seconds=900,
        now=now,
    )

    assert result["status"] == "stale"
    assert result["consecutive_failures"] == 4


def test_health_returns_unknown_count_when_not_started(tmp_path):
    result = get_worker_health(
        tmp_path / "missing.heartbeat"
    )

    assert result["status"] == "not_started"
    assert result["consecutive_failures"] is None


def test_health_supports_legacy_heartbeat(tmp_path):
    path = tmp_path / "worker.heartbeat"
    now = datetime.now(timezone.utc)

    path.write_text(json.dumps({
        "last_cycle_at": now.isoformat(),
        "status": "success",
    }), encoding="utf-8")

    result = get_worker_health(path, now=now)

    assert result["status"] == "healthy"
    assert result["consecutive_failures"] == 0


@pytest.mark.parametrize(
    "invalid_count",
    [-1, "invalid", None, True, 1.5],
)
def test_health_handles_invalid_failure_count(
    tmp_path,
    invalid_count,
):
    path = tmp_path / "worker.heartbeat"
    now = datetime.now(timezone.utc)

    path.write_text(json.dumps({
        "last_cycle_at": now.isoformat(),
        "status": "error",
        "consecutive_failures": invalid_count,
    }), encoding="utf-8")

    result = get_worker_health(path, now=now)

    assert result["status"] == "failed"
    assert result["consecutive_failures"] is None


def test_health_returns_unknown_count_for_corrupted_heartbeat(
    tmp_path,
):
    path = tmp_path / "worker.heartbeat"
    path.write_text("invalid json", encoding="utf-8")

    result = get_worker_health(path)

    assert result["status"] == "failed"
    assert result["consecutive_failures"] is None