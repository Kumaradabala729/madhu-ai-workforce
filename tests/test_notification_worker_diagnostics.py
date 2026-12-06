
from unittest.mock import Mock

from app.services import notification_worker_diagnostics


def test_diagnostics_reports_worker_configuration_and_files(
    tmp_path,
    monkeypatch,
):
    heartbeat_path = tmp_path / "worker.heartbeat"
    log_path = tmp_path / "worker.log"

    heartbeat_path.write_text("{}", encoding="utf-8")
    log_path.write_text("worker started", encoding="utf-8")

    health = {
        "status": "healthy",
        "age_seconds": 10,
        "stale_after_seconds": 900,
    }

    health_mock = Mock(return_value=health)

    monkeypatch.setattr(
        notification_worker_diagnostics,
        "get_worker_health",
        health_mock,
    )

    result = notification_worker_diagnostics.get_worker_diagnostics(
        heartbeat_path,
        log_path,
        interval_seconds=300,
        stale_after_seconds=900,
    )

    assert result["worker"]["interval_seconds"] == 300
    assert result["worker"]["stale_after_seconds"] == 900

    assert result["heartbeat"]["exists"] is True
    assert result["heartbeat"]["health"] == health

    assert result["log"]["available"] is True
    assert result["log"]["exists"] is True
    assert result["log"]["size_bytes"] == len("worker started")
    assert result["log"]["last_modified_at"] is not None

    health_mock.assert_called_once()


def test_diagnostics_handles_missing_files(tmp_path, monkeypatch):
    heartbeat_path = tmp_path / "missing.heartbeat"
    log_path = tmp_path / "missing.log"

    health = {
        "status": "not_started",
        "age_seconds": None,
    }

    monkeypatch.setattr(
        notification_worker_diagnostics,
        "get_worker_health",
        Mock(return_value=health),
    )

    result = notification_worker_diagnostics.get_worker_diagnostics(
        heartbeat_path,
        log_path,
        interval_seconds=300,
        stale_after_seconds=900,
    )

    assert result["heartbeat"]["exists"] is False
    assert result["heartbeat"]["health"]["status"] == "not_started"

    assert result["log"]["available"] is True
    assert result["log"]["exists"] is False
    assert result["log"]["size_bytes"] is None
    assert result["log"]["last_modified_at"] is None


def test_diagnostics_rejects_invalid_worker_interval(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="interval"):
        notification_worker_diagnostics.get_worker_diagnostics(
            tmp_path / "worker.heartbeat",
            tmp_path / "worker.log",
            interval_seconds=0,
            stale_after_seconds=900,
        )


def test_diagnostics_rejects_invalid_stale_threshold(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="Stale threshold"):
        notification_worker_diagnostics.get_worker_diagnostics(
            tmp_path / "worker.heartbeat",
            tmp_path / "worker.log",
            interval_seconds=300,
            stale_after_seconds=0,
        )
