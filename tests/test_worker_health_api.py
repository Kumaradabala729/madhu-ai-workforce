from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from app.main import app
from app.core.security import get_current_user
from app.core.platform_security import require_platform_operator
from app.api import worker_health


client = TestClient(app)


def override_platform_operator():
    return SimpleNamespace(
        id="operator-test-id",
        role="operator",
    )


def teardown():
    app.dependency_overrides.clear()


def test_worker_health_returns_healthy_status(monkeypatch):
    expected = {
        "status": "healthy",
        "last_cycle_at": "2026-12-04T10:00:00+00:00",
        "last_success_at": "2026-12-04T10:00:00+00:00",
        "last_error": None,
        "age_seconds": 30,
        "stale_after_seconds": 900,
        "checked_count": 10,
        "created_count": 4,
        "upcoming_count": 3,
        "overdue_count": 1,
    }

    health_mock = Mock(return_value=expected)
    monkeypatch.setattr(
        worker_health,
        "get_worker_health",
        health_mock,
    )

    app.dependency_overrides[require_platform_operator] = override_platform_operator

    try:
        response = client.get("/api/worker/health")

        assert response.status_code == 200
        assert response.json() == expected
        health_mock.assert_called_once()
    finally:
        teardown()


def test_worker_health_returns_stale_status(monkeypatch):
    expected = {
        "status": "stale",
        "last_cycle_at": "2026-12-04T09:00:00+00:00",
        "last_success_at": "2026-12-04T09:00:00+00:00",
        "last_error": None,
        "age_seconds": 3600,
        "stale_after_seconds": 900,
    }

    monkeypatch.setattr(
        worker_health,
        "get_worker_health",
        Mock(return_value=expected),
    )

    app.dependency_overrides[require_platform_operator] = override_platform_operator

    try:
        response = client.get("/api/worker/health")

        assert response.status_code == 200
        assert response.json()["status"] == "stale"
        assert response.json()["age_seconds"] == 3600
    finally:
        teardown()


def test_worker_health_returns_failed_status(monkeypatch):
    expected = {
        "status": "failed",
        "last_cycle_at": "2026-12-04T10:00:00+00:00",
        "last_success_at": "2026-12-04T09:00:00+00:00",
        "last_error": "Database connection failed",
        "age_seconds": 20,
        "stale_after_seconds": 900,
    }

    monkeypatch.setattr(
        worker_health,
        "get_worker_health",
        Mock(return_value=expected),
    )

    app.dependency_overrides[require_platform_operator] = override_platform_operator

    try:
        response = client.get("/api/worker/health")

        assert response.status_code == 200
        assert response.json()["status"] == "failed"
        assert response.json()["last_error"] == (
            "Database connection failed"
        )
    finally:
        teardown()


def test_worker_health_returns_not_started_status(monkeypatch):
    expected = {
        "status": "not_started",
        "last_cycle_at": None,
        "last_success_at": None,
        "last_error": None,
        "age_seconds": None,
        "stale_after_seconds": 900,
    }

    monkeypatch.setattr(
        worker_health,
        "get_worker_health",
        Mock(return_value=expected),
    )

    app.dependency_overrides[require_platform_operator] = override_platform_operator

    try:
        response = client.get("/api/worker/health")

        assert response.status_code == 200
        assert response.json()["status"] == "not_started"
    finally:
        teardown()


def test_worker_health_rejects_tenant_member():
    app.dependency_overrides[get_current_user] = lambda: (
        SimpleNamespace(role="member")
    )

    try:
        response = client.get("/api/worker/health")

        assert response.status_code == 403
        assert response.json()["detail"] == "Platform access unavailable."
    finally:
        teardown()


def test_worker_health_denies_unauthenticated_access():
    app.dependency_overrides.clear()

    response = client.get("/api/worker/health")

    assert response.status_code == 403
    assert response.json()["detail"] == "Platform access unavailable."
def test_worker_diagnostics_returns_metadata(monkeypatch):
    expected = {
        "worker": {
            "interval_seconds": 300,
            "stale_after_seconds": 900,
        },
        "heartbeat": {
            "exists": True,
            "health": {
                "status": "healthy",
                "age_seconds": 30,
            },
        },
        "log": {
            "available": True,
            "exists": True,
            "size_bytes": 2048,
            "last_modified_at": "2026-12-04T10:00:00+00:00",
        },
    }

    diagnostics_mock = Mock(return_value=expected)
    monkeypatch.setattr(
        worker_health,
        "get_worker_diagnostics",
        diagnostics_mock,
    )

    app.dependency_overrides[require_platform_operator] = override_platform_operator

    try:
        response = client.get("/api/worker/diagnostics")

        assert response.status_code == 200
        assert response.json() == expected
        diagnostics_mock.assert_called_once_with(
            heartbeat_path=worker_health.settings.notification_worker_heartbeat_path,
            log_path=worker_health.settings.notification_worker_log_path,
            interval_seconds=worker_health.settings.notification_worker_interval_seconds,
            stale_after_seconds=worker_health.settings.notification_worker_stale_after_seconds,
        )
    finally:
        teardown()


def test_worker_diagnostics_rejects_tenant_member():
    app.dependency_overrides[get_current_user] = lambda: (
        SimpleNamespace(role="member")
    )

    try:
        response = client.get("/api/worker/diagnostics")

        assert response.status_code == 403
        assert response.json()["detail"] == "Platform access unavailable."
    finally:
        teardown()


def test_worker_diagnostics_denies_unauthenticated_access():
    app.dependency_overrides.clear()

    response = client.get("/api/worker/diagnostics")

    assert response.status_code == 403
    assert response.json()["detail"] == "Platform access unavailable."
