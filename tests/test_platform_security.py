from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.main import app
from app.api import worker_health
from app.core.security import require_admin

from app.core.platform_security import (
    require_platform_operator,
)


PROTECTED_PATHS = [
    "/api/worker/health",
    "/api/worker/diagnostics",
    "/api/db-test",
]


def test_platform_dependency_denies_access():

    with pytest.raises(HTTPException) as error:

        require_platform_operator()

    assert error.value.status_code == 403
    assert error.value.headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize("path", PROTECTED_PATHS)
def test_unauthenticated_access_denied(path):

    with TestClient(app) as client:

        response = client.get(path)

    assert response.status_code == 403
    assert response.headers["cache-control"] == "no-store"

    assert response.json() == {
        "detail": "Platform access unavailable."
    }


@pytest.mark.parametrize("path", PROTECTED_PATHS)
def test_tenant_admin_cannot_access_platform(path):

    previous = dict(app.dependency_overrides)

    app.dependency_overrides[require_admin] = lambda: (
        SimpleNamespace(
            id=uuid4(),
            organization_id=uuid4(),
            role="admin",
        )
    )

    try:

        with TestClient(app) as client:

            response = client.get(path)

        assert response.status_code == 403

    finally:

        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


@pytest.mark.parametrize(
    "path,service_name",
    [
        ("/api/worker/health", "get_worker_health"),
        (
            "/api/worker/diagnostics",
            "get_worker_diagnostics",
        ),
    ],
)
def test_denied_request_never_executes_worker_service(
    monkeypatch,
    path,
    service_name,
):

    operation = Mock()

    monkeypatch.setattr(
        worker_health,
        service_name,
        operation,
    )

    with TestClient(app) as client:

        response = client.get(path)

    assert response.status_code == 403

    operation.assert_not_called()


def test_denied_database_probe_never_connects(monkeypatch):

    import importlib

    main = importlib.import_module("app.main")

    connect = Mock()

    monkeypatch.setattr(
        main.engine,
        "connect",
        connect,
    )

    with TestClient(app) as client:

        response = client.get("/api/db-test")

    assert response.status_code == 403

    connect.assert_not_called()


@pytest.mark.parametrize("path", PROTECTED_PATHS)
def test_forged_platform_header_rejected(path):

    with TestClient(app) as client:

        response = client.get(
            path,
            headers={
                "X-Platform-Role": "operator",
                "X-Admin": "true",
                "X-Forwarded-User": "administrator",
            },
        )

    assert response.status_code == 403
