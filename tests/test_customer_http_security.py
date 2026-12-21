
from uuid import UUID
from unittest.mock import Mock

import pytest

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient

from app.core.customer_http_security import (
    customer_validation_exception_handler,
)


@pytest.fixture
def context():

    app = FastAPI()

    app.add_exception_handler(
        RequestValidationError,
        customer_validation_exception_handler,
    )

    execution = Mock()

    prefix = (
        "/api/organizations/{organization_id}"
        "/ai-employees/{employee_id}"
        "/conversations/{conversation_id}"
    )

    @app.post(prefix + "/customer-voice")
    def voice(
        organization_id: UUID,
        employee_id: UUID,
        conversation_id: UUID,
    ):

        execution()

    @app.post(
        prefix
        + "/customer-language-confirmations"
        + "/{confirmation_id}/confirm"
    )
    def confirm(
        organization_id: UUID,
        employee_id: UUID,
        conversation_id: UUID,
        confirmation_id: UUID,
    ):

        execution()

    @app.post(
        prefix
        + "/customer-language-confirmations"
        + "/{confirmation_id}/decline"
    )
    def decline(
        organization_id: UUID,
        employee_id: UUID,
        conversation_id: UUID,
        confirmation_id: UUID,
    ):

        execution()

    @app.get(prefix + "/customer-session")
    def session(
        organization_id: UUID,
        employee_id: UUID,
        conversation_id: UUID,
    ):

        execution()

    @app.post(prefix + "/customer-sessions")
    def issue(
        organization_id: UUID,
        employee_id: UUID,
        conversation_id: UUID,
    ):

        execution()

    @app.get("/ordinary/{identifier}")
    def ordinary(identifier: UUID):

        execution()

    return TestClient(app), execution


@pytest.mark.parametrize(
    "method, suffix",
    [
        ("POST", "/customer-voice"),
        (
            "POST",
            "/customer-language-confirmations"
            "/invalid-confirmation/confirm",
        ),
        (
            "POST",
            "/customer-language-confirmations"
            "/invalid-confirmation/decline",
        ),
        ("GET", "/customer-session"),
        ("POST", "/customer-sessions"),
    ],
)
def test_customer_validation_sanitized(
    context,
    method,
    suffix,
):

    client, execution = context

    url = (
        "/api/organizations/private-invalid-value"
        "/ai-employees/invalid-employee"
        "/conversations/invalid-conversation"
        + suffix
    )

    response = client.request(method, url)

    assert response.status_code == 422

    assert response.json() == {
        "detail": "Invalid customer request.",
    }

    assert "private-invalid-value" not in response.text
    assert "invalid-employee" not in response.text
    assert "invalid-conversation" not in response.text

    assert response.headers["cache-control"] == "no-store"
    assert response.headers["pragma"] == "no-cache"

    execution.assert_not_called()


def test_ordinary_validation_preserved(context):

    client, execution = context

    response = client.get("/ordinary/invalid-value")

    assert response.status_code == 422

    assert isinstance(
        response.json()["detail"],
        list,
    )

    execution.assert_not_called()


def test_handler_registered_in_real_application():

    from app.main import app

    assert (
        app.exception_handlers[RequestValidationError]
        is customer_validation_exception_handler
    )
