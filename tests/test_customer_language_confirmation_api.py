from dataclasses import replace
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import customer_language_confirmations as api
from app.db.session import get_db

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    generate_customer_credential,
)

from app.services.customer_language_confirmation import (
    CustomerConfirmationError,
)

from app.services.conversation_language_service import (
    ConversationLanguageState,
    ConversationLanguageConflictError,
    ConversationLanguageStateError,
    ConversationLanguageNotFoundError,
)


@pytest.fixture
def context(monkeypatch):

    organization_id = uuid4()
    employee_id = uuid4()
    conversation_id = uuid4()
    confirmation_id = uuid4()

    credential = generate_customer_credential()

    state = ConversationLanguageState(
        conversation_id=conversation_id,
        preferred_language="te",
        language_source="explicit",
        language_version=2,
        language_updated_at=datetime.now(timezone.utc),
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
    )

    db = Mock()
    consume = Mock(return_value=state)

    monkeypatch.setattr(
        api,
        "consume_language_confirmation",
        consume,
    )

    app = FastAPI()
    app.include_router(api.router)

    app.dependency_overrides[get_db] = lambda: db

    url = (
        f"/api/organizations/{organization_id}"
        f"/ai-employees/{employee_id}"
        f"/conversations/{conversation_id}"
        f"/customer-language-confirmations"
        f"/{confirmation_id}/confirm"
    )

    with TestClient(app) as client:

        yield SimpleNamespace(
            client=client,
            db=db,
            consume=consume,
            state=state,
            url=url,
            token=credential.raw_token,
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
            confirmation_id=confirmation_id,
            headers={
                "Authorization": (
                    f"Bearer {credential.raw_token}"
                )
            },
        )


def test_confirmation_success(context):

    response = context.client.post(
        context.url,
        headers=context.headers,
    )

    assert response.status_code == 200

    data = response.json()

    assert set(data) == {
        "confirmation_id",
        "conversation_id",
        "preferred_language",
        "language_source",
        "language_version",
        "language_updated_at",
    }

    assert data["confirmation_id"] == str(
        context.confirmation_id
    )

    assert data["conversation_id"] == str(
        context.conversation_id
    )

    assert data["preferred_language"] == "te"
    assert data["language_source"] == "explicit"
    assert data["language_version"] == 2

    assert context.token not in response.text

    assert response.headers["cache-control"] == "no-store"
    assert response.headers["pragma"] == "no-cache"

    context.consume.assert_called_once_with(
        context.db,
        organization_id=context.organization_id,
        employee_id=context.employee_id,
        conversation_id=context.conversation_id,
        confirmation_id=context.confirmation_id,
        token=context.token,
    )

    context.db.commit.assert_called_once()
    context.db.rollback.assert_not_called()


@pytest.mark.parametrize(
    "authorization",
    [
        None,
        "",
        "Bearer",
        "Bearer invalid",
        "Basic invalid",
        "Bearer eyJhbGciOiJIUzI1NiJ9.test.test",
        "Bearer mdcs_invalid",
        "Bearer mdcs_" + "B" * 43,
    ],
)
def test_invalid_credentials(context, authorization):

    headers = {}

    if authorization is not None:
        headers["Authorization"] = authorization

    response = context.client.post(
        context.url,
        headers=headers,
    )

    assert response.status_code == 401

    assert response.json() == {
        "detail": "Invalid customer credentials."
    }

    assert response.headers["www-authenticate"] == "Bearer"

    context.consume.assert_not_called()
    context.db.commit.assert_not_called()


def test_duplicate_authorization_headers(context):

    response = context.client.post(
        context.url,
        headers=[
            ("Authorization", f"Bearer {context.token}"),
            ("Authorization", "Bearer invalid"),
        ],
    )

    assert response.status_code == 401

    context.consume.assert_not_called()
    context.db.commit.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        {"language": "hi"},
        {"expected_version": 999},
        {"conversation_id": "invalid"},
        {},
    ],
)
def test_json_body_rejected(context, payload):

    response = context.client.post(
        context.url,
        headers=context.headers,
        json=payload,
    )

    assert response.status_code == 400

    context.consume.assert_not_called()
    context.db.commit.assert_not_called()


def test_body_with_false_zero_length(context):

    response = context.client.post(
        context.url,
        headers={
            **context.headers,
            "Content-Length": "0",
        },
        content=b"unexpected",
    )

    assert response.status_code == 400

    context.consume.assert_not_called()
    context.db.commit.assert_not_called()


def test_duplicate_content_length(context):

    response = context.client.post(
        context.url,
        headers=[
            ("Authorization", f"Bearer {context.token}"),
            ("Content-Length", "0"),
            ("Content-Length", "0"),
        ],
    )

    assert response.status_code == 400

    context.consume.assert_not_called()
    context.db.commit.assert_not_called()


def test_transfer_encoding_rejected(context):

    response = context.client.post(
        context.url,
        headers={
            **context.headers,
            "Transfer-Encoding": "chunked",
        },
    )

    assert response.status_code == 400

    context.consume.assert_not_called()
    context.db.commit.assert_not_called()


def test_session_authentication_failure(context):

    context.consume.side_effect = (
        CustomerAuthenticationError()
    )

    response = context.client.post(
        context.url,
        headers=context.headers,
    )

    assert response.status_code == 401

    context.db.rollback.assert_called_once()
    context.db.commit.assert_not_called()


@pytest.mark.parametrize(
    "error_type",
    [
        CustomerConfirmationError,
        ConversationLanguageConflictError,
        ConversationLanguageStateError,
        ConversationLanguageNotFoundError,
    ],
)
def test_unavailable_confirmation(context, error_type):

    context.consume.side_effect = error_type(
        *(
            ()
            if error_type is CustomerConfirmationError
            else ("private-state-details",)
        )
    )

    response = context.client.post(
        context.url,
        headers=context.headers,
    )

    assert response.status_code == 409

    assert response.json() == {
        "detail": "Language confirmation unavailable."
    }

    assert "private-state-details" not in response.text

    context.db.rollback.assert_called_once()
    context.db.commit.assert_not_called()


def test_database_failure_sanitized(context):

    context.consume.side_effect = RuntimeError(
        "private-database-details"
    )

    response = context.client.post(
        context.url,
        headers=context.headers,
    )

    assert response.status_code == 503

    assert response.json() == {
        "detail": "Language confirmation unavailable."
    }

    assert "private-database-details" not in response.text

    context.db.rollback.assert_called_once()
    context.db.commit.assert_not_called()


def test_commit_failure(context):

    context.db.commit.side_effect = RuntimeError(
        "private-commit-details"
    )

    response = context.client.post(
        context.url,
        headers=context.headers,
    )

    assert response.status_code == 503

    assert "private-commit-details" not in response.text
    assert "preferred_language" not in response.json()

    context.db.rollback.assert_called_once()


def test_rollback_failure(context):

    context.consume.side_effect = (
        CustomerConfirmationError()
    )

    context.db.rollback.side_effect = RuntimeError(
        "private-rollback-details"
    )

    response = context.client.post(
        context.url,
        headers=context.headers,
    )

    assert response.status_code == 503

    assert "private-rollback-details" not in response.text

    context.db.commit.assert_not_called()


@pytest.mark.parametrize(
    "field, value",
    [
        ("conversation_id", uuid4()),
        ("preferred_language", "fr"),
        ("language_source", "automatic"),
        ("language_version", 0),
        ("language_version", True),
        ("language_version", 2147483648),
        ("language_updated_at", None),
        ("language_updated_at", datetime(2026, 12, 15)),
    ],
)
def test_invalid_result_rejected_before_commit(
    context, field, value,
):

    context.consume.return_value = replace(
        context.state,
        **{field: value},
    )

    response = context.client.post(
        context.url,
        headers=context.headers,
    )

    assert response.status_code == 503

    context.db.commit.assert_not_called()
    context.db.rollback.assert_called_once()


def test_invalid_result_type(context):

    context.consume.return_value = {
        "preferred_language": "te"
    }

    response = context.client.post(
        context.url,
        headers=context.headers,
    )

    assert response.status_code == 503

    context.db.commit.assert_not_called()
    context.db.rollback.assert_called_once()


def test_replayed_confirmation_http_response(context):

    context.consume.side_effect = [
        context.state,
        CustomerConfirmationError(),
    ]

    first = context.client.post(
        context.url,
        headers=context.headers,
    )

    second = context.client.post(
        context.url,
        headers=context.headers,
    )

    assert first.status_code == 200
    assert second.status_code == 409

    context.db.commit.assert_called_once()
    context.db.rollback.assert_called_once()


def test_openapi_security_contract(context):

    schema = context.client.get("/openapi.json").json()

    operations = [
        item["post"]
        for path, item in schema["paths"].items()
        if path.endswith("/{confirmation_id}/confirm")
    ]

    assert len(operations) == 1

    operation = operations[0]

    assert {"CustomerBearer": []} in operation["security"]

    assert "requestBody" not in operation


@pytest.fixture(autouse=True)
def isolate_confirmation_protection(monkeypatch):

    from app.api import customer_language_confirmations

    from app.services.customer_voice_pre_auth import (
        CustomerVoicePreAuthLimiter,
    )

    from app.services.customer_voice_capacity import (
        CustomerVoiceCapacity,
    )

    monkeypatch.setattr(
        customer_language_confirmations,
        "confirmation_pre_auth",
        CustomerVoicePreAuthLimiter(
            client_limit=30,
            global_limit=180,
        ),
    )

    monkeypatch.setattr(
        customer_language_confirmations,
        "confirmation_capacity",
        CustomerVoiceCapacity(limit=4),
    )


@pytest.fixture(autouse=True)
def isolate_authenticated_confirmation_admission(
    monkeypatch,
):

    from unittest.mock import Mock

    from app.api import customer_language_confirmations

    admission = Mock()
    configure = Mock()

    monkeypatch.setattr(
        customer_language_confirmations,
        "admit_authenticated_customer_confirmation",
        admission,
    )

    monkeypatch.setattr(
        customer_language_confirmations,
        "configure_confirmation_transaction",
        configure,
    )
