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
    DeclinedLanguageConfirmation,
)


@pytest.fixture
def context(monkeypatch):

    scope = {
        "organization_id": uuid4(),
        "employee_id": uuid4(),
        "conversation_id": uuid4(),
        "confirmation_id": uuid4(),
    }

    token = generate_customer_credential().raw_token

    result = DeclinedLanguageConfirmation(
        confirmation_id=scope["confirmation_id"],
        conversation_id=scope["conversation_id"],
        declined_at=datetime.now(timezone.utc),
    )

    db = Mock()
    decline = Mock(return_value=result)
    consume = Mock()

    monkeypatch.setattr(
        api,
        "decline_language_confirmation",
        decline,
    )

    monkeypatch.setattr(
        api,
        "consume_language_confirmation",
        consume,
    )

    app = FastAPI()
    app.include_router(api.router)

    app.dependency_overrides[get_db] = lambda: db

    url = (
        f"/api/organizations/{scope['organization_id']}"
        f"/ai-employees/{scope['employee_id']}"
        f"/conversations/{scope['conversation_id']}"
        "/customer-language-confirmations"
        f"/{scope['confirmation_id']}/decline"
    )

    with TestClient(app) as client:

        yield SimpleNamespace(
            client=client,
            db=db,
            decline=decline,
            consume=consume,
            scope=scope,
            result=result,
            token=token,
            url=url,
            headers={
                "Authorization": f"Bearer {token}"
            },
        )


def post(context, **kwargs):

    return context.client.post(
        context.url,
        headers=kwargs.pop("headers", context.headers),
        **kwargs,
    )


def test_success(context):

    response = post(context)

    assert response.status_code == 200

    body = response.json()

    assert body["status"] == "declined"

    assert set(body) == {
        "status",
        "confirmation_id",
        "conversation_id",
        "declined_at",
    }

    assert body["confirmation_id"] == str(
        context.scope["confirmation_id"]
    )

    assert body["conversation_id"] == str(
        context.scope["conversation_id"]
    )

    assert response.headers["cache-control"] == "no-store"

    context.decline.assert_called_once_with(
        context.db,
        **context.scope,
        token=context.token,
    )

    context.consume.assert_not_called()
    context.db.commit.assert_called_once()
    context.db.rollback.assert_not_called()


@pytest.mark.parametrize(
    "authorization",
    [None, "", "Bearer invalid", "Basic invalid"],
)
def test_invalid_credentials(context, authorization):

    headers = {}

    if authorization is not None:
        headers["Authorization"] = authorization

    assert post(
        context,
        headers=headers,
    ).status_code == 401

    context.decline.assert_not_called()
    context.db.commit.assert_not_called()


def test_duplicate_credentials(context):

    response = post(
        context,
        headers=[
            ("Authorization", f"Bearer {context.token}"),
            ("Authorization", "Bearer invalid"),
        ],
    )

    assert response.status_code == 401
    context.decline.assert_not_called()


@pytest.mark.parametrize(
    "body",
    [{}, {"language": "hi"}, {"expected_version": 10}],
)
def test_body_rejected(context, body):

    assert post(
        context,
        json=body,
    ).status_code == 400

    context.decline.assert_not_called()


def test_false_zero_length(context):

    response = post(
        context,
        headers={
            **context.headers,
            "Content-Length": "0",
        },
        content=b"unexpected",
    )

    assert response.status_code == 400
    context.decline.assert_not_called()


def test_authentication_failure(context):

    context.decline.side_effect = CustomerAuthenticationError()

    assert post(context).status_code == 401

    context.db.rollback.assert_called_once()
    context.db.commit.assert_not_called()


def test_replayed_decline(context):

    context.decline.side_effect = [
        context.result,
        CustomerConfirmationError(),
    ]

    assert post(context).status_code == 200
    assert post(context).status_code == 409

    context.db.commit.assert_called_once()
    context.db.rollback.assert_called_once()


@pytest.mark.parametrize(
    "field",
    ["confirmation_id", "conversation_id"],
)
def test_scope_mismatch(context, field):

    context.decline.return_value = replace(
        context.result,
        **{field: uuid4()},
    )

    assert post(context).status_code == 503

    context.db.commit.assert_not_called()
    context.db.rollback.assert_called_once()


def test_invalid_timestamp(context):

    context.decline.return_value = replace(
        context.result,
        declined_at=datetime.now(),
    )

    assert post(context).status_code == 503

    context.db.commit.assert_not_called()
    context.db.rollback.assert_called_once()


def test_database_failure(context):

    context.decline.side_effect = RuntimeError(
        "private-database-credential"
    )

    response = post(context)

    assert response.status_code == 503
    assert "private-" not in response.text

    context.db.rollback.assert_called_once()
    context.db.commit.assert_not_called()


def test_commit_failure(context):

    context.db.commit.side_effect = RuntimeError(
        "private-commit-details"
    )

    response = post(context)

    assert response.status_code == 503
    assert "private-" not in response.text
    assert "declined_at" not in response.json()

    context.db.rollback.assert_called_once()


def test_openapi_security(context):

    schema = context.client.get("/openapi.json").json()

    operations = [
        item["post"]
        for path, item in schema["paths"].items()
        if path.endswith("/{confirmation_id}/decline")
    ]

    assert len(operations) == 1
    assert {"CustomerBearer": []} in operations[0]["security"]
    assert "requestBody" not in operations[0]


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
