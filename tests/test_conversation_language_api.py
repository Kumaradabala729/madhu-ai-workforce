
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.api import conversations as api

from app.services.conversation_language_service import (
    ConversationLanguageState,
    ConversationLanguageValidationError,
    ConversationLanguageNotFoundError,
    ConversationLanguageStateError,
    ConversationLanguageConflictError,
    ConversationLanguagePersistenceError,
)


@pytest.fixture
def context(monkeypatch):

    organization_id = uuid4()
    employee_id = uuid4()
    conversation_id = uuid4()

    user = SimpleNamespace(
        organization_id=organization_id,
        role="admin",
    )

    db = Mock()

    employee = Mock(
        return_value=SimpleNamespace(id=employee_id)
    )

    initial = ConversationLanguageState(
        conversation_id=conversation_id,
        preferred_language=None,
        language_source=None,
        language_updated_at=None,
        language_version=0,
    )

    updated = ConversationLanguageState(
        conversation_id=conversation_id,
        preferred_language="te",
        language_source="explicit",
        language_updated_at=datetime.now(timezone.utc),
        language_version=1,
    )

    reader = Mock(return_value=initial)
    writer = Mock(return_value=updated)

    monkeypatch.setattr(api, "get_employee", employee)

    monkeypatch.setattr(
        api,
        "get_conversation_language",
        reader,
    )

    monkeypatch.setattr(
        api,
        "set_explicit_conversation_language",
        writer,
    )

    app = FastAPI()
    app.include_router(api.router)

    app.dependency_overrides[api.require_admin] = (
        lambda: user
    )

    app.dependency_overrides[api.get_db] = lambda: db

    url = (
        f"/api/organizations/{organization_id}"
        f"/ai-employees/{employee_id}"
        f"/conversations/{conversation_id}/language"
    )

    with TestClient(app) as client:

        yield SimpleNamespace(
            app=app,
            client=client,
            url=url,
            db=db,
            employee=employee,
            reader=reader,
            writer=writer,
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
            payload={
                "language": "te",
                "expected_version": 0,
            },
        )


def test_get_language(context):

    response = context.client.get(context.url)

    assert response.status_code == 200

    assert response.json() == {
        "conversation_id": str(context.conversation_id),
        "preferred_language": None,
        "language_source": None,
        "language_updated_at": None,
        "language_version": 0,
    }

    context.reader.assert_called_once_with(
        context.db,
        organization_id=context.organization_id,
        employee_id=context.employee_id,
        conversation_id=context.conversation_id,
    )

    context.db.commit.assert_not_called()


def test_patch_language(context):

    response = context.client.patch(
        context.url,
        json=context.payload,
    )

    assert response.status_code == 200

    body = response.json()

    assert body["preferred_language"] == "te"
    assert body["language_source"] == "explicit"
    assert body["language_version"] == 1

    context.writer.assert_called_once_with(
        context.db,
        organization_id=context.organization_id,
        employee_id=context.employee_id,
        conversation_id=context.conversation_id,
        language="te",
        expected_version=0,
    )

    context.db.commit.assert_called_once()
    context.db.rollback.assert_not_called()


@pytest.mark.parametrize("method", ["GET", "PATCH"])
def test_cross_organization_denied(context, method):

    url = context.url.replace(
        str(context.organization_id),
        str(uuid4()),
    )

    response = context.client.request(
        method,
        url,
        json=context.payload,
    )

    assert response.status_code == 403

    context.employee.assert_not_called()
    context.reader.assert_not_called()
    context.writer.assert_not_called()
    context.db.commit.assert_not_called()


@pytest.mark.parametrize("method", ["GET", "PATCH"])
@pytest.mark.parametrize("code", [401, 403])
def test_authorization_dependency_denial(
    context,
    method,
    code,
):

    def deny():
        raise HTTPException(status_code=code)

    context.app.dependency_overrides[
        api.require_admin
    ] = deny

    response = context.client.request(
        method,
        context.url,
        json=context.payload,
    )

    assert response.status_code == code

    context.employee.assert_not_called()
    context.reader.assert_not_called()
    context.writer.assert_not_called()


@pytest.mark.parametrize("method", ["GET", "PATCH"])
@pytest.mark.parametrize(
    "field",
    [
        "organization_id",
        "employee_id",
        "conversation_id",
    ],
)
def test_invalid_scope_ids(context, method, field):

    url = context.url.replace(
        str(getattr(context, field)),
        "invalid-uuid",
    )

    response = context.client.request(
        method,
        url,
        json=context.payload,
    )

    assert response.status_code == 400

    context.reader.assert_not_called()
    context.writer.assert_not_called()


@pytest.mark.parametrize("method", ["GET", "PATCH"])
def test_employee_not_found(context, method):

    context.employee.side_effect = HTTPException(
        status_code=404,
        detail="AI employee not found",
    )

    response = context.client.request(
        method,
        context.url,
        json=context.payload,
    )

    assert response.status_code == 404

    context.reader.assert_not_called()
    context.writer.assert_not_called()
    context.db.commit.assert_not_called()


@pytest.mark.parametrize(
    "changes",
    [
        {"language": "fr"},
        {"language": "EN"},
        {"expected_version": -1},
        {"expected_version": True},
        {"expected_version": "0"},
        {"language_source": "automatic"},
        {"language_version": 99},
        {"conversation_language": "hi"},
    ],
)
def test_invalid_patch_payload(context, changes):

    payload = dict(context.payload)
    payload.update(changes)

    response = context.client.patch(
        context.url,
        json=payload,
    )

    assert response.status_code == 422

    context.writer.assert_not_called()
    context.db.commit.assert_not_called()


@pytest.mark.parametrize(
    "error_type,code",
    [
        (ConversationLanguageValidationError, 422),
        (ConversationLanguageNotFoundError, 404),
        (ConversationLanguageStateError, 409),
        (ConversationLanguageConflictError, 409),
        (ConversationLanguagePersistenceError, 500),
        (RuntimeError, 500),
    ],
)
def test_patch_error_mapping(
    context,
    error_type,
    code,
):

    context.writer.side_effect = error_type(
        "private-database-information"
    )

    response = context.client.patch(
        context.url,
        json=context.payload,
    )

    assert response.status_code == code

    assert "private-database-information" not in response.text

    context.db.rollback.assert_called_once()
    context.db.commit.assert_not_called()


def test_read_not_found(context):

    context.reader.side_effect = (
        ConversationLanguageNotFoundError()
    )

    response = context.client.get(context.url)

    assert response.status_code == 404

    context.db.rollback.assert_called_once()
    context.db.commit.assert_not_called()


def test_commit_failure(context):

    context.db.commit.side_effect = RuntimeError(
        "private-database-information"
    )

    response = context.client.patch(
        context.url,
        json=context.payload,
    )

    assert response.status_code == 500

    assert "private-database-information" not in response.text

    context.db.rollback.assert_called_once()


def test_invalid_response_prevents_commit(context):

    context.writer.return_value = {
        "language_version": -1,
    }

    response = context.client.patch(
        context.url,
        json=context.payload,
    )

    assert response.status_code == 500

    context.db.commit.assert_not_called()
    context.db.rollback.assert_called_once()


def test_rollback_failure_is_sanitized(context):

    context.writer.side_effect = RuntimeError(
        "private-write-information"
    )

    context.db.rollback.side_effect = RuntimeError(
        "private-rollback-information"
    )

    response = context.client.patch(
        context.url,
        json=context.payload,
    )

    assert response.status_code == 500

    assert "private-write-information" not in response.text

    assert "private-rollback-information" not in response.text

    context.db.commit.assert_not_called()


def test_openapi_language_routes(context):

    schema = context.app.openapi()

    route = (
        "/api/organizations/{organization_id}"
        "/ai-employees/{employee_id}"
        "/conversations/{conversation_id}/language"
    )

    assert "get" in schema["paths"][route]
    assert "patch" in schema["paths"][route]
