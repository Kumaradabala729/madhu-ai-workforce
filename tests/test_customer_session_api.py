from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, MagicMock
from uuid import uuid4

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import customer_sessions as api
from app.core import customer_security as security
from app.core.security import require_admin
from app.db.session import get_db

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    generate_customer_credential,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
    IssuedCustomerSession,
    CustomerSessionPersistenceError,
)


@pytest.fixture
def context(monkeypatch):

    organization_id = uuid4()
    employee_id = uuid4()
    conversation_id = uuid4()

    identity = CustomerSessionIdentity(
        session_id=uuid4(),
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
        expires_at=(
            datetime.now(timezone.utc)
            + timedelta(minutes=60)
        ),
    )

    credential = generate_customer_credential()

    issued = IssuedCustomerSession(
        identity=identity,
        raw_token=credential.raw_token,
    )

    db = MagicMock()
    db.__enter__.return_value = db

    factory = Mock(return_value=db)

    issue = Mock(return_value=issued)
    revoke = Mock(return_value=True)
    authenticate = Mock(return_value=identity)

    monkeypatch.setattr(
        api, "issue_customer_session", issue
    )

    monkeypatch.setattr(
        api, "revoke_customer_session", revoke
    )

    monkeypatch.setattr(
        security, "authenticate_customer_session",
        authenticate,
    )

    monkeypatch.setattr(
        security, "SessionLocal", factory
    )

    admin = SimpleNamespace(
        organization_id=organization_id,
        role="admin",
    )

    app = FastAPI()
    app.include_router(api.router)

    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[require_admin] = lambda: admin

    prefix = (
        f"/api/organizations/{organization_id}"
        f"/ai-employees/{employee_id}"
        f"/conversations/{conversation_id}"
    )

    with TestClient(app) as client:

        yield SimpleNamespace(
            app=app,
            client=client,
            db=db,
            factory=factory,
            issue=issue,
            revoke=revoke,
            authenticate=authenticate,
            identity=identity,
            credential=credential,
            issued=issued,
            admin=admin,
            prefix=prefix,
            headers={
                "Authorization":
                f"Bearer {credential.raw_token}"
            },
        )


def test_admin_issues_customer_session(context):

    response = context.client.post(
        context.prefix + "/customer-sessions"
    )

    assert response.status_code == 201

    body = response.json()

    assert body["access_token"] == (
        context.credential.raw_token
    )

    assert body["token_type"] == "bearer"

    assert body["session_id"] == str(
        context.identity.session_id
    )

    assert response.headers["cache-control"] == "no-store"
    assert response.headers["pragma"] == "no-cache"

    assert set(body) == {
        "session_id",
        "organization_id",
        "employee_id",
        "conversation_id",
        "expires_at",
        "access_token",
        "token_type",
    }

    context.db.commit.assert_called_once()
    context.db.rollback.assert_not_called()

    context.issue.assert_called_once_with(
        context.db,
        organization_id=context.identity.organization_id,
        employee_id=context.identity.employee_id,
        conversation_id=context.identity.conversation_id,
    )


def test_customer_verifies_session(context):

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=context.headers,
    )

    assert response.status_code == 200

    body = response.json()

    assert set(body) == {
        "session_id",
        "organization_id",
        "employee_id",
        "conversation_id",
        "expires_at",
    }

    assert body["session_id"] == str(
        context.identity.session_id
    )

    assert response.headers["cache-control"] == "no-store"

    context.authenticate.assert_called_once_with(
        context.db,
        organization_id=context.identity.organization_id,
        employee_id=context.identity.employee_id,
        conversation_id=context.identity.conversation_id,
        token=context.credential.raw_token,
    )

    context.db.begin.assert_called_once()
    context.db.__exit__.assert_called_once()


@pytest.mark.parametrize(
    "authorization",
    [
        None,
        "",
        "Bearer",
        "Bearer invalid",
        "Basic abc123",
        "Bearer header.payload.signature",
        "Bearer mdcs_invalid",
        "Bearer mdcs_" + "B" * 43,
    ],
)
def test_invalid_customer_credentials(
    context,
    authorization,
):

    headers = (
        {}
        if authorization is None
        else {"Authorization": authorization}
    )

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=headers,
    )

    assert response.status_code == 401

    assert response.json() == {
        "detail": "Invalid customer credentials."
    }

    assert response.headers["www-authenticate"] == "Bearer"

    context.factory.assert_not_called()
    context.authenticate.assert_not_called()


def test_duplicate_authorization_headers(context):

    authorization = context.headers["Authorization"]

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=[
            ("Authorization", authorization),
            ("Authorization", authorization),
        ],
    )

    assert response.status_code == 401

    context.factory.assert_not_called()


def test_rejected_customer_session(context):

    context.authenticate.side_effect = (
        CustomerAuthenticationError()
    )

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=context.headers,
    )

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "error",
    [
        CustomerSessionPersistenceError(),
        RuntimeError("private-database-information"),
    ],
)
def test_authentication_failure_is_sanitized(
    context,
    error,
):

    context.authenticate.side_effect = error

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=context.headers,
    )

    assert response.status_code == 503

    assert response.json() == {
        "detail": "Customer authentication unavailable."
    }

    assert "private-database-information" not in response.text


@pytest.mark.parametrize("method", ["post", "delete"])
def test_admin_cross_tenant_access_rejected(
    context,
    method,
):

    context.admin.organization_id = uuid4()

    url = context.prefix + "/customer-sessions"

    if method == "delete":
        url += "/" + str(context.identity.session_id)

    response = getattr(context.client, method)(url)

    assert response.status_code == 403

    context.issue.assert_not_called()
    context.revoke.assert_not_called()
    context.db.commit.assert_not_called()


def test_unavailable_session_scope(context):

    context.issue.side_effect = (
        CustomerAuthenticationError()
    )

    response = context.client.post(
        context.prefix + "/customer-sessions"
    )

    assert response.status_code == 404

    context.db.rollback.assert_called_once()
    context.db.commit.assert_not_called()


def test_issuance_database_failure(context):

    context.issue.side_effect = RuntimeError(
        "private-database-information"
    )

    response = context.client.post(
        context.prefix + "/customer-sessions"
    )

    assert response.status_code == 503

    assert "private-database-information" not in response.text

    context.db.rollback.assert_called_once()
    context.db.commit.assert_not_called()


def test_commit_failure_does_not_release_token(context):

    context.db.commit.side_effect = RuntimeError(
        "private-commit-failure"
    )

    response = context.client.post(
        context.prefix + "/customer-sessions"
    )

    assert response.status_code == 503

    assert "access_token" not in response.json()

    assert context.credential.raw_token not in response.text

    assert "private-commit-failure" not in response.text

    context.db.rollback.assert_called_once()


@pytest.mark.parametrize(
    "field",
    [
        "organization_id",
        "employee_id",
        "conversation_id",
    ],
)
def test_mismatched_issued_scope_rejected(
    context,
    field,
):

    identity = replace(
        context.identity,
        **{field: uuid4()},
    )

    context.issue.return_value = replace(
        context.issued,
        identity=identity,
    )

    response = context.client.post(
        context.prefix + "/customer-sessions"
    )

    assert response.status_code == 503

    context.db.commit.assert_not_called()
    context.db.rollback.assert_called_once()


def test_invalid_issued_token_rejected(context):

    context.issue.return_value = replace(
        context.issued,
        raw_token="invalid",
    )

    response = context.client.post(
        context.prefix + "/customer-sessions"
    )

    assert response.status_code == 503

    context.db.commit.assert_not_called()
    context.db.rollback.assert_called_once()


@pytest.mark.parametrize("changed", [True, False])
def test_admin_revokes_session(context, changed):

    context.revoke.return_value = changed

    response = context.client.delete(
        context.prefix
        + "/customer-sessions/"
        + str(context.identity.session_id)
    )

    assert response.status_code == 204
    assert response.content == b""

    assert response.headers["cache-control"] == "no-store"

    context.db.commit.assert_called_once()

    context.revoke.assert_called_once_with(
        context.db,
        organization_id=context.identity.organization_id,
        employee_id=context.identity.employee_id,
        conversation_id=context.identity.conversation_id,
        session_id=context.identity.session_id,
    )


def test_unknown_revocation_scope(context):

    context.revoke.side_effect = (
        CustomerAuthenticationError()
    )

    response = context.client.delete(
        context.prefix
        + "/customer-sessions/"
        + str(context.identity.session_id)
    )

    assert response.status_code == 404

    context.db.rollback.assert_called_once()
    context.db.commit.assert_not_called()


def test_revocation_commit_failure(context):

    context.db.commit.side_effect = RuntimeError(
        "private-commit-failure"
    )

    response = context.client.delete(
        context.prefix
        + "/customer-sessions/"
        + str(context.identity.session_id)
    )

    assert response.status_code == 503

    assert "private-commit-failure" not in response.text

    context.db.rollback.assert_called_once()


@pytest.mark.parametrize("method", ["post", "delete"])
def test_customer_token_cannot_authorize_admin(
    context,
    method,
):

    del context.app.dependency_overrides[require_admin]

    url = context.prefix + "/customer-sessions"

    if method == "delete":
        url += "/" + str(context.identity.session_id)

    response = getattr(context.client, method)(
        url,
        headers=context.headers,
    )

    assert response.status_code in (401, 403)

    context.issue.assert_not_called()
    context.revoke.assert_not_called()
    context.db.commit.assert_not_called()


@pytest.mark.parametrize("method", ["post", "delete"])
def test_missing_admin_credentials_rejected(
    context,
    method,
):

    del context.app.dependency_overrides[require_admin]

    url = context.prefix + "/customer-sessions"

    if method == "delete":
        url += "/" + str(context.identity.session_id)

    response = getattr(context.client, method)(url)

    assert response.status_code in (401, 403)

    context.issue.assert_not_called()
    context.revoke.assert_not_called()
    context.db.commit.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "organization_id",
        "employee_id",
        "conversation_id",
    ],
)
def test_authenticated_scope_mismatch(context, field):

    context.authenticate.return_value = replace(
        context.identity,
        **{field: uuid4()},
    )

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=context.headers,
    )

    assert response.status_code == 401

    assert response.json() == {
        "detail": "Invalid customer credentials."
    }


@pytest.mark.parametrize(
    "field",
    [
        "session_id",
        "organization_id",
        "employee_id",
        "conversation_id",
    ],
)
def test_invalid_authenticated_uuid(context, field):

    context.authenticate.return_value = replace(
        context.identity,
        **{field: "invalid-uuid"},
    )

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=context.headers,
    )

    assert response.status_code == 503


@pytest.mark.parametrize(
    "field",
    [
        "employee_lifecycle_version",
        "conversation_lifecycle_version",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        -1,
        True,
        1.5,
        "2",
        9223372036854775808,
        None,
    ],
)
def test_invalid_authenticated_revision(
    context,
    field,
    value,
):

    context.authenticate.return_value = replace(
        context.identity,
        **{field: value},
    )

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=context.headers,
    )

    assert response.status_code == 503


@pytest.mark.parametrize("offset", [-60, 0])
def test_authenticated_expired_identity(context, offset):

    context.authenticate.return_value = replace(
        context.identity,
        expires_at=(
            datetime.now(timezone.utc)
            + timedelta(seconds=offset)
        ),
    )

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=context.headers,
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "expiry",
    [
        None,
        "invalid",
        datetime(2026, 12, 15),
    ],
)
def test_invalid_authenticated_expiry(context, expiry):

    context.authenticate.return_value = replace(
        context.identity,
        expires_at=expiry,
    )

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=context.headers,
    )

    assert response.status_code == 503


@pytest.mark.parametrize(
    "identity",
    [
        None,
        {},
        "invalid",
        SimpleNamespace(),
    ],
)
def test_invalid_authenticated_identity(context, identity):

    context.authenticate.return_value = identity

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=context.headers,
    )

    assert response.status_code == 503


def test_authentication_transaction_exit_failure(context):

    context.db.begin.return_value.__exit__.side_effect = (
        RuntimeError("private-transaction-information")
    )

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=context.headers,
    )

    assert response.status_code == 503

    assert "private-transaction-information" not in response.text


def test_authentication_session_exit_failure(context):

    context.db.__exit__.side_effect = RuntimeError(
        "private-session-information"
    )

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=context.headers,
    )

    assert response.status_code == 503

    assert "private-session-information" not in response.text


from app.core import security as admin_security


@pytest.fixture
def jwt_context(context, monkeypatch):

    del context.app.dependency_overrides[require_admin]

    user_id = str(uuid4())

    context.admin.id = user_id

    lookup = Mock(return_value=context.admin)

    monkeypatch.setattr(
        admin_security,
        "get_user_by_id",
        lookup,
    )

    token = admin_security.create_access_token(
        user_id=user_id,
        expires_minutes=5,
    )

    context.user_id = user_id
    context.user_lookup = lookup
    context.admin_token = token

    context.admin_headers = {
        "Authorization": f"Bearer {token}"
    }

    return context


def _admin_endpoint(context, method):

    url = context.prefix + "/customer-sessions"

    if method == "delete":
        url += "/" + str(context.identity.session_id)

    return url


@pytest.mark.parametrize(
    "method, expected_status",
    [
        ("post", 201),
        ("delete", 204),
    ],
)
def test_real_admin_jwt_authorization(
    jwt_context,
    method,
    expected_status,
):

    context = jwt_context

    response = getattr(context.client, method)(
        _admin_endpoint(context, method),
        headers=context.admin_headers,
    )

    assert response.status_code == expected_status

    context.user_lookup.assert_called_once_with(
        context.db,
        context.user_id,
    )

    context.db.commit.assert_called_once()

    if method == "post":
        context.issue.assert_called_once()
        context.revoke.assert_not_called()
    else:
        context.revoke.assert_called_once()
        context.issue.assert_not_called()


@pytest.mark.parametrize("method", ["post", "delete"])
@pytest.mark.parametrize(
    "role",
    ["member", "user", "viewer", None],
)
def test_real_jwt_non_admin_rejected(
    jwt_context,
    method,
    role,
):

    context = jwt_context
    context.admin.role = role

    response = getattr(context.client, method)(
        _admin_endpoint(context, method),
        headers=context.admin_headers,
    )

    assert response.status_code == 403

    assert response.json() == {
        "detail": "Admin access required"
    }

    context.issue.assert_not_called()
    context.revoke.assert_not_called()
    context.db.commit.assert_not_called()


@pytest.mark.parametrize("method", ["post", "delete"])
def test_real_jwt_cross_tenant_rejected(
    jwt_context,
    method,
):

    context = jwt_context
    context.admin.organization_id = uuid4()

    response = getattr(context.client, method)(
        _admin_endpoint(context, method),
        headers=context.admin_headers,
    )

    assert response.status_code == 403

    context.issue.assert_not_called()
    context.revoke.assert_not_called()
    context.db.commit.assert_not_called()


@pytest.mark.parametrize("method", ["post", "delete"])
def test_expired_admin_jwt_rejected(
    jwt_context,
    method,
):

    context = jwt_context

    token = admin_security.jwt.encode(
        {
            "sub": context.user_id,
            "exp": datetime.now(timezone.utc) - timedelta(minutes=5),
        },
        admin_security.settings.jwt_secret_key,
        algorithm=admin_security.settings.jwt_algorithm,
    )

    response = getattr(context.client, method)(
        _admin_endpoint(context, method),
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 401

    context.user_lookup.assert_not_called()
    context.issue.assert_not_called()
    context.revoke.assert_not_called()
    context.db.commit.assert_not_called()


@pytest.mark.parametrize("method", ["post", "delete"])
def test_tampered_admin_jwt_rejected(
    jwt_context,
    method,
):

    context = jwt_context

    parts = context.admin_token.split(".")

    signature = parts[2]

    replacement = (
        "A" if signature[0] != "A" else "B"
    )

    parts[2] = replacement + signature[1:]

    tampered = ".".join(parts)

    response = getattr(context.client, method)(
        _admin_endpoint(context, method),
        headers={"Authorization": f"Bearer {tampered}"},
    )

    assert response.status_code == 401

    context.user_lookup.assert_not_called()
    context.issue.assert_not_called()
    context.revoke.assert_not_called()
    context.db.commit.assert_not_called()


@pytest.mark.parametrize("method", ["post", "delete"])
def test_deleted_admin_user_rejected(
    jwt_context,
    method,
):

    context = jwt_context

    context.user_lookup.return_value = None

    response = getattr(context.client, method)(
        _admin_endpoint(context, method),
        headers=context.admin_headers,
    )

    assert response.status_code == 401

    context.issue.assert_not_called()
    context.revoke.assert_not_called()
    context.db.commit.assert_not_called()


def test_admin_jwt_cannot_authenticate_as_customer(
    jwt_context,
):

    context = jwt_context

    response = context.client.get(
        context.prefix + "/customer-session",
        headers=context.admin_headers,
    )

    assert response.status_code == 401

    context.factory.assert_not_called()
    context.authenticate.assert_not_called()


@pytest.mark.parametrize("method", ["post", "delete"])
def test_customer_token_rejected_by_real_jwt_chain(
    jwt_context,
    method,
):

    context = jwt_context

    response = getattr(context.client, method)(
        _admin_endpoint(context, method),
        headers=context.headers,
    )

    assert response.status_code == 401

    context.user_lookup.assert_not_called()
    context.issue.assert_not_called()
    context.revoke.assert_not_called()
    context.db.commit.assert_not_called()


@pytest.mark.parametrize("method", ["post", "delete"])
def test_admin_role_change_invalidates_access(
    jwt_context,
    method,
):

    context = jwt_context

    context.admin.role = "member"

    response = getattr(context.client, method)(
        _admin_endpoint(context, method),
        headers=context.admin_headers,
    )

    assert response.status_code == 403

    context.user_lookup.assert_called_once()

    context.issue.assert_not_called()
    context.revoke.assert_not_called()
    context.db.commit.assert_not_called()
