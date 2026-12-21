from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.services import customer_generation_authorization as service

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    generate_customer_credential,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
    CustomerSessionPersistenceError,
)


@pytest.fixture
def context(monkeypatch):

    identity = CustomerSessionIdentity(
        session_id=uuid4(),
        organization_id=uuid4(),
        employee_id=uuid4(),
        conversation_id=uuid4(),
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
        expires_at=datetime.now(timezone.utc)
        + timedelta(minutes=30),
    )

    token = generate_customer_credential().raw_token

    authenticate = Mock(return_value=identity)

    monkeypatch.setattr(
        service,
        "authenticate_customer_session",
        authenticate,
    )

    guard = service.CustomerGenerationAuthorization(
        identity=identity,
        token=token,
    )

    return SimpleNamespace(
        identity=identity,
        token=token,
        authenticate=authenticate,
        guard=guard,
        db=Mock(),
    )


def test_three_authorization_checkpoints(context):

    for expected in (1, 2, 3):

        context.guard(context.db)

        assert context.guard.checks == expected

    assert context.authenticate.call_count == 3

    for call in context.authenticate.call_args_list:

        assert call.args == (context.db,)

        assert call.kwargs == {
            "organization_id": context.identity.organization_id,
            "employee_id": context.identity.employee_id,
            "conversation_id": context.identity.conversation_id,
            "token": context.token,
        }


def test_fourth_checkpoint_rejected(context):

    for _ in range(3):
        context.guard(context.db)

    with pytest.raises(CustomerAuthenticationError):
        context.guard(context.db)

    assert context.authenticate.call_count == 3


@pytest.mark.parametrize("checkpoint", [1, 2, 3])
def test_revocation_at_any_checkpoint(context, checkpoint):

    context.authenticate.side_effect = (
        [context.identity] * (checkpoint - 1)
        + [CustomerAuthenticationError()]
    )

    for _ in range(checkpoint - 1):
        context.guard(context.db)

    with pytest.raises(CustomerAuthenticationError):
        context.guard(context.db)

    assert context.guard.checks == checkpoint - 1


@pytest.mark.parametrize("checkpoint", [1, 2, 3])
def test_persistence_failure_at_any_checkpoint(
    context, checkpoint,
):

    context.authenticate.side_effect = (
        [context.identity] * (checkpoint - 1)
        + [CustomerSessionPersistenceError()]
    )

    for _ in range(checkpoint - 1):
        context.guard(context.db)

    with pytest.raises(CustomerSessionPersistenceError):
        context.guard(context.db)

    assert context.guard.checks == checkpoint - 1


@pytest.mark.parametrize(
    "field",
    [
        "session_id",
        "organization_id",
        "employee_id",
        "conversation_id",
        "employee_lifecycle_version",
        "conversation_lifecycle_version",
        "expires_at",
    ],
)
def test_changed_identity_rejected(context, field):

    original = getattr(context.identity, field)

    if field == "expires_at":
        value = original + timedelta(minutes=1)

    elif field.endswith("_version"):
        value = original + 1

    else:
        value = uuid4()

    context.guard(context.db)

    context.authenticate.return_value = replace(
        context.identity,
        **{field: value},
    )

    with pytest.raises(CustomerAuthenticationError):
        context.guard(context.db)

    assert context.guard.checks == 1


@pytest.mark.parametrize(
    "token",
    [None, "", "invalid", "Bearer invalid"],
)
def test_invalid_token_rejected(context, token):

    with pytest.raises(CustomerAuthenticationError):

        service.CustomerGenerationAuthorization(
            identity=context.identity,
            token=token,
        )

    context.authenticate.assert_not_called()


@pytest.mark.parametrize(
    "revision",
    [True, -1, "2", 9223372036854775808],
)
def test_invalid_revision_rejected(context, revision):

    identity = replace(
        context.identity,
        employee_lifecycle_version=revision,
    )

    with pytest.raises(CustomerAuthenticationError):

        service.CustomerGenerationAuthorization(
            identity=identity,
            token=context.token,
        )


def test_expired_identity_rejected(context):

    identity = replace(
        context.identity,
        expires_at=datetime.now(timezone.utc)
        - timedelta(seconds=1),
    )

    with pytest.raises(CustomerAuthenticationError):

        service.CustomerGenerationAuthorization(
            identity=identity,
            token=context.token,
        )


def test_invalid_authentication_result(context):

    context.authenticate.return_value = None

    with pytest.raises(CustomerAuthenticationError):
        context.guard(context.db)


def test_token_not_exposed_in_repr(context):

    assert context.token not in repr(context.guard)
