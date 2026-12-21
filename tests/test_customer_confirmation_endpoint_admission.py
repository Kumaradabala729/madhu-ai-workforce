
from unittest.mock import Mock
from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.db.session import get_db

from app.api import customer_language_confirmations as api

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    generate_customer_credential,
)

from app.services.customer_voice_rate_limit import (
    CustomerRateLimitError,
)

from app.services.customer_voice_pre_auth import (
    CustomerVoicePreAuthLimiter,
)

from app.services.customer_voice_capacity import (
    CustomerVoiceCapacity,
)


@pytest.fixture
def context(monkeypatch):

    db = Mock()
    admission = Mock()
    configure = Mock()
    consume = Mock()
    decline = Mock()

    capacity = CustomerVoiceCapacity(limit=1)

    monkeypatch.setattr(
        api,
        "confirmation_capacity",
        capacity,
    )

    monkeypatch.setattr(
        api,
        "confirmation_pre_auth",
        CustomerVoicePreAuthLimiter(
            client_limit=30,
            global_limit=180,
        ),
    )

    monkeypatch.setattr(
        api,
        "admit_authenticated_customer_confirmation",
        admission,
    )

    monkeypatch.setattr(
        api,
        "configure_confirmation_transaction",
        configure,
    )

    monkeypatch.setattr(
        api,
        "consume_language_confirmation",
        consume,
    )

    monkeypatch.setattr(
        api,
        "decline_language_confirmation",
        decline,
    )

    scope = {
        "organization_id": uuid4(),
        "employee_id": uuid4(),
        "conversation_id": uuid4(),
    }

    confirmation_id = uuid4()

    token = generate_customer_credential().raw_token

    prefix = (
        f"/api/organizations/{scope['organization_id']}"
        f"/ai-employees/{scope['employee_id']}"
        f"/conversations/{scope['conversation_id']}"
        f"/customer-language-confirmations/{confirmation_id}"
    )

    previous = dict(app.dependency_overrides)

    def override_db():

        yield db

    app.dependency_overrides[get_db] = override_db

    try:

        with TestClient(app) as client:

            yield {
                "client": client,
                "db": db,
                "admission": admission,
                "configure": configure,
                "consume": consume,
                "decline": decline,
                "capacity": capacity,
                "scope": scope,
                "token": token,
                "prefix": prefix,
            }

    finally:

        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


def post(context, action):

    return context["client"].post(
        context["prefix"] + "/" + action,
        headers={
            "Authorization": (
                "Bearer " + context["token"]
            ),
        },
    )


@pytest.mark.parametrize("action", ["confirm", "decline"])
@pytest.mark.parametrize(
    "failure, expected_status",
    [
        ("authentication", 401),
        ("rate_limit", 429),
        ("database", 503),
    ],
)
def test_admission_failure_blocks_operation(
    context,
    action,
    failure,
    expected_status,
):

    errors = {
        "authentication": CustomerAuthenticationError(),
        "rate_limit": CustomerRateLimitError(25),
        "database": RuntimeError(
            "private-database-information"
        ),
    }

    context["admission"].side_effect = errors[failure]

    response = post(context, action)

    assert response.status_code == expected_status

    assert response.headers["cache-control"] == "no-store"
    assert response.headers["pragma"] == "no-cache"

    assert "private-database" not in response.text
    assert context["token"] not in response.text

    if failure == "rate_limit":

        assert response.headers["retry-after"] == "25"

    context["admission"].assert_called_once_with(
        **context["scope"],
        token=context["token"],
    )

    context["configure"].assert_not_called()
    context["consume"].assert_not_called()
    context["decline"].assert_not_called()

    context["db"].commit.assert_not_called()

    with context["capacity"].acquire():

        pass


@pytest.mark.parametrize("action", ["confirm", "decline"])
def test_timeout_configuration_failure_blocks_operation(
    context,
    action,
):

    context["configure"].side_effect = RuntimeError(
        "private-timeout-information"
    )

    response = post(context, action)

    assert response.status_code == 503

    assert "private-timeout" not in response.text

    context["admission"].assert_called_once()

    context["configure"].assert_called_once_with(
        context["db"]
    )

    context["consume"].assert_not_called()
    context["decline"].assert_not_called()

    context["db"].commit.assert_not_called()
    context["db"].rollback.assert_called()

    with context["capacity"].acquire():

        pass


@pytest.mark.parametrize("action", ["confirm", "decline"])
def test_admission_precedes_operation(
    context,
    action,
):

    events = []

    def admit(**kwargs):

        events.append("admission_committed")

    def configure(db):

        events.append("timeouts_configured")

    def operation(*args, **kwargs):

        events.append("operation_started")

        raise RuntimeError(
            "private-operation-information"
        )

    context["admission"].side_effect = admit
    context["configure"].side_effect = configure

    selected = (
        context["consume"]
        if action == "confirm"
        else context["decline"]
    )

    other = (
        context["decline"]
        if action == "confirm"
        else context["consume"]
    )

    selected.side_effect = operation

    response = post(context, action)

    assert response.status_code == 503

    assert events == [
        "admission_committed",
        "timeouts_configured",
        "operation_started",
    ]

    selected.assert_called_once()
    other.assert_not_called()

    context["db"].commit.assert_not_called()
    context["db"].rollback.assert_called()

    assert "private-operation" not in response.text

    with context["capacity"].acquire():

        pass
