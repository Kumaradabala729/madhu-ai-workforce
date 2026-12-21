
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.services import customer_confirmation_admission as service

from app.services.customer_credentials import (
    CustomerAuthenticationError,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services.customer_voice_rate_limit import (
    CustomerRateLimitAdmission,
    CustomerRateLimitError,
)


@pytest.fixture
def context(monkeypatch):

    events = []

    scope = {
        "organization_id": uuid4(),
        "employee_id": uuid4(),
        "conversation_id": uuid4(),
    }

    identity = CustomerSessionIdentity(
        session_id=uuid4(),
        **scope,
        employee_lifecycle_version=0,
        conversation_lifecycle_version=0,
        expires_at=(
            datetime.now(timezone.utc)
            + timedelta(minutes=10)
        ),
    )

    configuration = SimpleNamespace(
        customer_confirmation_session_rate_limit=10,
        customer_confirmation_organization_rate_limit=60,
        customer_confirmation_db_lock_timeout_ms=2000,
        customer_confirmation_db_statement_timeout_ms=5000,
    )

    db = Mock()

    @contextmanager
    def transaction():

        events.append("begin")

        try:

            yield

        except BaseException:

            events.append("rollback")
            raise

        else:

            events.append("commit")

    db.begin.side_effect = transaction

    @contextmanager
    def factory():

        events.append("open")

        try:

            yield db

        finally:

            events.append("close")

    def authenticate(*args, **kwargs):

        events.append("authenticate")

        return identity

    def admit(*args, **kwargs):

        events.append("admit")

        return CustomerRateLimitAdmission(
            window_start=60,
            organization_count=1,
            session_count=1,
        )

    auth = Mock(side_effect=authenticate)
    admission = Mock(side_effect=admit)
    token_validation = Mock()

    monkeypatch.setattr(
        service,
        "authenticate_customer_session",
        auth,
    )

    monkeypatch.setattr(
        service,
        "admit_customer_confirmation_request",
        admission,
    )

    monkeypatch.setattr(
        service,
        "hash_customer_token",
        token_validation,
    )

    def run():

        return service.admit_authenticated_customer_confirmation(
            **scope,
            token="synthetic-test-token",
            session_factory=factory,
            configuration=configuration,
        )

    return SimpleNamespace(
        run=run,
        db=db,
        scope=scope,
        identity=identity,
        configuration=configuration,
        events=events,
        auth=auth,
        admission=admission,
        token_validation=token_validation,
    )


def test_admission_commits_before_return(context):

    result = context.run()

    assert result == context.identity

    assert context.events == [
        "open",
        "begin",
        "authenticate",
        "admit",
        "commit",
        "close",
    ]

    context.admission.assert_called_once_with(
        context.db,
        organization_id=context.scope["organization_id"],
        session_id=context.identity.session_id,
        session_limit=10,
        organization_limit=60,
    )


def test_transaction_local_timeouts(context):

    context.run()

    calls = context.db.execute.call_args_list

    assert len(calls) == 2

    assert "lock_timeout" in str(calls[0].args[0])
    assert "statement_timeout" in str(calls[1].args[0])

    assert calls[0].args[1] == {"value": "2000ms"}
    assert calls[1].args[1] == {"value": "5000ms"}

    assert ", true)" in str(calls[0].args[0])
    assert ", true)" in str(calls[1].args[0])


def test_authentication_failure_rolls_back(context):

    context.auth.side_effect = CustomerAuthenticationError()

    with pytest.raises(CustomerAuthenticationError):

        context.run()

    context.admission.assert_not_called()

    assert "rollback" in context.events
    assert "commit" not in context.events


def test_rate_limit_failure_rolls_back(context):

    context.admission.side_effect = CustomerRateLimitError(25)

    with pytest.raises(CustomerRateLimitError) as error:

        context.run()

    assert error.value.retry_after == 25
    assert "rollback" in context.events
    assert "commit" not in context.events


def test_invalid_admission_result_rolls_back(context):

    context.admission.side_effect = None
    context.admission.return_value = object()

    with pytest.raises(
        service.CustomerConfirmationAdmissionError
    ):

        context.run()

    assert "rollback" in context.events
    assert "commit" not in context.events


def test_database_failure_sanitized(context):

    context.db.execute.side_effect = RuntimeError(
        "private-database-information"
    )

    with pytest.raises(
        service.CustomerConfirmationAdmissionError
    ) as error:

        context.run()

    assert "private-database" not in str(error.value)

    context.auth.assert_not_called()
    context.admission.assert_not_called()

    assert "rollback" in context.events


@pytest.mark.parametrize(
    "lock_timeout, statement_timeout",
    [
        (True, 5000),
        (99, 5000),
        (10001, 20000),
        (2000, 999),
        (2000, 30001),
        (6000, 5000),
        (2000, True),
    ],
)
def test_invalid_timeout_configuration(
    context,
    lock_timeout,
    statement_timeout,
):

    context.configuration.customer_confirmation_db_lock_timeout_ms = (
        lock_timeout
    )

    context.configuration.customer_confirmation_db_statement_timeout_ms = (
        statement_timeout
    )

    with pytest.raises(
        service.CustomerConfirmationAdmissionError
    ):

        context.run()

    context.db.execute.assert_not_called()
    context.auth.assert_not_called()
    context.admission.assert_not_called()


def test_invalid_token_rejected_before_database(context):

    context.token_validation.side_effect = (
        CustomerAuthenticationError()
    )

    with pytest.raises(CustomerAuthenticationError):

        context.run()

    assert context.events == []
    context.auth.assert_not_called()
    context.admission.assert_not_called()
