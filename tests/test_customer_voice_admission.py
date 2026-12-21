from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from dataclasses import replace
from uuid import uuid4

import pytest

from app.services import customer_voice_admission as service

from app.services.customer_credentials import (
    generate_customer_credential,
)


@pytest.fixture
def context(monkeypatch):

    scope = {
        "organization_id": uuid4(),
        "employee_id": uuid4(),
        "conversation_id": uuid4(),
    }

    identity = service.CustomerSessionIdentity(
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
        customer_voice_api_enabled=True,
        voice_enabled=True,
        voice_stt_enabled=True,
        voice_stt_provider="multilingual",
        customer_voice_db_lock_timeout_ms=2000,
        customer_voice_db_statement_timeout_ms=5000,
        customer_voice_session_rate_limit=6,
        customer_voice_organization_rate_limit=30,
    )

    factory = MagicMock()

    db = factory.return_value.__enter__.return_value

    authenticate = MagicMock(
        return_value=identity
    )

    rate_limit = MagicMock(
        return_value=service.CustomerRateLimitAdmission(
            window_start=60,
            organization_count=1,
            session_count=1,
        )
    )

    monkeypatch.setattr(
        service,
        "authenticate_customer_session",
        authenticate,
    )

    monkeypatch.setattr(
        service,
        "admit_customer_voice_request",
        rate_limit,
    )

    return SimpleNamespace(
        scope=scope,
        identity=identity,
        configuration=configuration,
        factory=factory,
        db=db,
        authenticate=authenticate,
        rate_limit=rate_limit,
        token=generate_customer_credential().raw_token,
    )


def admit(context):

    return service.admit_authenticated_customer_voice(
        **context.scope,
        token=context.token,
        configuration=context.configuration,
        session_factory=context.factory,
    )


def test_successful_admission(context):

    assert admit(context) == context.identity

    context.authenticate.assert_called_once_with(
        context.db,
        **context.scope,
        token=context.token,
    )

    context.rate_limit.assert_called_once_with(
        context.db,
        organization_id=context.scope["organization_id"],
        session_id=context.identity.session_id,
        session_limit=6,
        organization_limit=30,
    )

    transaction = context.db.begin.return_value

    transaction.__exit__.assert_called_once_with(
        None, None, None
    )


def test_transaction_local_timeouts(context):

    admit(context)

    calls = context.db.execute.call_args_list

    assert len(calls) == 2

    assert "lock_timeout" in str(calls[0].args[0])
    assert calls[0].args[1] == {"value": "2000ms"}

    assert "statement_timeout" in str(calls[1].args[0])
    assert calls[1].args[1] == {"value": "5000ms"}

    assert "true" in str(calls[0].args[0])
    assert "true" in str(calls[1].args[0])


@pytest.mark.parametrize(
    "flag",
    [
        "customer_voice_api_enabled",
        "voice_enabled",
        "voice_stt_enabled",
    ],
)
def test_disabled_feature_blocks_database(context, flag):

    setattr(context.configuration, flag, False)

    with pytest.raises(service.CustomerVoiceDisabledError):

        admit(context)

    context.factory.assert_not_called()


def test_non_multilingual_provider_rejected(context):

    context.configuration.voice_stt_provider = "faster_whisper"

    with pytest.raises(service.CustomerVoiceDisabledError):

        admit(context)

    context.factory.assert_not_called()


def test_invalid_token_rejected_before_database(context):

    context.token = "invalid"

    with pytest.raises(service.CustomerAuthenticationError):

        admit(context)

    context.factory.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "organization_id",
        "employee_id",
        "conversation_id",
    ],
)
def test_scope_mismatch_blocks_admission(context, field):

    context.authenticate.return_value = replace(
        context.identity,
        **{field: uuid4()},
    )

    with pytest.raises(service.CustomerAuthenticationError):

        admit(context)

    context.rate_limit.assert_not_called()


def test_expired_session_rejected(context):

    context.authenticate.return_value = replace(
        context.identity,
        expires_at=(
            datetime.now(timezone.utc)
            - timedelta(seconds=1)
        ),
    )

    with pytest.raises(service.CustomerAuthenticationError):

        admit(context)

    context.rate_limit.assert_not_called()


def test_rate_limit_preserves_retry_after(context):

    context.rate_limit.side_effect = (
        service.CustomerRateLimitError(25)
    )

    with pytest.raises(service.CustomerRateLimitError) as error:

        admit(context)

    assert error.value.retry_after == 25

    transaction = context.db.begin.return_value

    assert (
        transaction.__exit__.call_args.args[0]
        is service.CustomerRateLimitError
    )


def test_database_failure_sanitized(context):

    context.db.execute.side_effect = RuntimeError(
        "private-database-details"
    )

    with pytest.raises(
        service.CustomerVoiceAdmissionError
    ) as error:

        admit(context)

    assert "private-" not in str(error.value)

    context.authenticate.assert_not_called()


def test_invalid_admission_result(context):

    context.rate_limit.return_value = None

    with pytest.raises(service.CustomerVoiceAdmissionError):

        admit(context)


@pytest.mark.parametrize(
    "value",
    [0, -1, True, "2000", 10001],
)
def test_invalid_lock_timeout(context, value):

    context.configuration.customer_voice_db_lock_timeout_ms = value

    with pytest.raises(service.CustomerVoiceAdmissionError):

        admit(context)

    context.db.execute.assert_not_called()


def test_lock_timeout_cannot_exceed_statement_timeout(context):

    context.configuration.customer_voice_db_lock_timeout_ms = 6000

    with pytest.raises(service.CustomerVoiceAdmissionError):

        admit(context)

    context.db.execute.assert_not_called()


def test_rate_limit_persistence_failure(context):

    context.rate_limit.side_effect = (
        service.CustomerRateLimitPersistenceError()
    )

    with pytest.raises(service.CustomerVoiceAdmissionError):

        admit(context)


def test_commit_failure_blocks_admission(context):

    transaction = context.db.begin.return_value

    transaction.__exit__.side_effect = RuntimeError(
        "private-commit-error"
    )

    with pytest.raises(service.CustomerVoiceAdmissionError):

        admit(context)
