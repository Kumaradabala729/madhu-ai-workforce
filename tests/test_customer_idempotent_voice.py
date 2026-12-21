"""Idempotent customer voice execution regression."""

from datetime import datetime, timedelta, timezone
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.schemas.voice import STTRequest

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services import customer_idempotent_voice as service


@pytest.fixture
def context():

    now = datetime.now(timezone.utc)

    scope = {
        "organization_id": uuid4(),
        "employee_id": uuid4(),
        "conversation_id": uuid4(),
    }

    request = STTRequest(
        audio_data=b"sample-audio",
        audio_format="wav",
        language="en",
    )

    key = "idempotent-voice-test-12345"

    identity = CustomerSessionIdentity(
        session_id=uuid4(),
        **scope,
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
        expires_at=now + timedelta(minutes=30),
    )

    ownership = service.CustomerOperationOwnership(
        operation_id=uuid4(),
        execution_id=uuid4(),
        identity=identity,
        fingerprint=service.build_operation_fingerprint(
            idempotency_key=key,
            request=request,
        ),
    )

    payload = CustomerVoiceGeneratedResponse(
        conversation_id=identity.conversation_id,
        message_id=uuid4(),
        language="en",
        message="Welcome to our Python course.",
        created_at=now,
    )

    reserved = service.CustomerOperationStart(
        reservation=service.CustomerOperationReservation(
            status="reserved",
            operation_id=ownership.operation_id,
            ownership=ownership,
        ),
    )

    completed = service.CustomerOperationStart(
        reservation=service.CustomerOperationReservation(
            status="completed",
            operation_id=ownership.operation_id,
        ),
        replay=payload,
    )

    executor = Mock(return_value=payload)

    voice = service.IdempotentCustomerVoiceService(
        executor=executor,
    )

    begin = Mock(
        side_effect=[reserved, completed]
    )

    voice._coordinator.begin = begin

    arguments = {
        **scope,
        "token": "internal-test-token",
        "idempotency_key": key,
        "request": request,
    }

    return SimpleNamespace(
        voice=voice,
        begin=begin,
        executor=executor,
        ownership=ownership,
        payload=payload,
        reserved=reserved,
        completed=completed,
        arguments=arguments,
    )


def execute(context):

    return context.voice.process(
        **context.arguments,
    )


def test_new_operation_completed(context):

    result = execute(context)

    assert result.status == "completed"
    assert result.payload == context.payload
    assert result.replayed is False

    assert context.begin.call_count == 2

    context.executor.assert_called_once()

    assert (
        context.executor.call_args.kwargs["ownership"]
        == context.ownership
    )


def test_completed_operation_replayed(context):

    context.begin.side_effect = None
    context.begin.return_value = context.completed

    result = execute(context)

    assert result.status == "completed"
    assert result.replayed is True
    assert result.payload == context.payload

    context.executor.assert_not_called()


@pytest.mark.parametrize(
    "status",
    ["processing", "failed", "recovery_required"],
)
def test_duplicate_operation_not_executed(context, status):

    context.begin.side_effect = None

    context.begin.return_value = (
        service.CustomerOperationStart(
            reservation=service.CustomerOperationReservation(
                status=status,
                operation_id=context.ownership.operation_id,
            ),
        )
    )

    result = execute(context)

    assert result.status == status
    assert result.payload is None

    context.executor.assert_not_called()


def test_missing_ownership_rejected(context):

    context.begin.side_effect = None

    context.begin.return_value = replace(
        context.reserved,
        reservation=replace(
            context.reserved.reservation,
            ownership=None,
        ),
    )

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        execute(context)

    context.executor.assert_not_called()


def test_wrong_fingerprint_rejected(context):

    wrong = replace(
        context.ownership,
        fingerprint=replace(
            context.ownership.fingerprint,
            request_fingerprint="0" * 64,
        ),
    )

    context.begin.side_effect = None

    context.begin.return_value = replace(
        context.reserved,
        reservation=replace(
            context.reserved.reservation,
            ownership=wrong,
        ),
    )

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        execute(context)

    context.executor.assert_not_called()


def test_executor_failure_not_retried(context):

    context.executor.side_effect = RuntimeError(
        "execution interrupted"
    )

    with pytest.raises(RuntimeError):
        execute(context)

    context.executor.assert_called_once()
    context.begin.assert_called_once()


def test_uncommitted_response_rejected(context):

    context.begin.side_effect = [
        context.reserved,
        service.CustomerOperationStart(
            reservation=service.CustomerOperationReservation(
                status="processing",
                operation_id=context.ownership.operation_id,
            ),
        ),
    ]

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        execute(context)


def test_changed_committed_response_rejected(context):

    changed = context.payload.model_copy(
        update={"message": "Different response"}
    )

    context.begin.side_effect = [
        context.reserved,
        replace(
            context.completed,
            replay=changed,
        ),
    ]

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        execute(context)


def test_invalid_executor_response_rejected(context):

    context.executor.return_value = {
        "private": "unexpected response",
    }

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        execute(context)


def test_payload_hidden_from_repr(context):

    result = execute(context)

    assert context.payload.message not in repr(result)
    assert context.arguments["token"] not in repr(result)


def test_invalid_executor_rejected():

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        service.IdempotentCustomerVoiceService(
            executor=None,
        )

def test_connected_factory_uses_owned_executor():

    from app.services.customer_voice_orchestration import (
        CustomerVoiceOrchestration,
    )

    voice = Mock()
    factory = Mock()

    pipeline = (
        service.create_idempotent_customer_voice_service(
            voice_service=voice,
            session_factory=factory,
        )
    )

    executor = pipeline._executor
    orchestration = executor.__self__

    assert type(orchestration) is CustomerVoiceOrchestration

    assert executor.__name__ == "execute_owned"

    assert orchestration._voice_service is voice

    assert orchestration._session_factory is factory

    assert pipeline._coordinator._session_factory is factory


def test_connected_factory_executes_and_replays(
    context,
    monkeypatch,
):

    from app.services.customer_voice_orchestration import (
        CustomerVoiceOrchestration,
        CustomerVoiceOutcome,
    )

    factory = Mock()
    voice = Mock()

    process = Mock(
        return_value=CustomerVoiceOutcome(
            status="generated",
            generation=context.payload,
        )
    )

    monkeypatch.setattr(
        CustomerVoiceOrchestration,
        "process",
        process,
    )

    pipeline = (
        service.create_idempotent_customer_voice_service(
            voice_service=voice,
            session_factory=factory,
        )
    )

    begin = Mock(
        side_effect=[
            context.reserved,
            context.completed,
            context.completed,
        ]
    )

    pipeline._coordinator.begin = begin

    first = pipeline.process(**context.arguments)

    second = pipeline.process(**context.arguments)

    assert first.status == "completed"
    assert first.replayed is False

    assert second.status == "completed"
    assert second.replayed is True

    assert first.payload == second.payload

    assert first.operation_id == second.operation_id

    process.assert_called_once()

    assert (
        process.call_args.kwargs["ownership"]
        == context.ownership
    )

    assert begin.call_count == 3


def test_connected_factory_blocks_duplicate_processing(
    context,
    monkeypatch,
):

    from app.services.customer_voice_orchestration import (
        CustomerVoiceOrchestration,
    )

    process = Mock()

    monkeypatch.setattr(
        CustomerVoiceOrchestration,
        "process",
        process,
    )

    pipeline = (
        service.create_idempotent_customer_voice_service(
            voice_service=Mock(),
            session_factory=Mock(),
        )
    )

    pipeline._coordinator.begin = Mock(
        return_value=service.CustomerOperationStart(
            reservation=service.CustomerOperationReservation(
                status="processing",
                operation_id=context.ownership.operation_id,
            ),
        )
    )

    outcome = pipeline.process(**context.arguments)

    assert outcome.status == "processing"
    assert outcome.payload is None

    process.assert_not_called()


def test_connected_factory_rejects_invalid_session_factory():

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):

        service.create_idempotent_customer_voice_service(
            session_factory="invalid",
        )
