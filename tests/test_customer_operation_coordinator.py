"""Customer operation coordinator regression."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, MagicMock
from uuid import uuid4

import pytest

from app.schemas.voice import STTRequest

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services.customer_operation_fingerprint import (
    build_operation_fingerprint,
)

from app.services import customer_operation_coordinator as service


@pytest.fixture
def context(monkeypatch):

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

    key = "customer-operation-test-12345"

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
        fingerprint=build_operation_fingerprint(
            idempotency_key=key,
            request=request,
        ),
    )

    reservation = service.CustomerOperationReservation(
        status="reserved",
        operation_id=ownership.operation_id,
        ownership=ownership,
    )

    payload = CustomerVoiceGeneratedResponse(
        conversation_id=identity.conversation_id,
        message_id=uuid4(),
        language="en",
        message="Welcome to our Python course.",
        created_at=now,
    )

    db = MagicMock()

    session = MagicMock()
    session.__enter__.return_value = db

    factory = Mock(return_value=session)

    reserve = Mock(return_value=reservation)
    replay = Mock(return_value=payload)

    monkeypatch.setattr(
        service,
        "reserve_customer_operation",
        reserve,
    )

    monkeypatch.setattr(
        service,
        "replay_customer_operation",
        replay,
    )

    coordinator = service.CustomerOperationCoordinator(
        session_factory=factory,
    )

    arguments = {
        **scope,
        "token": "internal-test-token",
        "idempotency_key": key,
        "request": request,
    }

    return SimpleNamespace(
        coordinator=coordinator,
        arguments=arguments,
        ownership=ownership,
        reservation=reservation,
        payload=payload,
        reserve=reserve,
        replay=replay,
        db=db,
        session=session,
        factory=factory,
    )


def begin(context):

    return context.coordinator.begin(
        **context.arguments,
    )


def test_new_operation(context):

    outcome = begin(context)

    assert outcome.reservation == context.reservation
    assert outcome.replay is None

    context.reserve.assert_called_once_with(
        context.db,
        **context.arguments,
    )

    context.replay.assert_not_called()

    context.db.begin.assert_called_once()

    context.db.begin.return_value.__exit__.assert_called_once_with(
        None, None, None,
    )

    context.session.__exit__.assert_called_once_with(
        None, None, None,
    )


@pytest.mark.parametrize(
    "status",
    [
        "processing",
        "failed",
    ],
)
def test_duplicate_not_reexecuted(context, status):

    context.reserve.return_value = (
        service.CustomerOperationReservation(
            status=status,
            operation_id=context.ownership.operation_id,
        )
    )

    outcome = begin(context)

    assert outcome.reservation.status == status
    assert outcome.reservation.ownership is None
    assert outcome.replay is None

    context.replay.assert_not_called()


def test_completed_operation_replayed(context):

    context.reserve.return_value = (
        service.CustomerOperationReservation(
            status="completed",
            operation_id=context.ownership.operation_id,
        )
    )

    outcome = begin(context)

    assert outcome.replay is context.payload

    context.replay.assert_called_once_with(
        context.db,
        operation_id=context.ownership.operation_id,
        **context.arguments,
    )


def test_invalid_reservation_rejected(context):

    context.reserve.return_value = None

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        begin(context)

    context.replay.assert_not_called()


def test_missing_ownership_rejected(context):

    context.reserve.return_value = (
        service.CustomerOperationReservation(
            status="reserved",
            operation_id=context.ownership.operation_id,
        )
    )

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        begin(context)


def test_wrong_operation_ownership_rejected(context):

    context.reserve.return_value = (
        service.CustomerOperationReservation(
            status="reserved",
            operation_id=uuid4(),
            ownership=context.ownership,
        )
    )

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        begin(context)


def test_duplicate_ownership_rejected(context):

    context.reserve.return_value = (
        service.CustomerOperationReservation(
            status="processing",
            operation_id=context.ownership.operation_id,
            ownership=context.ownership,
        )
    )

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        begin(context)


def test_invalid_replay_rejected(context):

    context.reserve.return_value = (
        service.CustomerOperationReservation(
            status="completed",
            operation_id=context.ownership.operation_id,
        )
    )

    context.replay.return_value = {
        "private": "unexpected-response",
    }

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        begin(context)


def test_reservation_failure_closes_transaction(context):

    error = service.CustomerOperationPersistenceError()

    context.reserve.side_effect = error

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):
        begin(context)

    arguments = (
        context.db.begin.return_value.__exit__
        .call_args.args
    )

    assert arguments[0] is type(error)
    assert arguments[1] is error

    context.session.__exit__.assert_called_once()

    context.replay.assert_not_called()


def test_invalid_session_factory():

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):

        service.CustomerOperationCoordinator(
            session_factory="invalid",
        )

@pytest.mark.parametrize(
    "status",
    ["failed", "processing", "completed"],
)
def test_recovery_coordinator_outcomes(
    context,
    monkeypatch,
    status,
):

    operation_id = context.ownership.operation_id

    context.reserve.return_value = (
        service.CustomerOperationReservation(
            status="recovery_required",
            operation_id=operation_id,
        )
    )

    recovered = service.CustomerOperationReservation(
        status=status,
        operation_id=operation_id,
    )

    recovery = Mock(return_value=recovered)

    monkeypatch.setattr(
        service,
        "recover_interrupted_customer_operation",
        recovery,
    )

    outcome = begin(context)

    assert outcome.reservation == recovered
    assert outcome.reservation.ownership is None

    recovery.assert_called_once_with(
        context.db,
        operation_id=operation_id,
        **context.arguments,
    )

    if status == "completed":

        assert outcome.replay == context.payload

        context.replay.assert_called_once_with(
            context.db,
            operation_id=operation_id,
            **context.arguments,
        )

    else:

        assert outcome.replay is None
        context.replay.assert_not_called()

    context.db.begin.assert_called_once()

    context.db.begin.return_value.__exit__.assert_called_once_with(
        None, None, None,
    )


@pytest.mark.parametrize(
    "variant",
    [
        "invalid_type",
        "wrong_id",
        "ownership",
        "reserved",
        "recovery_required",
    ],
)
def test_invalid_recovery_result_rejected(
    context,
    monkeypatch,
    variant,
):

    operation_id = context.ownership.operation_id

    context.reserve.return_value = (
        service.CustomerOperationReservation(
            status="recovery_required",
            operation_id=operation_id,
        )
    )

    values = {
        "status": "failed",
        "operation_id": operation_id,
    }

    if variant == "wrong_id":
        values["operation_id"] = uuid4()

    elif variant == "ownership":
        values["ownership"] = context.ownership

    elif variant in ("reserved", "recovery_required"):
        values["status"] = variant

    recovered = (
        None
        if variant == "invalid_type"
        else service.CustomerOperationReservation(**values)
    )

    monkeypatch.setattr(
        service,
        "recover_interrupted_customer_operation",
        Mock(return_value=recovered),
    )

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):

        begin(context)

    context.replay.assert_not_called()


def test_recovery_failure_rolls_back(
    context,
    monkeypatch,
):

    context.reserve.return_value = (
        service.CustomerOperationReservation(
            status="recovery_required",
            operation_id=context.ownership.operation_id,
        )
    )

    error = service.CustomerOperationPersistenceError()

    monkeypatch.setattr(
        service,
        "recover_interrupted_customer_operation",
        Mock(side_effect=error),
    )

    with pytest.raises(
        service.CustomerOperationPersistenceError
    ):

        begin(context)

    assert (
        context.db.begin.return_value.__exit__
        .call_args.args[1] is error
    )

    context.replay.assert_not_called()
