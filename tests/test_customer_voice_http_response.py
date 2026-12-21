import json

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from pydantic import ValidationError

from app.api import customer_voice as api

from app.schemas.customer_voice_http import (
    CustomerVoiceHTTPIncomplete,
    CustomerVoiceHTTPGenerated,
)

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)

from app.services.customer_idempotent_voice import (
    IdempotentCustomerVoiceOutcome,
)


@pytest.fixture
def generated():

    return CustomerVoiceGeneratedResponse(
        status="generated",
        conversation_id=uuid4(),
        message_id=uuid4(),
        language="en",
        message="The course information is available.",
        created_at=datetime.now(timezone.utc),
    )


@pytest.mark.parametrize("replayed", [False, True])
def test_generated_response(generated, replayed):

    operation_id = uuid4()

    outcome = IdempotentCustomerVoiceOutcome(
        operation_id=operation_id,
        status="completed",
        payload=generated,
        replayed=replayed,
    )

    response = api._response(
        outcome,
        conversation_id=generated.conversation_id,
    )

    body = json.loads(response.body)

    assert response.status_code == 200
    assert body["operation_id"] == str(operation_id)
    assert body["status"] == "completed"
    assert body["result_type"] == "generated"
    assert body["replayed"] is replayed
    assert body["result"]["message"] == generated.message
    assert response.headers["cache-control"] == "no-store"


def test_generated_response_scope_mismatch(generated):

    outcome = IdempotentCustomerVoiceOutcome(
        operation_id=uuid4(),
        status="completed",
        payload=generated,
    )

    with pytest.raises(RuntimeError):

        api._response(
            outcome,
            conversation_id=uuid4(),
        )


@pytest.mark.parametrize(
    "status,code",
    [
        ("processing", 202),
        ("failed", 409),
        ("recovery_required", 409),
    ],
)
def test_incomplete_response(status, code):

    outcome = IdempotentCustomerVoiceOutcome(
        operation_id=uuid4(),
        status=status,
    )

    response = api._response(
        outcome,
        conversation_id=uuid4(),
    )

    body = json.loads(response.body)

    assert response.status_code == code
    assert body["status"] == status
    assert body["replayed"] is False
    assert "result" not in body
    assert "result_type" not in body

    if status == "processing":

        assert response.headers["retry-after"] == "5"


@pytest.mark.parametrize(
    "status",
    ["processing", "failed", "recovery_required"],
)
def test_incomplete_payload_rejected(status, generated):

    outcome = IdempotentCustomerVoiceOutcome(
        operation_id=uuid4(),
        status=status,
        payload=generated,
    )

    with pytest.raises(RuntimeError):

        api._response(
            outcome,
            conversation_id=generated.conversation_id,
        )


def test_incomplete_replay_rejected():

    outcome = IdempotentCustomerVoiceOutcome(
        operation_id=uuid4(),
        status="processing",
        replayed=True,
    )

    with pytest.raises(RuntimeError):

        api._response(
            outcome,
            conversation_id=uuid4(),
        )


def test_completed_without_payload_rejected():

    outcome = IdempotentCustomerVoiceOutcome(
        operation_id=uuid4(),
        status="completed",
    )

    with pytest.raises(RuntimeError):

        api._response(
            outcome,
            conversation_id=uuid4(),
        )


def test_unknown_status_rejected():

    outcome = IdempotentCustomerVoiceOutcome(
        operation_id=uuid4(),
        status="unknown",
    )

    with pytest.raises(ValidationError):

        api._response(
            outcome,
            conversation_id=uuid4(),
        )


@pytest.mark.parametrize(
    "value",
    [None, 1, "true", "false"],
)
def test_invalid_replay_type(value):

    outcome = IdempotentCustomerVoiceOutcome(
        operation_id=uuid4(),
        status="processing",
        replayed=value,
    )

    with pytest.raises(RuntimeError):

        api._response(
            outcome,
            conversation_id=uuid4(),
        )


def test_extra_fields_rejected():

    with pytest.raises(ValidationError):

        CustomerVoiceHTTPIncomplete(
            operation_id=uuid4(),
            status="processing",
            private_token="private-value",
        )


def test_invalid_operation_id_rejected():

    with pytest.raises(ValidationError):

        CustomerVoiceHTTPIncomplete(
            operation_id=str(uuid4()),
            status="processing",
        )


def test_response_repr_hides_message(generated):

    envelope = CustomerVoiceHTTPGenerated(
        operation_id=uuid4(),
        replayed=False,
        result=generated,
    )

    assert generated.message not in repr(envelope)


def test_response_is_immutable():

    envelope = CustomerVoiceHTTPIncomplete(
        operation_id=uuid4(),
        status="processing",
    )

    with pytest.raises(ValidationError):

        envelope.status = "failed"



from datetime import timedelta

from app.schemas.customer_language_confirmation import (
    CustomerConfirmationIssuedResponse,
)

from app.services.voice_language_confirmation import (
    MESSAGES,
)


@pytest.mark.parametrize("language", ["en", "te", "hi"])
@pytest.mark.parametrize("replayed", [False, True])
def test_confirmation_http_response(language, replayed):

    confirmation = CustomerConfirmationIssuedResponse(
        confirmation_id=uuid4(),
        proposed_language=language,
        expected_version=0,
        message=MESSAGES[language],
        expires_at=(
            datetime.now(timezone.utc)
            + timedelta(minutes=2)
        ),
    )

    operation_id = uuid4()

    outcome = IdempotentCustomerVoiceOutcome(
        operation_id=operation_id,
        status="completed",
        payload=confirmation,
        replayed=replayed,
    )

    response = api._response(
        outcome,
        conversation_id=uuid4(),
    )

    body = json.loads(response.body)

    assert response.status_code == 200
    assert body["status"] == "completed"
    assert body["operation_id"] == str(operation_id)
    assert body["result_type"] == "confirmation_required"
    assert body["replayed"] is replayed

    assert (
        body["result"]["confirmation_id"]
        == str(confirmation.confirmation_id)
    )

    assert body["result"]["proposed_language"] == language
    assert body["result"]["message"] == MESSAGES[language]
    assert body["result"]["expected_version"] == 0

    assert response.headers["cache-control"] == "no-store"

    assert "token" not in body["result"]
    assert "audio_data" not in body["result"]


def test_invalid_confirmation_instance_rejected():

    confirmation = (
        CustomerConfirmationIssuedResponse.model_construct(
            confirmation_id=uuid4(),
            proposed_language="invalid",
            expected_version=0,
            message="Invalid confirmation",
            expires_at=datetime.now(timezone.utc),
        )
    )

    outcome = IdempotentCustomerVoiceOutcome(
        operation_id=uuid4(),
        status="completed",
        payload=confirmation,
    )

    with pytest.raises(ValidationError):

        api._response(
            outcome,
            conversation_id=uuid4(),
        )
