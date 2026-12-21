"""Persistent operation response validation tests."""

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)

from app.schemas.customer_language_confirmation import (
    CustomerConfirmationIssuedResponse,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services.customer_operation_response import (
    CustomerOperationResponseError,
    serialize_operation_response,
    deserialize_operation_response,
)

from app.services.voice_language_confirmation import (
    MESSAGES,
)


@pytest.fixture
def identity():

    return CustomerSessionIdentity(
        session_id=uuid4(),
        organization_id=uuid4(),
        employee_id=uuid4(),
        conversation_id=uuid4(),
        employee_lifecycle_version=1,
        conversation_lifecycle_version=2,
        expires_at=(
            datetime.now(timezone.utc)
            + timedelta(minutes=30)
        ),
    )


@pytest.fixture
def generated(identity):

    return CustomerVoiceGeneratedResponse(
        conversation_id=identity.conversation_id,
        message_id=uuid4(),
        language="en",
        message="Welcome to our Python course.",
        created_at=datetime.now(timezone.utc),
    )


@pytest.fixture
def confirmation():

    return CustomerConfirmationIssuedResponse(
        confirmation_id=uuid4(),
        proposed_language="te",
        expected_version=0,
        message=MESSAGES["te"],
        expires_at=(
            datetime.now(timezone.utc)
            + timedelta(minutes=3)
        ),
    )


def test_generated_roundtrip(identity, generated):

    response = serialize_operation_response(
        generated,
        identity=identity,
    )

    assert response["version"] == 1
    assert response["status"] == "generated"

    assert deserialize_operation_response(
        response,
        identity=identity,
    ) == generated


def test_confirmation_roundtrip(identity, confirmation):

    response = serialize_operation_response(
        confirmation,
        identity=identity,
    )

    assert response["status"] == "confirmation_required"

    assert deserialize_operation_response(
        response,
        identity=identity,
    ) == confirmation


@pytest.mark.parametrize(
    "version",
    [None, True, False, 0, 2, "1", 1.0],
)
def test_invalid_version(identity, generated, version):

    response = serialize_operation_response(
        generated,
        identity=identity,
    )

    response["version"] = version

    with pytest.raises(CustomerOperationResponseError):
        deserialize_operation_response(
            response,
            identity=identity,
        )


@pytest.mark.parametrize(
    "status",
    [None, "", "failed", "processing", "unknown"],
)
def test_invalid_status(identity, generated, status):

    response = serialize_operation_response(
        generated,
        identity=identity,
    )

    response["status"] = status

    with pytest.raises(CustomerOperationResponseError):
        deserialize_operation_response(
            response,
            identity=identity,
        )


def test_cross_conversation_rejected(identity, generated):

    other = replace(
        identity,
        conversation_id=uuid4(),
    )

    with pytest.raises(CustomerOperationResponseError):
        serialize_operation_response(
            generated,
            identity=other,
        )


def test_expired_session_rejected(identity, generated):

    expired = replace(
        identity,
        expires_at=datetime.now(timezone.utc),
    )

    with pytest.raises(CustomerOperationResponseError):
        serialize_operation_response(
            generated,
            identity=expired,
        )


def test_expired_confirmation_rejected(
    identity,
    confirmation,
):

    expired = confirmation.model_copy(
        update={
            "expires_at": datetime.now(timezone.utc),
        }
    )

    with pytest.raises(CustomerOperationResponseError):
        serialize_operation_response(
            expired,
            identity=identity,
        )


def test_confirmation_cannot_outlive_session(
    identity,
    confirmation,
):

    invalid = confirmation.model_copy(
        update={
            "expires_at": (
                identity.expires_at
                + timedelta(seconds=1)
            ),
        }
    )

    with pytest.raises(CustomerOperationResponseError):
        serialize_operation_response(
            invalid,
            identity=identity,
        )


def test_confirmation_message_tampering(
    identity,
    confirmation,
):

    response = serialize_operation_response(
        confirmation,
        identity=identity,
    )

    response["payload"]["message"] = "Untrusted message"

    with pytest.raises(CustomerOperationResponseError):
        deserialize_operation_response(
            response,
            identity=identity,
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "conversation_id",
        "message_id",
        "language",
        "message",
        "created_at",
        "status",
    ],
)
def test_missing_payload_field(
    identity,
    generated,
    field_name,
):

    response = serialize_operation_response(
        generated,
        identity=identity,
    )

    del response["payload"][field_name]

    with pytest.raises(CustomerOperationResponseError):
        deserialize_operation_response(
            response,
            identity=identity,
        )


def test_extra_envelope_field(identity, generated):

    response = serialize_operation_response(
        generated,
        identity=identity,
    )

    response["internal_token"] = "private-token"

    with pytest.raises(CustomerOperationResponseError):
        deserialize_operation_response(
            response,
            identity=identity,
        )


def test_extra_payload_field(identity, generated):

    response = serialize_operation_response(
        generated,
        identity=identity,
    )

    response["payload"]["internal_data"] = "private-data"

    with pytest.raises(CustomerOperationResponseError):
        deserialize_operation_response(
            response,
            identity=identity,
        )


def test_future_generated_timestamp(identity, generated):

    invalid = generated.model_copy(
        update={
            "created_at": (
                datetime.now(timezone.utc)
                + timedelta(minutes=1)
            ),
        }
    )

    with pytest.raises(CustomerOperationResponseError):
        serialize_operation_response(
            invalid,
            identity=identity,
        )


def test_oversized_response_rejected(identity, generated):

    response = serialize_operation_response(
        generated,
        identity=identity,
    )

    response["payload"]["message"] = "a" * 1048577

    with pytest.raises(CustomerOperationResponseError):
        deserialize_operation_response(
            response,
            identity=identity,
        )


def test_response_error_does_not_expose_payload(
    identity,
    generated,
):

    response = serialize_operation_response(
        generated,
        identity=identity,
    )

    response["payload"]["private"] = "secret-value"

    with pytest.raises(
        CustomerOperationResponseError
    ) as error:

        deserialize_operation_response(
            response,
            identity=identity,
        )

    assert "secret-value" not in str(error.value)


def test_serialization_does_not_mutate_response(
    identity,
    generated,
):

    response = serialize_operation_response(
        generated,
        identity=identity,
    )

    original = deepcopy(response)

    deserialize_operation_response(
        response,
        identity=identity,
    )

    assert response == original
