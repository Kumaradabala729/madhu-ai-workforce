from datetime import datetime, timezone
from uuid import uuid4

import pytest

from app.schemas.conversation_generation import (
    ConversationGenerationResponse,
    GeneratedMessageResponse,
)

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)

from app.services.customer_voice_response import (
    CustomerVoiceResponseError,
    prepare_customer_voice_response,
)


@pytest.fixture
def result():

    conversation_id = uuid4()

    message = GeneratedMessageResponse(
        id=uuid4(),
        conversation_id=conversation_id,
        role="assistant",
        content="Welcome to our Python course.",
        metadata={
            "internal_score": 95,
            "provider": "internal",
            "private_context": "hidden",
        },
        created_at=datetime.now(timezone.utc),
    )

    return ConversationGenerationResponse.model_construct(
        conversation_id=conversation_id,
        assistant_message=message,
    )


def execute(result, language="en"):

    return prepare_customer_voice_response(
        result,
        conversation_id=result.conversation_id,
        language=language,
    )


@pytest.mark.parametrize("language", ["en", "te", "hi"])
def test_customer_response_success(result, language):

    payload = execute(result, language)

    assert payload.status == "generated"
    assert payload.language == language

    assert payload.conversation_id == (
        result.conversation_id
    )

    assert payload.message_id == (
        result.assistant_message.id
    )

    assert payload.message == (
        result.assistant_message.content
    )


def test_internal_metadata_not_exposed(result):

    payload = execute(result)

    assert set(payload.model_dump()) == {
        "status",
        "conversation_id",
        "message_id",
        "language",
        "message",
        "created_at",
    }

    serialized = payload.model_dump_json()

    for forbidden in (
        "internal_score",
        "private_context",
        "provider",
        "hidden",
    ):
        assert forbidden not in serialized


def test_json_round_trip(result):

    payload = execute(result)

    restored = (
        CustomerVoiceGeneratedResponse
        .model_validate_json(payload.model_dump_json())
    )

    assert restored == payload


def test_cross_conversation_response_rejected(result):

    with pytest.raises(CustomerVoiceResponseError):

        prepare_customer_voice_response(
            result,
            conversation_id=uuid4(),
            language="en",
        )


@pytest.mark.parametrize(
    "language",
    [None, "", "fr", "EN", True],
)
def test_invalid_language_rejected(result, language):

    with pytest.raises(CustomerVoiceResponseError):
        execute(result, language)


@pytest.mark.parametrize(
    "field,value",
    [
        ("role", "user"),
        ("content", ""),
        ("content", "   "),
        ("content", None),
        ("id", None),
        ("created_at", datetime(2026, 12, 15)),
    ],
)
def test_invalid_assistant_message(result, field, value):

    result.assistant_message = (
        result.assistant_message.model_copy(
            update={field: value}
        )
    )

    with pytest.raises(CustomerVoiceResponseError):
        execute(result)


def test_message_scope_mismatch(result):

    result.assistant_message = (
        result.assistant_message.model_copy(
            update={"conversation_id": uuid4()}
        )
    )

    with pytest.raises(CustomerVoiceResponseError):
        execute(result)


def test_sensitive_message_repr(result):

    payload = execute(result)

    assert payload.message not in repr(payload)


@pytest.mark.parametrize("value", [None, {}, "invalid"])
def test_invalid_generation_result(value):

    with pytest.raises(CustomerVoiceResponseError):

        prepare_customer_voice_response(
            value,
            conversation_id=uuid4(),
            language="en",
        )



from app.services.customer_voice_response import (
    CustomerVoiceResponseCapture,
)


@pytest.mark.parametrize("language", ["en", "te", "hi"])
def test_response_capture_success(result, language):

    capture = CustomerVoiceResponseCapture(
        conversation_id=result.conversation_id,
        language=language,
    )

    capture(result)

    payload = capture.require_payload()

    assert payload.language == language
    assert payload.message == result.assistant_message.content
    assert payload.message_id == result.assistant_message.id
    assert capture.require_payload() is payload


def test_response_capture_missing_payload(result):

    capture = CustomerVoiceResponseCapture(
        conversation_id=result.conversation_id,
        language="en",
    )

    with pytest.raises(CustomerVoiceResponseError):
        capture.require_payload()


def test_response_capture_duplicate_callback(result):

    capture = CustomerVoiceResponseCapture(
        conversation_id=result.conversation_id,
        language="en",
    )

    capture(result)

    original = capture.require_payload()

    with pytest.raises(CustomerVoiceResponseError):
        capture(result)

    assert capture.require_payload() is original


def test_response_capture_wrong_scope(result):

    capture = CustomerVoiceResponseCapture(
        conversation_id=uuid4(),
        language="en",
    )

    with pytest.raises(CustomerVoiceResponseError):
        capture(result)

    with pytest.raises(CustomerVoiceResponseError):
        capture.require_payload()


def test_response_capture_failed_attempt_cannot_retry(result):

    capture = CustomerVoiceResponseCapture(
        conversation_id=result.conversation_id,
        language="en",
    )

    with pytest.raises(CustomerVoiceResponseError):
        capture(None)

    with pytest.raises(CustomerVoiceResponseError):
        capture(result)

    with pytest.raises(CustomerVoiceResponseError):
        capture.require_payload()


def test_response_capture_preserves_validated_snapshot(result):

    capture = CustomerVoiceResponseCapture(
        conversation_id=result.conversation_id,
        language="en",
    )

    capture(result)

    payload = capture.require_payload()

    original_message = payload.message

    result.assistant_message = (
        result.assistant_message.model_copy(
            update={"content": "Modified after validation"}
        )
    )

    assert capture.require_payload() is payload
    assert payload.message == original_message


@pytest.mark.parametrize(
    "language",
    [None, "", "EN", "fr", True],
)
def test_response_capture_invalid_language(result, language):

    with pytest.raises(CustomerVoiceResponseError):

        CustomerVoiceResponseCapture(
            conversation_id=result.conversation_id,
            language=language,
        )


@pytest.mark.parametrize(
    "conversation_id",
    [None, "", 1, True],
)
def test_response_capture_invalid_scope(conversation_id):

    with pytest.raises(CustomerVoiceResponseError):

        CustomerVoiceResponseCapture(
            conversation_id=conversation_id,
            language="en",
        )
