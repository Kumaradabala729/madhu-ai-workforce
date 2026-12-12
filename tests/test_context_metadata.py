
import json
from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.schemas.conversation_context import (
    ConversationContextResolution,
)

from app.schemas.context_metadata import (
    ConversationContextMetadata,
)

from app.schemas.conversation_generation import (
    ConversationGenerationMetadata,
    ConversationGenerationResponse,
    GeneratedMessageResponse,
)


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


def make_resolution(**overrides):

    values = {
        "original_message": "How long is it?",
        "retrieval_query": "Python course duration",
        "resolution_type": "subject_follow_up",
        "resolved_subject": "Python",
        "previous_subject": "Python",
        "requested_attribute": "duration",
        "subject_source": "conversation_history",
        "history_messages_used": 2,
        "requires_clarification": False,
    }

    values.update(overrides)

    return ConversationContextResolution(
        **values
    )


def make_metadata():

    return (
        ConversationContextMetadata.from_resolution(
            make_resolution()
        )
    )


def legacy_generation_payload():

    return {
        "provider": "mock",
        "model": "test-model",
        "finish_reason": "stop",
        "usage": None,
        "attempted_generation": None,
        "history_messages_used": 4,
        "knowledge_enabled": True,
    }


def make_generation(**overrides):

    values = legacy_generation_payload()

    values.update(overrides)

    return ConversationGenerationMetadata(
        **values
    )


# --------------------------------------------------
# VALID CONTEXT METADATA
# --------------------------------------------------


def test_metadata_valid_follow_up():

    metadata = make_metadata()

    assert metadata.version == "1.0.0"

    assert (
        metadata.resolution_type
        == "subject_follow_up"
    )

    assert metadata.resolved_subject == "Python"

    assert metadata.previous_subject == "Python"

    assert metadata.requested_attribute == "duration"

    assert (
        metadata.subject_source
        == "conversation_history"
    )

    assert metadata.history_messages_used == 2

    assert metadata.requires_clarification is False


def test_metadata_compact_serialization():

    payload = make_metadata().model_dump(
        mode="json"
    )

    assert set(payload) == {
        "version",
        "resolution_type",
        "resolved_subject",
        "previous_subject",
        "requested_attribute",
        "subject_source",
        "history_messages_used",
        "requires_clarification",
    }

    assert "original_message" not in payload

    assert "retrieval_query" not in payload

    assert "history" not in payload

    assert "knowledge_results" not in payload


def test_metadata_json_round_trip():

    metadata = make_metadata()

    restored = (
        ConversationContextMetadata.model_validate_json(
            metadata.model_dump_json()
        )
    )

    assert restored == metadata


def test_metadata_topic_switch():

    resolution = make_resolution(
        original_message="What about Java?",
        retrieval_query="Java course duration",
        resolution_type="topic_switch",
        resolved_subject="Java",
        previous_subject="Python",
        subject_source="current_message",
    )

    metadata = (
        ConversationContextMetadata.from_resolution(
            resolution
        )
    )

    assert metadata.resolved_subject == "Java"

    assert metadata.previous_subject == "Python"

    assert metadata.resolution_type == "topic_switch"

    assert metadata.requested_attribute == "duration"


@pytest.mark.parametrize(
    "resolution_type",
    ["ambiguous", "unresolved"],
)
def test_metadata_clarification(
    resolution_type,
):

    resolution = ConversationContextResolution(
        original_message="What about that one?",
        resolution_type=resolution_type,
        requires_clarification=True,
        history_messages_used=2,
    )

    metadata = (
        ConversationContextMetadata.from_resolution(
            resolution
        )
    )

    assert metadata.requires_clarification is True

    assert metadata.resolved_subject is None

    assert metadata.resolution_type == resolution_type

    assert metadata.subject_source == "none"


def test_metadata_standalone():

    resolution = ConversationContextResolution(
        original_message="Hello",
        retrieval_query="Hello",
        resolution_type="standalone",
    )

    metadata = (
        ConversationContextMetadata.from_resolution(
            resolution
        )
    )

    assert metadata.resolved_subject is None

    assert metadata.previous_subject is None

    assert metadata.subject_source == "none"

    assert metadata.history_messages_used == 0

    assert metadata.requires_clarification is False


# --------------------------------------------------
# INVALID METADATA VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"requires_clarification": True},
        {"history_messages_used": 0},
        {"history_messages_used": -1},
        {"history_messages_used": 51},
        {"history_messages_used": True},
        {"history_messages_used": "2"},
        {"subject_source": "none"},
        {"resolved_subject": None},
        {"resolved_subject": ""},
        {"resolved_subject": "   "},
        {"resolved_subject": " Python "},
        {"resolved_subject": "X" * 201},
        {"previous_subject": " Python "},
        {"requested_attribute": "unsupported"},
        {"resolution_type": "unsupported"},
        {"version": "2.0.0"},
        {"requires_clarification": "false"},
        {"requires_clarification": 0},
    ],
)
def test_metadata_rejects_invalid_values(
    overrides,
):

    payload = make_metadata().model_dump()

    payload.update(overrides)

    with pytest.raises(ValidationError):

        ConversationContextMetadata.model_validate(
            payload
        )


@pytest.mark.parametrize(
    "field",
    [
        "original_message",
        "retrieval_query",
        "history",
        "knowledge_results",
        "provider_response",
        "system_prompt",
    ],
)
def test_metadata_rejects_extra_fields(
    field,
):

    payload = make_metadata().model_dump()

    payload[field] = "Unexpected data"

    with pytest.raises(ValidationError):

        ConversationContextMetadata.model_validate(
            payload
        )


@pytest.mark.parametrize(
    "invalid_resolution",
    [
        None,
        {},
        [],
        "invalid",
        123,
        True,
    ],
)
def test_metadata_rejects_invalid_resolution(
    invalid_resolution,
):

    with pytest.raises(ValueError):

        ConversationContextMetadata.from_resolution(
            invalid_resolution
        )


def test_metadata_revalidates_modified_resolution():

    resolution = make_resolution()

    # model_copy does not validate updated fields.
    # The metadata factory must reject this object.

    invalid_resolution = resolution.model_copy(
        update={
            "history_messages_used": 0,
        }
    )

    with pytest.raises(ValidationError):

        ConversationContextMetadata.from_resolution(
            invalid_resolution
        )


def test_metadata_is_immutable():

    metadata = make_metadata()

    with pytest.raises(ValidationError):

        metadata.resolved_subject = "Java"


# --------------------------------------------------
# LEGACY SERIALIZATION COMPATIBILITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "mode",
    ["python", "json"],
)
def test_generation_legacy_serialization(mode):

    generation = make_generation()

    assert generation.context_resolution is None

    assert (
        generation.model_dump(mode=mode)
        == legacy_generation_payload()
    )


def test_generation_preserves_nullable_fields():

    generation = make_generation(
        finish_reason=None,
    )

    payload = generation.model_dump(
        mode="json"
    )

    assert "finish_reason" in payload

    assert payload["finish_reason"] is None

    assert "usage" in payload

    assert payload["usage"] is None

    assert "attempted_generation" in payload

    assert payload["attempted_generation"] is None

    assert "context_resolution" not in payload


def test_generation_explicit_null_context():

    generation = make_generation(
        context_resolution=None,
    )

    assert (
        generation.model_dump(mode="json")
        == legacy_generation_payload()
    )


def test_generation_enabled_context_serialization():

    metadata = make_metadata()

    generation = make_generation(
        context_resolution=metadata,
    )

    expected = {
        **legacy_generation_payload(),
        "context_resolution": metadata.model_dump(
            mode="json"
        ),
    }

    assert (
        generation.model_dump(mode="json")
        == expected
    )


@pytest.mark.parametrize(
    "enabled",
    [False, True],
)
def test_generation_json_round_trip(enabled):

    generation = make_generation(
        context_resolution=(
            make_metadata()
            if enabled
            else None
        ),
    )

    restored = (
        ConversationGenerationMetadata.model_validate_json(
            generation.model_dump_json()
        )
    )

    assert restored == generation


def test_generation_explicit_field_exclusion():

    generation = make_generation(
        context_resolution=make_metadata(),
    )

    payload = generation.model_dump(
        mode="json",
        exclude={"context_resolution"},
    )

    assert payload == legacy_generation_payload()


@pytest.mark.parametrize(
    "enabled",
    [False, True],
)
def test_generation_json_string_serialization(
    enabled,
):

    generation = make_generation(
        context_resolution=(
            make_metadata()
            if enabled
            else None
        ),
    )

    payload = json.loads(
        generation.model_dump_json()
    )

    assert payload == generation.model_dump(
        mode="json"
    )

    assert (
        "context_resolution" in payload
    ) is enabled


@pytest.mark.parametrize(
    "enabled",
    [False, True],
)
def test_generation_nested_response_serialization(
    enabled,
):

    conversation_id = uuid4()

    created_at = datetime.now(timezone.utc)

    generation = make_generation(
        context_resolution=(
            make_metadata()
            if enabled
            else None
        ),
    )

    result = ConversationGenerationResponse(
        conversation_id=conversation_id,
        user_message=GeneratedMessageResponse(
            id=uuid4(),
            conversation_id=conversation_id,
            role="user",
            content="How long is it?",
            created_at=created_at,
        ),
        assistant_message=GeneratedMessageResponse(
            id=uuid4(),
            conversation_id=conversation_id,
            role="assistant",
            content="The course lasts three months.",
            created_at=created_at,
        ),
        generation=generation,
    )

    expected = legacy_generation_payload()

    if enabled:

        expected["context_resolution"] = (
            make_metadata().model_dump(
                mode="json"
            )
        )

    assert (
        result.model_dump(
            mode="json"
        )["generation"]
        == expected
    )

    assert (
        json.loads(
            result.model_dump_json()
        )["generation"]
        == expected
    )


def test_generation_rejects_invalid_context_metadata():

    invalid_metadata = make_metadata().model_dump()

    invalid_metadata["history_messages_used"] = 0

    with pytest.raises(ValidationError):

        make_generation(
            context_resolution=invalid_metadata,
        )
