
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from sqlalchemy import func, select

from app.models.ai_action import AIAction
from app.models.conversation import Conversation
from app.models.message import Message

from app.schemas.llm import (
    LLMResponse,
    LLMUsage,
)

from app.schemas.conversation_generation import (
    ConversationGenerationRequest,
    ConversationGenerationResponse,
)

from app.services import conversation_engine as engine

from app.services import action_execution

from app.services.action_persistence import (
    persist_selected_action,
)

from app.services.action_selection import (
    select_qualification_action,
)

from app.services.action_retrieval import (
    get_ai_action,
    list_ai_actions,
)

from app.services.intent_detection import detect_intent

from test_action_persistence import (
    test_engine,
    db,
    create_organization,
    create_employee,
    create_conversation,
    create_message,
)


# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------


FEE_CONTENT = "What is the Python course fee?"

HOT_CONTENT = (
    "Hello, what is the Python course fee? "
    "I want to attend a demo class. "
    "I am ready to join today."
)

HUMAN_CONTENT = "I want to speak to a human."

FOLLOW_UP_CONTENT = (
    "What is the Python course fee? "
    "I want to attend a demo class. "
    "I am ready to join today. "
    "Please call me back."
)


# --------------------------------------------------
# DATABASE FIXTURES
# --------------------------------------------------


@pytest.fixture
def conversation_resources(db):

    organization = create_organization(db)

    employee = create_employee(
        db,
        organization,
    )

    conversation = create_conversation(
        db,
        organization,
        employee,
    )

    conversation.summary = "Previous summary"

    conversation.summary_updated_at = (
        datetime.now(timezone.utc)
    )

    conversation.updated_at = (
        datetime.now(timezone.utc)
    )

    db.flush()

    # Release the setup savepoint while retaining
    # the fixture's outer database transaction.
    #
    # Subsequent rollback must remove generated
    # messages and actions without removing setup
    # resources.

    db.commit()

    return SimpleNamespace(
        organization=organization,
        employee=employee,
        conversation=conversation,
        organization_id=organization.id,
        employee_id=employee.id,
        conversation_id=conversation.id,
    )


@pytest.fixture
def llm_response():

    return LLMResponse(
        content=(
            "Thank you for your interest. "
            "I can help with your enquiry."
        ),
        provider="mock",
        model="integration-test-model",
        finish_reason="stop",
        usage=LLMUsage(
            input_tokens=100,
            output_tokens=20,
        ),
    )


@pytest.fixture
def provider_mock(
    monkeypatch,
    llm_response,
):

    mock = MagicMock(
        return_value=llm_response,
    )

    monkeypatch.setattr(
        engine,
        "generate_employee_response",
        mock,
    )

    return mock


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


def get_conversation(db, resources):

    return db.execute(
        select(Conversation)
        .where(
            Conversation.id
            == resources.conversation_id
        )
        .execution_options(
            populate_existing=True,
        )
    ).scalar_one()


def get_messages(db, resources):

    return list(
        db.execute(
            select(Message)
            .where(
                Message.conversation_id
                == resources.conversation_id
            )
            .order_by(
                Message.created_at.asc(),
                Message.id.asc(),
            )
            .execution_options(
                populate_existing=True,
            )
        ).scalars().all()
    )


def get_actions(db, resources):

    return list(
        db.execute(
            select(AIAction)
            .where(
                AIAction.organization_id
                == resources.organization_id,
                AIAction.conversation_id
                == resources.conversation_id,
            )
            .order_by(
                AIAction.created_at.asc(),
                AIAction.id.asc(),
            )
            .execution_options(
                populate_existing=True,
            )
        ).scalars().all()
    )


def count_messages(db, resources):

    return db.execute(
        select(func.count(Message.id))
        .where(
            Message.conversation_id
            == resources.conversation_id
        )
    ).scalar_one()


def count_actions(db, resources):

    return db.execute(
        select(func.count(AIAction.id))
        .where(
            AIAction.conversation_id
            == resources.conversation_id
        )
    ).scalar_one()


def prepare_generation(
    db,
    resources,
    llm_response,
    content=FEE_CONTENT,
):

    conversation = get_conversation(
        db,
        resources,
    )

    return engine.PreparedConversationGeneration(
        organization_id=resources.organization_id,
        employee_id=resources.employee_id,
        conversation_id=resources.conversation_id,
        conversation_updated_at=conversation.updated_at,
        user_content=content,
        response=llm_response,
        history_messages_used=0,
        knowledge_enabled=False,
        intent_detection=detect_intent(content),
    )


def persist_generation(
    db,
    resources,
    llm_response,
    content=FEE_CONTENT,
):

    prepared = prepare_generation(
        db,
        resources,
        llm_response,
        content,
    )

    return engine.persist_conversation_generation(
        db,
        prepared,
    )


def generate_response(
    db,
    resources,
    content=FEE_CONTENT,
):

    request = ConversationGenerationRequest(
        content=content,
        include_knowledge=False,
    )

    return engine.generate_conversation_response(
        db,
        resources.organization_id,
        resources.employee_id,
        resources.conversation_id,
        request,
    )


def expected_action_metadata(action):

    return {
        "id": str(action.id),
        "action_type": action.action_type,
        "priority": action.priority,
        "status": action.status,
        "qualification_score": action.qualification_score,
        "engine_version": action.engine_version,
    }


def assert_persisted_response(
    db,
    resources,
    response,
):

    assert isinstance(
        response,
        ConversationGenerationResponse,
    )

    assert response.ai_action is not None

    assert response.intent_detection is not None

    assert response.lead_qualification is not None

    action = response.ai_action

    db.expire_all()

    stored_user = db.get(
        Message,
        response.user_message.id,
    )

    stored_assistant = db.get(
        Message,
        response.assistant_message.id,
    )

    stored_action = db.get(
        AIAction,
        action.id,
    )

    assert stored_user is not None

    assert stored_assistant is not None

    assert stored_action is not None

    assert stored_user.role == "user"

    assert stored_assistant.role == "assistant"

    assert stored_user.content == (
        response.user_message.content
    )

    assert stored_assistant.content == (
        response.assistant_message.content
    )

    assert stored_user.conversation_id == (
        resources.conversation_id
    )

    assert stored_assistant.conversation_id == (
        resources.conversation_id
    )

    assert stored_action.organization_id == (
        resources.organization_id
    )

    assert stored_action.ai_employee_id == (
        resources.employee_id
    )

    assert stored_action.conversation_id == (
        resources.conversation_id
    )

    assert stored_action.source_message_id == (
        stored_user.id
    )

    assert stored_action.action_type == (
        action.action_type
    )

    assert stored_action.priority == action.priority

    assert stored_action.status == action.status

    assert stored_action.qualification_score == (
        response.lead_qualification.score
    )

    assert stored_action.result == (
        action.result.model_dump(mode="json")
    )

    assert stored_user.metadata_ == (
        response.user_message.metadata
    )

    assert stored_user.metadata_[
        "intent_detection"
    ] == response.intent_detection.model_dump(
        mode="json"
    )

    assert stored_user.metadata_[
        "lead_qualification"
    ] == response.lead_qualification.model_dump(
        mode="json"
    )

    assert stored_user.metadata_[
        "ai_action"
    ] == expected_action_metadata(action)

    assert "ai_action" not in (
        stored_assistant.metadata_
    )

    assert "lead_qualification" not in (
        stored_assistant.metadata_
    )

    assert "intent_detection" not in (
        stored_assistant.metadata_
    )

    assert stored_user.created_at < (
        stored_assistant.created_at
    )

    assert action.result.external_action_performed is False

    assert action.result.crm_updated is False

    conversation = get_conversation(
        db,
        resources,
    )

    assert conversation.updated_at == (
        stored_assistant.created_at
    )

    assert conversation.summary is None

    assert conversation.summary_updated_at is None

    return stored_action


def assert_empty_generation(
    db,
    resources,
    original_timestamp,
):

    db.expire_all()

    assert count_messages(
        db,
        resources,
    ) == 0

    assert count_actions(
        db,
        resources,
    ) == 0

    conversation = get_conversation(
        db,
        resources,
    )

    assert conversation.updated_at == (
        original_timestamp
    )

    assert conversation.summary == (
        "Previous summary"
    )

    assert conversation.summary_updated_at is not None


# --------------------------------------------------
# REAL CONVERSATION PERSISTENCE
# --------------------------------------------------


@pytest.mark.parametrize(
    "content,expected_type,expected_priority,expected_score",
    [
        (
            FEE_CONTENT,
            "provide_information",
            "low",
            17,
        ),
        (
            "Hello",
            "provide_information",
            "low",
            0,
        ),
        (
            HOT_CONTENT,
            "prioritize_admission",
            "high",
            79,
        ),
    ],
)
def test_real_conversation_action_persistence(
    db,
    conversation_resources,
    llm_response,
    content,
    expected_type,
    expected_priority,
    expected_score,
):

    resources = conversation_resources

    response = persist_generation(
        db,
        resources,
        llm_response,
        content,
    )

    action = assert_persisted_response(
        db,
        resources,
        response,
    )

    assert action.action_type == expected_type

    assert action.priority == expected_priority

    assert action.qualification_score == expected_score

    assert action.status == "completed"

    assert count_messages(
        db,
        resources,
    ) == 2

    assert count_actions(
        db,
        resources,
    ) == 1


# --------------------------------------------------
# COMPLETE GENERATION ORCHESTRATION
# --------------------------------------------------


def test_real_generation_orchestration(
    db,
    conversation_resources,
    provider_mock,
):

    resources = conversation_resources

    response = generate_response(
        db,
        resources,
    )

    assert_persisted_response(
        db,
        resources,
        response,
    )

    provider_mock.assert_called_once()

    assert response.generation.history_messages_used == 0

    assert response.generation.knowledge_enabled is False

    assert response.lead_qualification.customer_message_count == 1

    assert count_messages(
        db,
        resources,
    ) == 2

    assert count_actions(
        db,
        resources,
    ) == 1


# --------------------------------------------------
# MULTIPLE CONVERSATION TURNS
# --------------------------------------------------


@pytest.mark.parametrize(
    "turn_count",
    [2, 3, 6],
)
def test_real_multiple_conversation_turns(
    db,
    conversation_resources,
    provider_mock,
    turn_count,
):

    resources = conversation_resources

    action_ids = set()

    source_message_ids = set()

    previous_timestamp = (
        get_conversation(
            db,
            resources,
        ).updated_at
    )

    for index in range(turn_count):

        response = generate_response(
            db,
            resources,
            FEE_CONTENT,
        )

        assert_persisted_response(
            db,
            resources,
            response,
        )

        assert response.lead_qualification.customer_message_count == (
            index + 1
        )

        expected_engagement = min(
            10,
            index * 2,
        )

        assert response.lead_qualification.score == (
            17 + expected_engagement
        )

        assert response.generation.history_messages_used == (
            index * 2
        )

        assert response.user_message.created_at > (
            previous_timestamp
        )

        previous_timestamp = (
            response.assistant_message.created_at
        )

        action_ids.add(
            response.ai_action.id
        )

        source_message_ids.add(
            response.ai_action.source_message_id
        )

    assert len(action_ids) == turn_count

    assert len(source_message_ids) == turn_count

    assert count_messages(
        db,
        resources,
    ) == turn_count * 2

    assert count_actions(
        db,
        resources,
    ) == turn_count

    assert provider_mock.call_count == turn_count

    messages = get_messages(
        db,
        resources,
    )

    assert [
        message.role
        for message in messages
    ] == [
        role
        for _ in range(turn_count)
        for role in ("user", "assistant")
    ]


# --------------------------------------------------
# HUMAN ASSISTANCE ACTION
# --------------------------------------------------


def test_real_human_assistance_action(
    db,
    conversation_resources,
    llm_response,
):

    resources = conversation_resources

    response = persist_generation(
        db,
        resources,
        llm_response,
        HUMAN_CONTENT,
    )

    action = assert_persisted_response(
        db,
        resources,
        response,
    )

    assert action.action_type == (
        "recommend_human_assistance"
    )

    assert action.priority == "urgent"

    assert action.status == "completed"

    assert action.result["requires_human"] is True

    assert action.result["outcome"] == (
        "human_assistance_requested"
    )


# --------------------------------------------------
# DEFERRED FOLLOW-UP ACTION
# --------------------------------------------------


def test_real_deferred_follow_up_action(
    db,
    conversation_resources,
    llm_response,
):

    resources = conversation_resources

    for _ in range(5):

        persist_generation(
            db,
            resources,
            llm_response,
            FEE_CONTENT,
        )

    response = persist_generation(
        db,
        resources,
        llm_response,
        FOLLOW_UP_CONTENT,
    )

    action = assert_persisted_response(
        db,
        resources,
        response,
    )

    assert action.action_type == (
        "schedule_follow_up"
    )

    assert action.status == "deferred"

    assert action.result["outcome"] == (
        "follow_up_deferred"
    )

    assert action.result["reason_code"] == (
        "follow_up_prerequisites_missing"
    )

    assert count_messages(
        db,
        resources,
    ) == 12

    assert count_actions(
        db,
        resources,
    ) == 6


# --------------------------------------------------
# FAILED ACTION HANDLER
# --------------------------------------------------


def test_real_failed_action_persistence(
    db,
    conversation_resources,
    llm_response,
    monkeypatch,
):

    resources = conversation_resources

    failing_handler = MagicMock(
        side_effect=RuntimeError(
            "Sensitive internal handler failure"
        )
    )

    monkeypatch.setattr(
        action_execution,
        "get_action_handler",
        lambda action_type: failing_handler,
    )

    response = persist_generation(
        db,
        resources,
        llm_response,
    )

    action = assert_persisted_response(
        db,
        resources,
        response,
    )

    assert action.status == "failed"

    assert action.result["outcome"] == (
        "execution_failed"
    )

    assert action.result["reason_code"] == (
        "execution_error"
    )

    assert "Sensitive" not in (
        action.result["message"]
    )

    assert action.completed_at is not None

    assert count_messages(
        db,
        resources,
    ) == 2

    assert count_actions(
        db,
        resources,
    ) == 1

    failing_handler.assert_called_once()


# --------------------------------------------------
# ATOMIC ROLLBACK AFTER REAL ACTION INSERTION
# --------------------------------------------------


def test_real_rollback_after_action_insert(
    db,
    conversation_resources,
    llm_response,
    monkeypatch,
):

    resources = conversation_resources

    original_timestamp = (
        get_conversation(
            db,
            resources,
        ).updated_at
    )

    prepared = prepare_generation(
        db,
        resources,
        llm_response,
    )

    inserted_ids = []

    real_persist = engine.persist_selected_action

    def persist_then_fail(session, selected):

        action = real_persist(
            session,
            selected,
        )

        inserted_ids.append(action.id)

        assert session.get(
            AIAction,
            action.id,
        ) is not None

        assert count_messages(
            session,
            resources,
        ) == 2

        raise engine.ActionPersistenceError(
            "Sensitive failure after insertion"
        )

    monkeypatch.setattr(
        engine,
        "persist_selected_action",
        persist_then_fail,
    )

    with pytest.raises(
        engine.ConversationPersistenceError,
        match="Failed to persist conversation AI action",
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    assert len(inserted_ids) == 1

    assert db.get(
        AIAction,
        inserted_ids[0],
    ) is None

    assert_empty_generation(
        db,
        resources,
        original_timestamp,
    )


# --------------------------------------------------
# ROLLBACK AFTER METADATA UPDATE
# --------------------------------------------------


def test_real_rollback_after_metadata_update(
    db,
    conversation_resources,
    llm_response,
    monkeypatch,
):

    resources = conversation_resources

    original_timestamp = (
        get_conversation(
            db,
            resources,
        ).updated_at
    )

    prepared = prepare_generation(
        db,
        resources,
        llm_response,
    )

    real_commit = db.commit

    observed = []

    def fail_before_commit():

        messages = get_messages(
            db,
            resources,
        )

        actions = get_actions(
            db,
            resources,
        )

        assert len(messages) == 2

        assert len(actions) == 1

        user = messages[0]

        assert user.metadata_[
            "ai_action"
        ]["id"] == str(actions[0].id)

        observed.append(actions[0].id)

        raise RuntimeError(
            "Sensitive commit failure"
        )

    monkeypatch.setattr(
        db,
        "commit",
        fail_before_commit,
    )

    with pytest.raises(
        engine.ConversationPersistenceError,
        match="Failed to persist conversation generation",
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    monkeypatch.setattr(
        db,
        "commit",
        real_commit,
    )

    assert len(observed) == 1

    assert db.get(
        AIAction,
        observed[0],
    ) is None

    assert_empty_generation(
        db,
        resources,
        original_timestamp,
    )


# --------------------------------------------------
# RECOVERY AFTER TRANSACTION FAILURE
# --------------------------------------------------


def test_real_generation_recovers_after_rollback(
    db,
    conversation_resources,
    llm_response,
    monkeypatch,
):

    resources = conversation_resources

    prepared = prepare_generation(
        db,
        resources,
        llm_response,
    )

    real_persist = engine.persist_selected_action

    def persist_then_fail(session, selected):

        real_persist(
            session,
            selected,
        )

        raise engine.ActionPersistenceError(
            "Temporary action persistence failure"
        )

    monkeypatch.setattr(
        engine,
        "persist_selected_action",
        persist_then_fail,
    )

    with pytest.raises(
        engine.ConversationPersistenceError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    assert count_messages(
        db,
        resources,
    ) == 0

    assert count_actions(
        db,
        resources,
    ) == 0

    monkeypatch.setattr(
        engine,
        "persist_selected_action",
        real_persist,
    )

    response = engine.persist_conversation_generation(
        db,
        prepared,
    )

    assert_persisted_response(
        db,
        resources,
        response,
    )

    assert count_messages(
        db,
        resources,
    ) == 2

    assert count_actions(
        db,
        resources,
    ) == 1


# --------------------------------------------------
# STALE GENERATION PROTECTION
# --------------------------------------------------


def test_real_stale_generation_rejected(
    db,
    conversation_resources,
    llm_response,
):

    resources = conversation_resources

    prepared = prepare_generation(
        db,
        resources,
        llm_response,
    )

    first_response = (
        engine.persist_conversation_generation(
            db,
            prepared,
        )
    )

    with pytest.raises(
        engine.ConversationConflictError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    assert count_messages(
        db,
        resources,
    ) == 2

    assert count_actions(
        db,
        resources,
    ) == 1

    assert db.get(
        AIAction,
        first_response.ai_action.id,
    ) is not None


# --------------------------------------------------
# ACTION IDEMPOTENCY
# --------------------------------------------------


def test_real_action_replay_reuses_existing_record(
    db,
    conversation_resources,
    llm_response,
):

    resources = conversation_resources

    response = persist_generation(
        db,
        resources,
        llm_response,
    )

    selected = select_qualification_action(
        organization_id=resources.organization_id,
        ai_employee_id=resources.employee_id,
        conversation_id=resources.conversation_id,
        source_message_id=response.user_message.id,
        content=response.user_message.content,
        customer_message_count=1,
        expected_intent=response.intent_detection,
        expected_qualification=response.lead_qualification,
    )

    replayed = persist_selected_action(
        db,
        selected,
    )

    assert replayed == response.ai_action

    assert count_actions(
        db,
        resources,
    ) == 1

    assert count_messages(
        db,
        resources,
    ) == 2


# --------------------------------------------------
# ACTION RETRIEVAL INTEGRATION
# --------------------------------------------------


def test_real_generated_action_retrieval(
    db,
    conversation_resources,
    llm_response,
):

    resources = conversation_resources

    response = persist_generation(
        db,
        resources,
        llm_response,
    )

    detail = get_ai_action(
        db,
        organization_id=resources.organization_id,
        employee_id=resources.employee_id,
        action_id=response.ai_action.id,
    )

    assert detail == response.ai_action

    listing = list_ai_actions(
        db,
        organization_id=resources.organization_id,
        employee_id=resources.employee_id,
        conversation_id=resources.conversation_id,
    )

    assert listing.pagination.total == 1

    assert len(listing.items) == 1

    assert listing.items[0] == response.ai_action


# --------------------------------------------------
# TENANT AND RESOURCE ISOLATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "field",
    [
        "organization_id",
        "employee_id",
        "conversation_id",
    ],
)
def test_real_generation_rejects_foreign_context(
    db,
    conversation_resources,
    llm_response,
    field,
):

    resources = conversation_resources

    foreign_organization = create_organization(db)

    foreign_employee = create_employee(
        db,
        foreign_organization,
    )

    foreign_conversation = create_conversation(
        db,
        foreign_organization,
        foreign_employee,
    )

    db.commit()

    foreign_values = {
        "organization_id": foreign_organization.id,
        "employee_id": foreign_employee.id,
        "conversation_id": foreign_conversation.id,
    }

    prepared = prepare_generation(
        db,
        resources,
        llm_response,
    )

    invalid = replace(
        prepared,
        **{
            field: foreign_values[field],
        },
    )

    with pytest.raises(
        (
            engine.ConversationNotFoundError,
            engine.ConversationAccessError,
        )
    ):

        engine.persist_conversation_generation(
            db,
            invalid,
        )

    assert count_messages(
        db,
        resources,
    ) == 0

    assert count_actions(
        db,
        resources,
    ) == 0

    assert db.execute(
        select(func.count(Message.id))
        .where(
            Message.conversation_id
            == foreign_conversation.id
        )
    ).scalar_one() == 0

    assert db.execute(
        select(func.count(AIAction.id))
        .where(
            AIAction.conversation_id
            == foreign_conversation.id
        )
    ).scalar_one() == 0


# --------------------------------------------------
# INACTIVE RESOURCE PROTECTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "status",
    ["draft", "paused"],
)
def test_real_inactive_employee_rejected(
    db,
    conversation_resources,
    llm_response,
    status,
):

    resources = conversation_resources

    prepared = prepare_generation(
        db,
        resources,
        llm_response,
    )

    resources.employee.status = status

    db.commit()

    with pytest.raises(
        engine.ConversationStateError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    assert count_messages(
        db,
        resources,
    ) == 0

    assert count_actions(
        db,
        resources,
    ) == 0


def test_real_closed_conversation_rejected(
    db,
    conversation_resources,
    llm_response,
):

    resources = conversation_resources

    prepared = prepare_generation(
        db,
        resources,
        llm_response,
    )

    conversation = get_conversation(
        db,
        resources,
    )

    conversation.status = "closed"

    db.commit()

    with pytest.raises(
        engine.ConversationStateError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    assert count_messages(
        db,
        resources,
    ) == 0

    assert count_actions(
        db,
        resources,
    ) == 0


# --------------------------------------------------
# EXISTING HISTORY AND CUSTOMER MESSAGE COUNT
# --------------------------------------------------


def test_real_qualification_counts_only_customer_messages(
    db,
    conversation_resources,
    llm_response,
):

    resources = conversation_resources

    conversation = get_conversation(
        db,
        resources,
    )

    base_time = (
        datetime.now(timezone.utc)
        - timedelta(minutes=5)
    )

    roles = [
        "user",
        "assistant",
        "system",
        "user",
        "assistant",
    ]

    for index, role in enumerate(roles):

        create_message(
            db,
            conversation,
            role=role,
            content=f"Historical {role} message",
            created_at=(
                base_time
                + timedelta(seconds=index)
            ),
        )

    db.commit()

    response = persist_generation(
        db,
        resources,
        llm_response,
    )

    assert_persisted_response(
        db,
        resources,
        response,
    )

    assert response.lead_qualification.customer_message_count == 3

    assert response.lead_qualification.score_breakdown.engagement_score == 4

    assert response.lead_qualification.score == 21

    assert count_messages(
        db,
        resources,
    ) == 7

    assert count_actions(
        db,
        resources,
    ) == 1
