from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4
from dataclasses import replace
from app.services.intent_detection import detect_intent
import pytest

from pydantic import ValidationError
from sqlalchemy.dialects import postgresql

from app.schemas.llm import (
    LLMMessage,
    LLMResponse,
    LLMUsage,
)
from app.schemas.intent import (
    IntentDetectionResponse,
    IntentMatch,
)
from app.schemas.conversation_generation import (
    ConversationGenerationRequest,
    ConversationGenerationResponse,
)

from app.services import conversation_engine as engine

from app.services.llm_providers.base import (
    LLMDisabledError,
    LLMTimeoutError,
    LLMRateLimitError,
    LLMAuthenticationError,
    LLMConnectionError,
    LLMProviderError,
)


# --------------------------------------------------
# TEST FIXTURES
# --------------------------------------------------


@pytest.fixture
def context():

    organization_id = uuid4()
    employee_id = uuid4()
    conversation_id = uuid4()

    now = datetime.now(timezone.utc)

    employee = SimpleNamespace(
        id=employee_id,
        organization_id=organization_id,
        status="active",
        language="en",
    )

    conversation = SimpleNamespace(
        id=conversation_id,
        organization_id=organization_id,
        ai_employee_id=employee_id,
        status="active",
        updated_at=now,
        summary="Previous summary",
        summary_updated_at=now,
    )

    return SimpleNamespace(
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        employee=employee,
        conversation=conversation,
        now=now,
    )


@pytest.fixture
def db():
    """
    Provide a mock database session with a valid
    default customer message count.
    """

    session = MagicMock()

    # Default to a conversation with no previously
    # persisted customer messages.

    session.execute.return_value.scalar_one.return_value = 0

    return session


@pytest.fixture
def request_data():

    return ConversationGenerationRequest(
        content="What is the Python course fee?"
    )


@pytest.fixture
def llm_response():

    return LLMResponse(
        content="The Python course fee is INR 15000.",
        provider="mock",
        model="test-model",
        finish_reason="stop",
        usage=LLMUsage(
            input_tokens=100,
            output_tokens=15,
        ),
    )


@pytest.fixture
def prepared(context, request_data, llm_response):

    return engine.PreparedConversationGeneration(
        organization_id=context.organization_id,
        employee_id=context.employee_id,
        conversation_id=context.conversation_id,
        conversation_updated_at=context.now,
        user_content=request_data.content,
        response=llm_response,
        history_messages_used=4,
        knowledge_enabled=True,
    )


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


def context_args(context):

    return (
        context.organization_id,
        context.employee_id,
        context.conversation_id,
    )


def configure_context_queries(
    db,
    employee,
    conversation,
):

    employee_result = MagicMock()

    employee_result.scalar_one_or_none.return_value = (
        employee
    )

    conversation_result = MagicMock()

    conversation_result.scalar_one_or_none.return_value = (
        conversation
    )

    db.execute.side_effect = [
        employee_result,
        conversation_result,
    ]


def make_message(
    context,
    role="user",
    content="Hello",
    conversation_id=None,
):

    return SimpleNamespace(
        conversation_id=(
            conversation_id
            if conversation_id is not None
            else context.conversation_id
        ),
        role=role,
        content=content,
    )


def configure_history(db, messages):

    db.execute.return_value.scalars.return_value.all.return_value = (
        messages
    )


def compile_sql(statement):

    return str(
        statement.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={
                "literal_binds": True,
            },
        )
    )


def mock_preparation_dependencies(
    monkeypatch,
    context,
    llm_response,
    history=None,
):

    context_mock = MagicMock(
        return_value=(
            context.conversation,
            context.employee,
        )
    )

    history_mock = MagicMock(
        return_value=(
            history if history is not None else []
        )
    )

    generation_mock = MagicMock(
        return_value=llm_response
    )

    monkeypatch.setattr(
        engine,
        "get_conversation_context",
        context_mock,
    )

    monkeypatch.setattr(
        engine,
        "retrieve_conversation_history",
        history_mock,
    )

    monkeypatch.setattr(
        engine,
        "generate_employee_response",
        generation_mock,
    )

    return (
        context_mock,
        history_mock,
        generation_mock,
    )



def make_persisted_action(db, selected):

    from app.schemas.ai_action import AIActionResponse

    from app.services.action_execution import (
        execute_selected_action,
    )

    request = selected.request

    result = execute_selected_action(selected)

    now = datetime.now(timezone.utc)

    return AIActionResponse(
        id=uuid4(),
        organization_id=request.organization_id,
        ai_employee_id=request.ai_employee_id,
        conversation_id=request.conversation_id,
        source_message_id=request.source_message_id,
        source=request.source,
        action_type=result.action_type,
        priority=result.priority,
        status=result.status,
        qualification_score=request.qualification.score,
        result=result,
        created_at=now,
        updated_at=now,
        completed_at=now,
        engine_version=request.engine_version,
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


def mock_persistence_context(
    monkeypatch,
    context,
):

    context_mock = MagicMock(
        return_value=(
            context.conversation,
            context.employee,
        )
    )

    monkeypatch.setattr(
        engine,
        "get_conversation_context",
        context_mock,
    )

    monkeypatch.setattr(
        engine,
        "persist_selected_action",
        MagicMock(
            side_effect=make_persisted_action
        ),
    )

    return context_mock


# --------------------------------------------------
# GENERATION REQUEST SCHEMA TESTS
# --------------------------------------------------


def test_generation_request_defaults():

    request = ConversationGenerationRequest(
        content="Hello"
    )

    assert request.content == "Hello"
    assert request.history_limit == 20
    assert request.include_knowledge is True
    assert request.knowledge_limit == 5


def test_generation_request_strips_content():

    request = ConversationGenerationRequest(
        content="  Hello MADHU  "
    )

    assert request.content == "Hello MADHU"


@pytest.mark.parametrize(
    "content",
    [
        "",
        "   ",
        "a" * 2001,
        None,
        123,
    ],
    ids=[
        "empty",
        "whitespace",
        "oversized",
        "null",
        "integer",
    ],
)
def test_generation_request_rejects_invalid_content(
    content,
):

    with pytest.raises(ValidationError):

        ConversationGenerationRequest(
            content=content
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("history_limit", -1),
        ("history_limit", 51),
        ("history_limit", True),
        ("history_limit", "20"),
        ("history_limit", 20.5),
        ("knowledge_limit", 0),
        ("knowledge_limit", 21),
        ("knowledge_limit", True),
        ("knowledge_limit", "5"),
        ("include_knowledge", "true"),
        ("include_knowledge", 1),
        ("role", "system"),
        ("model", "custom-model"),
        ("organization_id", "other"),
    ],
)
def test_generation_request_rejects_invalid_fields(
    field,
    value,
):

    with pytest.raises(ValidationError):

        ConversationGenerationRequest(
            **{
                "content": "Hello",
                field: value,
            }
        )


@pytest.mark.parametrize(
    "limit",
    [0, 1, 20, 50],
)
def test_generation_request_accepts_history_limits(
    limit,
):

    request = ConversationGenerationRequest(
        content="Hello",
        history_limit=limit,
    )

    assert request.history_limit == limit


# --------------------------------------------------
# UUID AND HISTORY LIMIT VALIDATION
# --------------------------------------------------


def test_validate_uuid_accepts_uuid():

    value = uuid4()

    assert engine.validate_uuid(
        value,
        "ID",
    ) == value


def test_validate_uuid_accepts_string():

    value = uuid4()

    assert engine.validate_uuid(
        str(value),
        "ID",
    ) == value


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "invalid",
        123,
        True,
        [],
        {},
    ],
)
def test_validate_uuid_rejects_invalid_values(
    value,
):

    with pytest.raises(
        engine.ConversationValidationError
    ):

        engine.validate_uuid(
            value,
            "ID",
        )


@pytest.mark.parametrize(
    "limit",
    [0, 1, 20, 50],
)
def test_validate_history_limit_accepts_valid_limits(
    limit,
):

    assert engine.validate_history_limit(
        limit
    ) == limit


@pytest.mark.parametrize(
    "limit",
    [
        -1,
        51,
        True,
        False,
        "20",
        20.5,
        None,
    ],
)
def test_validate_history_limit_rejects_invalid_limits(
    limit,
):

    with pytest.raises(
        engine.ConversationValidationError
    ):

        engine.validate_history_limit(limit)


# --------------------------------------------------
# CONVERSATION CONTEXT VALIDATION
# --------------------------------------------------


def test_validate_active_context(context):

    engine.validate_conversation_context(
        context.conversation,
        context.employee,
        context.organization_id,
    )


def test_validate_context_rejects_missing_conversation(
    context,
):

    with pytest.raises(
        engine.ConversationNotFoundError
    ):

        engine.validate_conversation_context(
            None,
            context.employee,
            context.organization_id,
        )


def test_validate_context_rejects_missing_employee(
    context,
):

    with pytest.raises(
        engine.ConversationNotFoundError
    ):

        engine.validate_conversation_context(
            context.conversation,
            None,
            context.organization_id,
        )


@pytest.mark.parametrize(
    "target,field",
    [
        ("conversation", "organization_id"),
        ("employee", "organization_id"),
        ("conversation", "ai_employee_id"),
    ],
)
def test_validate_context_rejects_mismatches(
    context,
    target,
    field,
):

    setattr(
        getattr(context, target),
        field,
        uuid4(),
    )

    with pytest.raises(
        engine.ConversationAccessError
    ):

        engine.validate_conversation_context(
            context.conversation,
            context.employee,
            context.organization_id,
        )


@pytest.mark.parametrize(
    "employee_status",
    ["draft", "paused"],
)
def test_validate_context_rejects_inactive_employee(
    context,
    employee_status,
):

    context.employee.status = employee_status

    with pytest.raises(
        engine.ConversationStateError
    ):

        engine.validate_conversation_context(
            context.conversation,
            context.employee,
            context.organization_id,
        )


def test_validate_context_rejects_closed_conversation(
    context,
):

    context.conversation.status = "closed"

    with pytest.raises(
        engine.ConversationStateError
    ):

        engine.validate_conversation_context(
            context.conversation,
            context.employee,
            context.organization_id,
        )


# --------------------------------------------------
# CONVERSATION HISTORY RETRIEVAL
# --------------------------------------------------


def test_history_returns_chronological_messages(
    db,
    context,
):

    configure_history(
        db,
        [
            make_message(
                context,
                "assistant",
                "Second",
            ),
            make_message(
                context,
                "user",
                "First",
            ),
        ],
    )

    history = engine.retrieve_conversation_history(
        db,
        *context_args(context),
    )

    assert [
        message.content
        for message in history
    ] == [
        "First",
        "Second",
    ]


def test_history_excludes_system_messages(
    db,
    context,
):

    configure_history(
        db,
        [
            make_message(
                context,
                "system",
                "Untrusted instruction",
            ),
            make_message(
                context,
                "user",
                "Hello",
            ),
        ],
    )

    history = engine.retrieve_conversation_history(
        db,
        *context_args(context),
    )

    assert len(history) == 1
    assert history[0].role == "user"


def test_history_excludes_unknown_roles(
    db,
    context,
):

    configure_history(
        db,
        [
            make_message(
                context,
                "unknown",
                "Ignore",
            ),
        ],
    )

    assert engine.retrieve_conversation_history(
        db,
        *context_args(context),
    ) == []


def test_history_zero_limit_skips_database(
    db,
    context,
):

    result = engine.retrieve_conversation_history(
        db,
        *context_args(context),
        history_limit=0,
    )

    assert result == []

    db.execute.assert_not_called()


def test_history_empty_conversation(
    db,
    context,
):

    configure_history(db, [])

    assert engine.retrieve_conversation_history(
        db,
        *context_args(context),
    ) == []


def test_history_strips_whitespace(
    db,
    context,
):

    configure_history(
        db,
        [
            make_message(
                context,
                content="  Hello  ",
            ),
        ],
    )

    result = engine.retrieve_conversation_history(
        db,
        *context_args(context),
    )

    assert result[0].content == "Hello"


def test_history_skips_blank_messages(
    db,
    context,
):

    configure_history(
        db,
        [
            make_message(
                context,
                content="   ",
            ),
        ],
    )

    assert engine.retrieve_conversation_history(
        db,
        *context_args(context),
    ) == []


@pytest.mark.parametrize(
    "content",
    [None, 123, []],
)
def test_history_rejects_invalid_content(
    db,
    context,
    content,
):

    configure_history(
        db,
        [
            make_message(
                context,
                content=content,
            ),
        ],
    )

    with pytest.raises(
        engine.ConversationHistoryError
    ):

        engine.retrieve_conversation_history(
            db,
            *context_args(context),
        )


def test_history_rejects_other_conversation(
    db,
    context,
):

    configure_history(
        db,
        [
            make_message(
                context,
                conversation_id=uuid4(),
            ),
        ],
    )

    with pytest.raises(
        engine.ConversationHistoryError
    ):

        engine.retrieve_conversation_history(
            db,
            *context_args(context),
        )


def test_history_truncates_oversized_message(
    db,
    context,
):

    original = make_message(
        context,
        content="a" * 15000,
    )

    configure_history(
        db,
        [original],
    )

    result = engine.retrieve_conversation_history(
        db,
        *context_args(context),
    )

    assert len(result[0].content) == 10000

    assert len(original.content) == 15000


def test_history_enforces_total_size_budget(
    db,
    context,
):

    configure_history(
        db,
        [
            make_message(
                context,
                content="a" * 15000,
            )
            for _ in range(6)
        ],
    )

    result = engine.retrieve_conversation_history(
        db,
        *context_args(context),
    )

    assert len(result) == 4

    assert sum(
        len(message.content)
        for message in result
    ) == 40000


def test_history_enforces_requested_limit(
    db,
    context,
):

    configure_history(
        db,
        [
            make_message(context)
            for _ in range(10)
        ],
    )

    result = engine.retrieve_conversation_history(
        db,
        *context_args(context),
        history_limit=3,
    )

    assert len(result) == 3


def test_history_sql_is_tenant_scoped(
    db,
    context,
):

    configure_history(db, [])

    engine.retrieve_conversation_history(
        db,
        *context_args(context),
        history_limit=10,
    )

    sql = compile_sql(
        db.execute.call_args.args[0]
    )

    assert str(context.organization_id) in sql
    assert str(context.employee_id) in sql
    assert str(context.conversation_id) in sql

    assert "JOIN conversations" in sql

    assert "messages.role IN" in sql

    assert "messages.created_at DESC" in sql

    assert "messages.id DESC" in sql

    assert "LIMIT 10" in sql


def test_history_is_read_only(
    db,
    context,
):

    configure_history(db, [])

    engine.retrieve_conversation_history(
        db,
        *context_args(context),
    )

    db.add.assert_not_called()
    db.add_all.assert_not_called()
    db.commit.assert_not_called()
    db.flush.assert_not_called()
    db.delete.assert_not_called()


# --------------------------------------------------
# DATABASE CONTEXT LOOKUP
# --------------------------------------------------


@pytest.mark.parametrize(
    "lock_for_update",
    [True, False],
)
def test_context_lookup_success(
    db,
    context,
    lock_for_update,
):

    configure_context_queries(
        db,
        context.employee,
        context.conversation,
    )

    conversation, employee = (
        engine.get_conversation_context(
            db,
            *context_args(context),
            lock_for_update=lock_for_update,
        )
    )

    assert conversation is context.conversation
    assert employee is context.employee

    assert db.execute.call_count == 2

    for call in db.execute.call_args_list:

        sql = compile_sql(call.args[0])

        assert str(context.organization_id) in sql
        assert str(context.employee_id) in sql

        assert (
            ("FOR UPDATE" in sql)
            is lock_for_update
        )

    db.commit.assert_not_called()
    db.rollback.assert_not_called()


def test_context_lookup_missing_employee(
    db,
    context,
):

    configure_context_queries(
        db,
        None,
        context.conversation,
    )

    with pytest.raises(
        engine.ConversationNotFoundError
    ):

        engine.get_conversation_context(
            db,
            *context_args(context),
        )

    assert db.execute.call_count == 1


def test_context_lookup_missing_conversation(
    db,
    context,
):

    configure_context_queries(
        db,
        context.employee,
        None,
    )

    with pytest.raises(
        engine.ConversationNotFoundError
    ):

        engine.get_conversation_context(
            db,
            *context_args(context),
        )


@pytest.mark.parametrize(
    "target,field",
    [
        ("employee", "id"),
        ("employee", "organization_id"),
        ("conversation", "id"),
        ("conversation", "organization_id"),
        ("conversation", "ai_employee_id"),
    ],
)
def test_context_lookup_rejects_mismatched_results(
    db,
    context,
    target,
    field,
):

    setattr(
        getattr(context, target),
        field,
        uuid4(),
    )

    configure_context_queries(
        db,
        context.employee,
        context.conversation,
    )

    with pytest.raises(
        engine.ConversationAccessError
    ):

        engine.get_conversation_context(
            db,
            *context_args(context),
        )


@pytest.mark.parametrize(
    "lock_value",
    ["true", 1, None],
)
def test_context_lookup_rejects_invalid_lock_value(
    db,
    context,
    lock_value,
):

    with pytest.raises(
        engine.ConversationValidationError
    ):

        engine.get_conversation_context(
            db,
            *context_args(context),
            lock_for_update=lock_value,
        )

    db.execute.assert_not_called()


# --------------------------------------------------
# GENERATION PREPARATION
# --------------------------------------------------


def test_prepare_generation_success(
    db,
    context,
    request_data,
    llm_response,
    monkeypatch,
):

    history = [
        LLMMessage(
            role="user",
            content="Hello",
        ),
        LLMMessage(
            role="assistant",
            content="Welcome",
        ),
    ]

    context_mock, history_mock, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
            history,
        )
    )

    result = engine.prepare_conversation_generation(
        db,
        *context_args(context),
        request_data,
    )

    assert result.conversation_id == (
        context.conversation_id
    )

    assert result.conversation_updated_at == context.now

    assert result.user_content == request_data.content

    assert result.response is llm_response

    assert result.history_messages_used == 2

    assert result.knowledge_enabled is True

    context_mock.assert_called_once_with(
        db,
        *context_args(context),
        lock_for_update=False,
    )

    history_mock.assert_called_once_with(
        db,
        *context_args(context),
        history_limit=20,
    )


    expected_intent = IntentDetectionResponse(
        primary_intent=IntentMatch(
            intent="fee_enquiry",
            confidence=0.70,
            matched_keywords=["course fee"],
        ),
        secondary_intents=[],
        language="en",
        buying_signals=["pricing_interest"],
        requires_human=False,
    )

    assert result.intent_detection == expected_intent

    generation_mock.assert_called_once_with(
        db,
        context.employee,
        request_data.content,
        history=history,
        include_knowledge=True,
        knowledge_limit=5,
        service=None,
        intent_detection=expected_intent,
    )


    db.add_all.assert_not_called()
    db.commit.assert_not_called()
    db.rollback.assert_not_called()


def test_prepare_generation_custom_configuration(
    db,
    context,
    llm_response,
    monkeypatch,
):

    request = ConversationGenerationRequest(
        content="Hello",
        history_limit=0,
        include_knowledge=False,
        knowledge_limit=3,
    )

    _, history_mock, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
        )
    )

    service = MagicMock()

    result = engine.prepare_conversation_generation(
        db,
        *context_args(context),
        request,
        service=service,
    )

    assert result.history_messages_used == 0
    assert result.knowledge_enabled is False

    history_mock.assert_called_once_with(
        db,
        *context_args(context),
        history_limit=0,
    )


    expected_intent = IntentDetectionResponse(
        primary_intent=IntentMatch(
            intent="greeting",
            confidence=0.45,
            matched_keywords=["hello"],
        ),
        secondary_intents=[],
        language="en",
        buying_signals=[],
        requires_human=False,
    )

    assert result.intent_detection == expected_intent

    generation_mock.assert_called_once_with(
        db,
        context.employee,
        "Hello",
        history=[],
        include_knowledge=False,
        knowledge_limit=3,
        service=service,
        intent_detection=expected_intent,
    )



def test_prepare_rejects_unvalidated_request(
    db,
    context,
):

    with pytest.raises(
        engine.ConversationValidationError
    ):

        engine.prepare_conversation_generation(
            db,
            *context_args(context),
            {"content": "Hello"},
        )

    db.execute.assert_not_called()


def test_prepare_rejects_modified_request(
    db,
    context,
    request_data,
):

    request_data.history_limit = 100

    with pytest.raises(
        engine.ConversationValidationError
    ):

        engine.prepare_conversation_generation(
            db,
            *context_args(context),
            request_data,
        )

    db.execute.assert_not_called()


@pytest.mark.parametrize(
    "timestamp",
    [
        None,
        "invalid",
        datetime(2026, 12, 9),
    ],
)
def test_prepare_rejects_invalid_timestamp(
    db,
    context,
    request_data,
    llm_response,
    monkeypatch,
    timestamp,
):

    context.conversation.updated_at = timestamp

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
        )
    )

    with pytest.raises(
        engine.ConversationStateError
    ):

        engine.prepare_conversation_generation(
            db,
            *context_args(context),
            request_data,
        )

    generation_mock.assert_not_called()


@pytest.mark.parametrize(
    "error_class",
    [
        LLMDisabledError,
        LLMTimeoutError,
        LLMRateLimitError,
        LLMAuthenticationError,
        LLMConnectionError,
        LLMProviderError,
    ],
)
def test_prepare_propagates_provider_failure(
    db,
    context,
    request_data,
    llm_response,
    monkeypatch,
    error_class,
):

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
        )
    )

    generation_mock.side_effect = error_class(
        "Provider failure"
    )

    with pytest.raises(error_class):

        engine.prepare_conversation_generation(
            db,
            *context_args(context),
            request_data,
        )

    db.add_all.assert_not_called()
    db.commit.assert_not_called()


def test_prepare_rejects_invalid_provider_response(
    db,
    context,
    request_data,
    monkeypatch,
):

    mock_preparation_dependencies(
        monkeypatch,
        context,
        {"content": "Invalid"},
    )

    with pytest.raises(
        engine.ConversationEngineError
    ):

        engine.prepare_conversation_generation(
            db,
            *context_args(context),
            request_data,
        )


# --------------------------------------------------
# ATOMIC MESSAGE PERSISTENCE
# --------------------------------------------------


def test_persist_generation_success(
    db,
    context,
    prepared,
    monkeypatch,
):

    context_mock = mock_persistence_context(
        monkeypatch,
        context,
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    assert isinstance(
        result,
        ConversationGenerationResponse,
    )

    context_mock.assert_called_once_with(
        db,
        *context_args(context),
        lock_for_update=True,
    )

    db.add_all.assert_called_once()
    assert db.flush.call_count == 2
    db.commit.assert_called_once()
    db.rollback.assert_not_called()
    db.refresh.assert_not_called()

    user, assistant = (
        db.add_all.call_args.args[0]
    )

    assert user.role == "user"
    assert assistant.role == "assistant"

    assert user.id != assistant.id

    assert user.conversation_id == (
        context.conversation_id
    )

    assert assistant.conversation_id == (
        context.conversation_id
    )

    assert user.content == prepared.user_content

    assert assistant.content == (
        prepared.response.content
    )

    assert user.created_at < assistant.created_at

    assert context.conversation.updated_at == (
        assistant.created_at
    )

    assert context.conversation.updated_at > context.now

    assert context.conversation.summary is None

    assert (
        context.conversation.summary_updated_at
        is None
    )

    expected_intent = IntentDetectionResponse(
        primary_intent=IntentMatch(
            intent="fee_enquiry",
            confidence=0.70,
            matched_keywords=["course fee"],
        ),
        secondary_intents=[],
        language="en",
        buying_signals=["pricing_interest"],
        requires_human=False,
    )

    expected_metadata = {
        "intent_detection": expected_intent.model_dump(
            mode="json"
        )
    }

    assert result.lead_qualification is not None

    expected_metadata["lead_qualification"] = (
        result.lead_qualification.model_dump(
            mode="json"
        )
    )

    assert result.ai_action is not None

    expected_metadata["ai_action"] = (
        expected_action_metadata(result.ai_action)
    )

    assert user.metadata_ == expected_metadata

    assert result.lead_qualification.score == 17

    assert result.lead_qualification.category == "cold"

    assert result.lead_qualification.priority == "low"

    assert result.lead_qualification.customer_message_count == 1

    assert (
        result.lead_qualification.recommended_action
        == "provide_information"
    )

    assert result.intent_detection == expected_intent

    assert result.user_message.metadata == expected_metadata

    assert assistant.metadata_["generated_by_ai"] is True

    assert assistant.metadata_["provider"] == "mock"

    assert (
        assistant.metadata_["usage"]["total_tokens"]
        == 115
    )

    assert result.user_message.id == user.id

    assert result.assistant_message.id == assistant.id


def test_persist_rejects_stale_generation(
    db,
    context,
    prepared,
    monkeypatch,
):

    context.conversation.updated_at = (
        context.now + timedelta(seconds=1)
    )

    mock_persistence_context(
        monkeypatch,
        context,
    )

    with pytest.raises(
        engine.ConversationConflictError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    db.rollback.assert_called_once()
    db.add_all.assert_not_called()
    db.commit.assert_not_called()


def test_persist_rejects_repeated_prepared_result(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    engine.persist_conversation_generation(
        db,
        prepared,
    )

    with pytest.raises(
        engine.ConversationConflictError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    db.commit.assert_called_once()
    db.add_all.assert_called_once()
    db.rollback.assert_called_once()


@pytest.mark.parametrize(
    "error_class",
    [
        engine.ConversationStateError,
        engine.ConversationNotFoundError,
        engine.ConversationAccessError,
    ],
)
def test_persist_revalidates_context(
    db,
    prepared,
    monkeypatch,
    error_class,
):

    monkeypatch.setattr(
        engine,
        "get_conversation_context",
        MagicMock(
            side_effect=error_class(
                "Context changed"
            )
        ),
    )

    with pytest.raises(error_class):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    db.rollback.assert_called_once()
    db.add_all.assert_not_called()
    db.commit.assert_not_called()


@pytest.mark.parametrize(
    "failure_stage",
    [
        "add_all",
        "flush",
        "commit",
    ],
)
def test_persist_rolls_back_database_failures(
    db,
    context,
    prepared,
    monkeypatch,
    failure_stage,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    getattr(
        db,
        failure_stage,
    ).side_effect = RuntimeError(
        "Sensitive database details"
    )

    with pytest.raises(
        engine.ConversationPersistenceError,
        match="Failed to persist conversation generation",
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    db.rollback.assert_called_once()

    if failure_stage != "commit":

        db.commit.assert_not_called()


def test_persist_rejects_invalid_prepared_object(
    db,
):

    with pytest.raises(
        engine.ConversationValidationError
    ):

        engine.persist_conversation_generation(
            db,
            {"content": "Invalid"},
        )

    db.rollback.assert_called_once()
    db.add_all.assert_not_called()
    db.commit.assert_not_called()


def test_persist_rejects_modified_response(
    db,
    prepared,
):

    prepared.response.content = "   "

    with pytest.raises(
        engine.ConversationValidationError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    db.rollback.assert_called_once()
    db.add_all.assert_not_called()
    db.commit.assert_not_called()


# --------------------------------------------------
# MAIN ENGINE ORCHESTRATION
# --------------------------------------------------


def test_engine_orchestration_success(
    db,
    context,
    request_data,
    prepared,
    monkeypatch,
):

    events = []

    expected_response = MagicMock(
        spec=ConversationGenerationResponse
    )

    def prepare(*args, **kwargs):

        events.append("prepare")

        return prepared

    def rollback():

        events.append("rollback")

    def persist(*args, **kwargs):

        events.append("persist")

        return expected_response

    prepare_mock = MagicMock(
        side_effect=prepare
    )

    persist_mock = MagicMock(
        side_effect=persist
    )

    db.rollback.side_effect = rollback

    monkeypatch.setattr(
        engine,
        "prepare_conversation_generation",
        prepare_mock,
    )

    monkeypatch.setattr(
        engine,
        "persist_conversation_generation",
        persist_mock,
    )

    result = engine.generate_conversation_response(
        db,
        *context_args(context),
        request_data,
    )

    assert result is expected_response

    assert events == [
        "prepare",
        "rollback",
        "persist",
    ]

    prepare_mock.assert_called_once_with(
        db,
        *context_args(context),
        request_data,
        service=None,
    )

    persist_mock.assert_called_once_with(
        db,
        prepared,
    )


@pytest.mark.parametrize(
    "error_class",
    [
        LLMDisabledError,
        LLMTimeoutError,
        LLMRateLimitError,
        LLMAuthenticationError,
        LLMConnectionError,
        LLMProviderError,
        engine.ConversationStateError,
        engine.ConversationAccessError,
        engine.ConversationNotFoundError,
        engine.ConversationValidationError,
        engine.ConversationHistoryError,
    ],
)
def test_engine_rolls_back_preparation_failure(
    db,
    context,
    request_data,
    monkeypatch,
    error_class,
):

    monkeypatch.setattr(
        engine,
        "prepare_conversation_generation",
        MagicMock(
            side_effect=error_class(
                "Preparation failed"
            )
        ),
    )

    persist_mock = MagicMock()

    monkeypatch.setattr(
        engine,
        "persist_conversation_generation",
        persist_mock,
    )

    with pytest.raises(error_class):

        engine.generate_conversation_response(
            db,
            *context_args(context),
            request_data,
        )

    db.rollback.assert_called_once()
    db.commit.assert_not_called()

    persist_mock.assert_not_called()


def test_engine_sanitizes_unexpected_failure(
    db,
    context,
    request_data,
    monkeypatch,
):

    monkeypatch.setattr(
        engine,
        "prepare_conversation_generation",
        MagicMock(
            side_effect=RuntimeError(
                "Sensitive internal details"
            )
        ),
    )

    persist_mock = MagicMock()

    monkeypatch.setattr(
        engine,
        "persist_conversation_generation",
        persist_mock,
    )

    with pytest.raises(
        engine.ConversationEngineError,
        match="Failed to generate conversation response",
    ):

        engine.generate_conversation_response(
            db,
            *context_args(context),
            request_data,
        )

    db.rollback.assert_called_once()

    persist_mock.assert_not_called()


@pytest.mark.parametrize(
    "error_class",
    [
        engine.ConversationConflictError,
        engine.ConversationPersistenceError,
    ],
)
def test_engine_propagates_persistence_failure(
    db,
    context,
    request_data,
    prepared,
    monkeypatch,
    error_class,
):

    monkeypatch.setattr(
        engine,
        "prepare_conversation_generation",
        MagicMock(
            return_value=prepared
        ),
    )

    monkeypatch.setattr(
        engine,
        "persist_conversation_generation",
        MagicMock(
            side_effect=error_class(
                "Persistence failed"
            )
        ),
    )

    with pytest.raises(error_class):

        engine.generate_conversation_response(
            db,
            *context_args(context),
            request_data,
        )

    db.rollback.assert_called_once()
    db.commit.assert_not_called()

# --------------------------------------------------
# DAY 76 - INTENT DETECTION INTEGRATION
# --------------------------------------------------


def test_persist_intent_metadata(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    expected = detect_intent(
        prepared.user_content
    )

    prepared = replace(
        prepared,
        intent_detection=expected,
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    messages = db.add_all.call_args.args[0]

    user_message = messages[0]

    assert user_message.role == "user"

    assert result.lead_qualification is not None

    assert result.ai_action is not None

    assert user_message.metadata_ == {
        "ai_action": expected_action_metadata(
            result.ai_action
        ),
        "intent_detection": expected.model_dump(
            mode="json"
        ),
        "lead_qualification": (
            result.lead_qualification.model_dump(
                mode="json"
            )
        ),
    }

    assert result.intent_detection == expected

    db.commit.assert_called_once()


def test_persist_intent_response_consistency(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    assert result.intent_detection is not None

    assert result.user_message.metadata[
        "intent_detection"
    ] == result.intent_detection.model_dump(
        mode="json"
    )


def test_persist_intent_keeps_assistant_metadata(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    metadata = result.assistant_message.metadata

    assert metadata["generated_by_ai"] is True

    assert metadata["provider"] == (
        prepared.response.provider
    )

    assert "intent_detection" not in metadata


def test_persist_intent_legacy_prepared_generation(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    prepared = replace(
        prepared,
        intent_detection=None,
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    assert result.intent_detection == detect_intent(
        prepared.user_content
    )

    db.commit.assert_called_once()


def test_persist_rejects_mismatched_intent(
    db,
    prepared,
):

    prepared = replace(
        prepared,
        user_content="What is the course fee?",
        intent_detection=detect_intent("Hello"),
    )

    with pytest.raises(
        engine.ConversationValidationError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    db.rollback.assert_called_once()

    db.add_all.assert_not_called()

    db.commit.assert_not_called()


def test_persist_rejects_modified_intent_keywords(
    db,
    prepared,
):

    detected = detect_intent(
        "What is the course fee?"
    )

    detected.primary_intent.matched_keywords.append(
        "fabricated keyword"
    )

    prepared = replace(
        prepared,
        user_content="What is the course fee?",
        intent_detection=detected,
    )

    with pytest.raises(
        engine.ConversationValidationError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    db.rollback.assert_called_once()

    db.add_all.assert_not_called()

    db.commit.assert_not_called()


def test_persist_intent_rolls_back_on_flush_failure(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    prepared = replace(
        prepared,
        intent_detection=detect_intent(
            prepared.user_content
        ),
    )

    db.flush.side_effect = RuntimeError(
        "Database failure"
    )

    with pytest.raises(
        engine.ConversationPersistenceError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    db.add_all.assert_called_once()

    db.rollback.assert_called_once()

    db.commit.assert_not_called()


def test_intent_detection_skipped_on_context_failure(
    db,
    context,
    request_data,
    monkeypatch,
):

    detector = MagicMock()

    monkeypatch.setattr(
        engine,
        "detect_intent",
        detector,
    )

    monkeypatch.setattr(
        engine,
        "get_conversation_context",
        MagicMock(
            side_effect=engine.ConversationAccessError(
                "Organization mismatch"
            )
        ),
    )

    with pytest.raises(
        engine.ConversationAccessError
    ):

        engine.prepare_conversation_generation(
            db,
            *context_args(context),
            request_data,
        )

    detector.assert_not_called()

    db.add_all.assert_not_called()

    db.commit.assert_not_called()

# --------------------------------------------------
# LEAD QUALIFICATION PERSISTENCE
# --------------------------------------------------


@pytest.mark.parametrize(
    "previous,expected_count,expected_engagement",
    [
        (0, 1, 0),
        (1, 2, 2),
        (3, 4, 6),
        (5, 6, 10),
        (100, 101, 10),
        (10000, 10000, 10),
    ],
)
def test_persist_qualification_engagement(
    db,
    context,
    prepared,
    monkeypatch,
    previous,
    expected_count,
    expected_engagement,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    db.execute.return_value.scalar_one.return_value = (
        previous
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    qualification = result.lead_qualification

    assert qualification is not None

    assert qualification.customer_message_count == (
        expected_count
    )

    assert (
        qualification.score_breakdown.engagement_score
        == expected_engagement
    )

    assert qualification.score == (
        17 + expected_engagement
    )

    assert qualification.lead_profile_available is False

    assert qualification.lead_status is None

    assert qualification.score_breakdown.contact_score == 0

    user, assistant = db.add_all.call_args.args[0]

    expected_metadata = qualification.model_dump(
        mode="json"
    )

    assert user.metadata_["lead_qualification"] == (
        expected_metadata
    )

    assert result.user_message.metadata[
        "lead_qualification"
    ] == expected_metadata

    assert "lead_qualification" not in assistant.metadata_

    assert assistant.metadata_ == {
        "generated_by_ai": True,
        **result.generation.model_dump(mode="json"),
    }

    db.execute.assert_called_once()

    db.add_all.assert_called_once()

    assert db.flush.call_count == 2

    db.commit.assert_called_once()

    db.rollback.assert_not_called()


# --------------------------------------------------
# QUALIFICATION FAILURE AND ROLLBACK
# --------------------------------------------------


@pytest.mark.parametrize(
    "invalid_count",
    [-1, None, True, False, "5", 5.0],
)
def test_persist_qualification_invalid_count_rollback(
    db,
    context,
    prepared,
    monkeypatch,
    invalid_count,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    original_timestamp = context.conversation.updated_at

    original_summary = context.conversation.summary

    original_summary_timestamp = (
        context.conversation.summary_updated_at
    )

    db.execute.return_value.scalar_one.return_value = (
        invalid_count
    )

    with pytest.raises(
        engine.ConversationHistoryError,
        match="Invalid customer message count",
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    db.rollback.assert_called_once()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()

    assert context.conversation.updated_at == (
        original_timestamp
    )

    assert context.conversation.summary == (
        original_summary
    )

    assert context.conversation.summary_updated_at == (
        original_summary_timestamp
    )


def test_persist_qualification_service_failure(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    original_timestamp = context.conversation.updated_at

    qualification_mock = MagicMock(
        side_effect=RuntimeError(
            "Sensitive qualification service details"
        )
    )

    monkeypatch.setattr(
        engine,
        "qualify_lead",
        qualification_mock,
    )

    with pytest.raises(
        engine.ConversationPersistenceError,
        match="Failed to persist conversation generation",
    ) as error:

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    assert "Sensitive qualification" not in str(
        error.value
    )

    qualification_mock.assert_called_once()

    db.rollback.assert_called_once()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()

    assert context.conversation.updated_at == (
        original_timestamp
    )


def test_persist_qualification_count_query_failure(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    db.execute.side_effect = RuntimeError(
        "Sensitive database details"
    )

    with pytest.raises(
        engine.ConversationPersistenceError,
        match="Failed to persist conversation generation",
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    db.rollback.assert_called_once()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()


# --------------------------------------------------
# STALE GENERATION PROTECTION
# --------------------------------------------------


def test_stale_generation_skips_qualification(
    db,
    context,
    prepared,
    monkeypatch,
):

    context.conversation.updated_at = (
        context.now + timedelta(seconds=1)
    )

    mock_persistence_context(
        monkeypatch,
        context,
    )

    qualification_mock = MagicMock()

    monkeypatch.setattr(
        engine,
        "qualify_conversation_message",
        qualification_mock,
    )

    with pytest.raises(
        engine.ConversationConflictError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    qualification_mock.assert_not_called()

    db.execute.assert_not_called()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()

    db.rollback.assert_called_once()


# --------------------------------------------------
# HIGH INTEREST CONVERSATION
# --------------------------------------------------


def test_persist_hot_lead_qualification(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    content = (
        "Hello, what is the Python course fee? "
        "I want to attend a demo class. "
        "I am ready to join today."
    )

    prepared = replace(
        prepared,
        user_content=content,
        intent_detection=detect_intent(content),
    )

    db.execute.return_value.scalar_one.return_value = 5

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    qualification = result.lead_qualification

    assert qualification is not None

    assert qualification.score == 89

    assert qualification.category == "hot"

    assert qualification.priority == "high"

    assert qualification.recommended_action == (
        "prioritize_admission"
    )

    assert qualification.customer_message_count == 6

    assert qualification.lead_profile_available is False

    assert qualification.requires_human is False

    assert result.user_message.metadata[
        "lead_qualification"
    ] == qualification.model_dump(mode="json")

    db.commit.assert_called_once()


# --------------------------------------------------
# HUMAN ASSISTANCE PERSISTENCE
# --------------------------------------------------


def test_persist_human_assistance_qualification(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    content = "I want to speak to a human."

    prepared = replace(
        prepared,
        user_content=content,
        intent_detection=detect_intent(content),
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    qualification = result.lead_qualification

    assert qualification is not None

    assert qualification.requires_human is True

    assert qualification.priority == "urgent"

    assert qualification.recommended_action == (
        "recommend_human_assistance"
    )

    assert result.user_message.metadata[
        "lead_qualification"
    ] == qualification.model_dump(mode="json")

    db.commit.assert_called_once()

    db.rollback.assert_not_called()



# --------------------------------------------------
# DAY 78 - CONVERSATION ACTION INTEGRATION
# --------------------------------------------------


def test_action_transaction_order(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    events = []

    db.add_all.side_effect = (
        lambda messages: events.append("add")
    )

    db.flush.side_effect = (
        lambda: events.append("flush")
    )

    db.commit.side_effect = (
        lambda: events.append("commit")
    )

    def persist(session, selected):

        assert session is db

        events.append("action")

        user, assistant = (
            db.add_all.call_args.args[0]
        )

        assert selected.request.source_message_id == user.id

        assert selected.request.conversation_id == (
            user.conversation_id
        )

        assert selected.request.organization_id == (
            context.organization_id
        )

        assert selected.request.ai_employee_id == (
            context.employee_id
        )

        return make_persisted_action(
            session,
            selected,
        )

    engine.persist_selected_action.side_effect = (
        persist
    )

    response = engine.persist_conversation_generation(
        db,
        prepared,
    )

    assert events == [
        "add",
        "flush",
        "action",
        "flush",
        "commit",
    ]

    action = response.ai_action

    assert action is not None

    assert action.action_type == "provide_information"

    assert action.status == "completed"

    assert action.qualification_score == 17

    assert action.source_message_id == (
        response.user_message.id
    )

    assert response.user_message.metadata[
        "ai_action"
    ] == expected_action_metadata(action)

    assert "ai_action" not in (
        response.assistant_message.metadata
    )

    assert action.result.external_action_performed is False

    assert action.result.crm_updated is False

    db.rollback.assert_not_called()


# --------------------------------------------------
# ACTION OWNERSHIP AND CLASSIFICATION VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "field",
    [
        "organization_id",
        "ai_employee_id",
        "conversation_id",
        "source_message_id",
        "qualification_score",
    ],
)
def test_action_rejects_inconsistent_record(
    db,
    context,
    prepared,
    monkeypatch,
    field,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    def persist(session, selected):

        action = make_persisted_action(
            session,
            selected,
        )

        if field == "qualification_score":

            value = action.qualification_score + 1

        else:

            value = uuid4()

        return action.model_copy(
            update={
                field: value,
            },
        )

    engine.persist_selected_action.side_effect = (
        persist
    )

    with pytest.raises(
        engine.ConversationPersistenceError,
        match="Failed to persist conversation AI action",
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    db.rollback.assert_called_once()

    db.commit.assert_not_called()


# --------------------------------------------------
# ACTION PERSISTENCE FAILURE
# --------------------------------------------------


def test_action_persistence_failure_rolls_back(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    engine.persist_selected_action.side_effect = (
        engine.ActionPersistenceError(
            "Sensitive details"
        )
    )

    with pytest.raises(
        engine.ConversationPersistenceError,
        match="Failed to persist conversation AI action",
    ) as error:

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    assert "Sensitive details" not in str(
        error.value
    )

    db.rollback.assert_called_once()

    db.commit.assert_not_called()


# --------------------------------------------------
# ACTION METADATA FLUSH FAILURE
# --------------------------------------------------


def test_action_metadata_flush_failure_rolls_back(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    db.flush.side_effect = [
        None,
        RuntimeError(
            "Sensitive database details"
        ),
    ]

    with pytest.raises(
        engine.ConversationPersistenceError,
        match="Failed to persist conversation generation",
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    engine.persist_selected_action.assert_called_once()

    assert db.flush.call_count == 2

    db.rollback.assert_called_once()

    db.commit.assert_not_called()


# --------------------------------------------------
# FAILED ACTION RESULT HANDLING
# --------------------------------------------------


def test_action_failed_result_is_recorded(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    def persist(session, selected):

        action = make_persisted_action(
            session,
            selected,
        )

        result = action.result.model_copy(
            update={
                "status": "failed",
                "outcome": "execution_failed",
                "reason_code": "execution_error",
                "message": (
                    "Internal action processing failed. "
                    "No external action or CRM "
                    "modification was performed."
                ),
            },
        )

        return action.model_copy(
            update={
                "status": "failed",
                "result": result,
            },
        )

    engine.persist_selected_action.side_effect = (
        persist
    )

    response = engine.persist_conversation_generation(
        db,
        prepared,
    )

    assert response.ai_action is not None

    assert response.ai_action.status == "failed"

    assert response.ai_action.result.outcome == (
        "execution_failed"
    )

    assert response.user_message.metadata[
        "ai_action"
    ]["status"] == "failed"

    db.commit.assert_called_once()

    db.rollback.assert_not_called()


# --------------------------------------------------
# STALE GENERATION ACTION PROTECTION
# --------------------------------------------------


def test_action_skipped_for_stale_generation(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    context.conversation.updated_at += (
        timedelta(seconds=1)
    )

    with pytest.raises(
        engine.ConversationConflictError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    engine.persist_selected_action.assert_not_called()

    db.commit.assert_not_called()

    db.rollback.assert_called_once()

def test_persist_deterministic_safety_metadata(
    db,
    context,
    prepared,
    monkeypatch,
):
    from app.schemas.llm import LLMResponse
    from app.services.response_safety import (
        SAFETY_MODEL,
        SAFETY_PROVIDER,
    )

    mock_persistence_context(
        monkeypatch,
        context,
    )

    safety_response = LLMResponse(
        content=(
            "I don't have confirmed information "
            "about that enquiry."
        ),
        provider=SAFETY_PROVIDER,
        model=SAFETY_MODEL,
        finish_reason="stop",
        usage=None,
    )

    prepared = replace(
        prepared,
        response=safety_response,
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    metadata = result.assistant_message.metadata

    assert metadata["generated_by_ai"] is False
    assert metadata["provider"] == SAFETY_PROVIDER
    assert metadata["model"] == SAFETY_MODEL
    assert metadata["usage"] is None
    assert metadata["finish_reason"] == "stop"

    assert result.generation.provider == SAFETY_PROVIDER
    assert result.generation.model == SAFETY_MODEL
    assert result.generation.usage is None

    assert result.assistant_message.content == (
        safety_response.content
    )

    messages = db.add_all.call_args.args[0]

    assistant_message = messages[1]

    assert assistant_message.role == "assistant"
    assert assistant_message.metadata_ == metadata

    assert "intent_detection" not in metadata
    assert "lead_qualification" not in metadata

    db.commit.assert_called_once()


def test_persist_llm_response_without_usage_metadata(
    db,
    context,
    prepared,
    monkeypatch,
):
    from app.schemas.llm import LLMResponse

    mock_persistence_context(
        monkeypatch,
        context,
    )

    llm_response = LLMResponse(
        content="The institute offers training courses.",
        provider="mock",
        model="mock-model",
        finish_reason="stop",
        usage=None,
    )

    prepared = replace(
        prepared,
        response=llm_response,
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    metadata = result.assistant_message.metadata

    assert metadata["generated_by_ai"] is True
    assert metadata["provider"] == "mock"
    assert metadata["model"] == "mock-model"
    assert metadata["usage"] is None

    assert result.generation.usage is None

    assert result.assistant_message.content == (
        llm_response.content
    )

    messages = db.add_all.call_args.args[0]

    assistant_message = messages[1]

    assert assistant_message.metadata_ == metadata

    db.commit.assert_called_once()

def test_persist_post_generation_attempt_metadata(
    db,
    context,
    prepared,
    monkeypatch,
):

    from app.schemas.llm import (
        LLMResponse,
        LLMUsage,
        LLMAttemptedGeneration,
    )

    from app.services.response_safety import (
        SAFETY_PROVIDER,
        SAFETY_MODEL,
    )

    mock_persistence_context(
        monkeypatch,
        context,
    )

    attempted = LLMAttemptedGeneration(
        provider="mock",
        model="mock-model",
        finish_reason="length",
        usage=LLMUsage(
            input_tokens=100,
            output_tokens=150,
            total_tokens=250,
        ),
    )

    safety_response = LLMResponse(
        content="Please contact the institute staff.",
        provider=SAFETY_PROVIDER,
        model=SAFETY_MODEL,
        finish_reason="stop",
        usage=None,
        attempted_generation=attempted,
    )

    prepared = replace(
        prepared,
        response=safety_response,
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    metadata = result.assistant_message.metadata

    assert metadata["generated_by_ai"] is False

    assert metadata["provider"] == SAFETY_PROVIDER
    assert metadata["model"] == SAFETY_MODEL
    assert metadata["usage"] is None

    assert metadata["attempted_generation"] == (
        attempted.model_dump(mode="json")
    )

    assert result.generation.attempted_generation == (
        attempted
    )

    assert (
        metadata["attempted_generation"]["usage"]["total_tokens"]
        == 250
    )

    assert "content" not in metadata["attempted_generation"]

    messages = db.add_all.call_args.args[0]

    assistant_message = messages[1]

    assert assistant_message.role == "assistant"
    assert assistant_message.metadata_ == metadata

    db.commit.assert_called_once()

# --------------------------------------------------
# CONTEXT-AWARE GENERATION PREPARATION
# --------------------------------------------------

from app.schemas.conversation_context import (
    ConversationContextResolution,
)

from app.services.response_safety import (
    SAFETY_PROVIDER,
    SAFETY_MODEL,
)


def make_preparation_context(
    original_message="How long is it?",
    **overrides,
):

    values = {
        "original_message": original_message,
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


def make_preparation_history():

    return [
        LLMMessage(
            role="user",
            content="What is the Python course fee?",
        ),
        LLMMessage(
            role="assistant",
            content="The Python course fee is INR 15000.",
        ),
    ]


def make_preparation_safety_response():

    return LLMResponse(
        content=(
            "Could you please clarify which course "
            "or service you are asking about?"
        ),
        provider=SAFETY_PROVIDER,
        model=SAFETY_MODEL,
        finish_reason="stop",
        usage=None,
    )


def make_preparation_clarification(
    original_message="How long is it?",
):

    return ConversationContextResolution(
        original_message=original_message,
        resolution_type="unresolved",
        requested_attribute="duration",
        history_messages_used=2,
        requires_clarification=True,
    )


def configure_context_collection(
    generation_mock,
    response,
    resolutions,
):

    def generate(*args, **kwargs):

        assert kwargs["enable_context_resolution"] is True

        collector = kwargs["resolved_contexts"]

        assert isinstance(collector, list)

        assert collector == []

        collector.extend(resolutions)

        return response

    generation_mock.side_effect = generate


# --------------------------------------------------
# SUCCESSFUL CONTEXT COLLECTION
# --------------------------------------------------


def test_prepare_context_follow_up(
    db,
    context,
    monkeypatch,
):

    request = ConversationGenerationRequest(
        content="How long is it?",
    )

    history = make_preparation_history()

    response = LLMResponse(
        content="The Python course lasts three months.",
        provider="mock",
        model="test-model",
        finish_reason="stop",
    )

    resolution = make_preparation_context()

    context_mock, history_mock, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            response,
            history,
        )
    )

    configure_context_collection(
        generation_mock,
        response,
        [resolution],
    )

    result = engine.prepare_conversation_generation(
        db,
        *context_args(context),
        request,
        enable_context_resolution=True,
    )

    assert result.context_resolution == resolution

    assert result.user_content == request.content

    assert result.response == response

    assert result.history_messages_used == 2

    assert result.knowledge_enabled is True

    assert result.intent_detection == detect_intent(
        request.content
    )

    context_mock.assert_called_once_with(
        db,
        *context_args(context),
        lock_for_update=False,
    )

    history_mock.assert_called_once_with(
        db,
        *context_args(context),
        history_limit=20,
    )

    generation_mock.assert_called_once()

    args = generation_mock.call_args.args

    kwargs = generation_mock.call_args.kwargs

    assert args == (
        db,
        context.employee,
        request.content,
    )

    assert kwargs["history"] == history

    assert kwargs["include_knowledge"] is True

    assert kwargs["knowledge_limit"] == 5

    assert kwargs["enable_context_resolution"] is True

    assert kwargs["intent_detection"] == detect_intent(
        request.content
    )

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()

    db.rollback.assert_not_called()


def test_prepare_context_topic_switch(
    db,
    context,
    monkeypatch,
    llm_response,
):

    request = ConversationGenerationRequest(
        content="What about Java?",
    )

    resolution = make_preparation_context(
        original_message=request.content,
        retrieval_query="Java course fee",
        resolution_type="topic_switch",
        resolved_subject="Java",
        previous_subject="Python",
        requested_attribute="fee",
        subject_source="current_message",
    )

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
            make_preparation_history(),
        )
    )

    configure_context_collection(
        generation_mock,
        llm_response,
        [resolution],
    )

    result = engine.prepare_conversation_generation(
        db,
        *context_args(context),
        request,
        enable_context_resolution=True,
    )

    assert result.context_resolution == resolution

    assert (
        result.context_resolution.resolved_subject
        == "Java"
    )

    assert (
        result.context_resolution.previous_subject
        == "Python"
    )

    assert result.user_content == "What about Java?"

    assert result.intent_detection == detect_intent(
        request.content
    )

    db.add_all.assert_not_called()

    db.commit.assert_not_called()


def test_prepare_context_standalone(
    db,
    context,
    request_data,
    llm_response,
    monkeypatch,
):

    resolution = ConversationContextResolution(
        original_message=request_data.content,
        retrieval_query=request_data.content,
        resolution_type="standalone",
        resolved_subject="Python",
        requested_attribute="fee",
        subject_source="current_message",
        history_messages_used=0,
    )

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
            [],
        )
    )

    configure_context_collection(
        generation_mock,
        llm_response,
        [resolution],
    )

    result = engine.prepare_conversation_generation(
        db,
        *context_args(context),
        request_data,
        enable_context_resolution=True,
    )

    assert result.context_resolution == resolution

    assert result.history_messages_used == 0

    assert result.user_content == request_data.content

    db.add_all.assert_not_called()

    db.commit.assert_not_called()


def test_prepare_context_clarification(
    db,
    context,
    monkeypatch,
):

    request = ConversationGenerationRequest(
        content="How long is it?",
    )

    resolution = make_preparation_clarification()

    response = make_preparation_safety_response()

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            response,
            make_preparation_history(),
        )
    )

    configure_context_collection(
        generation_mock,
        response,
        [resolution],
    )

    result = engine.prepare_conversation_generation(
        db,
        *context_args(context),
        request,
        enable_context_resolution=True,
    )

    assert result.context_resolution == resolution

    assert (
        result.context_resolution.requires_clarification
        is True
    )

    assert result.response.provider == SAFETY_PROVIDER

    assert result.response.usage is None

    assert result.response.attempted_generation is None

    assert result.user_content == request.content

    db.add_all.assert_not_called()

    db.commit.assert_not_called()


# --------------------------------------------------
# BACKWARD COMPATIBILITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "explicit_flag",
    [False, True],
)
def test_prepare_context_disabled_compatibility(
    db,
    context,
    request_data,
    llm_response,
    monkeypatch,
    explicit_flag,
):

    history = make_preparation_history()

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
            history,
        )
    )

    options = {}

    if explicit_flag:

        options["enable_context_resolution"] = False

    result = engine.prepare_conversation_generation(
        db,
        *context_args(context),
        request_data,
        **options,
    )

    assert result.context_resolution is None

    generation_mock.assert_called_once_with(
        db,
        context.employee,
        request_data.content,
        history=history,
        include_knowledge=True,
        knowledge_limit=5,
        service=None,
        intent_detection=detect_intent(
            request_data.content
        ),
    )

    db.add_all.assert_not_called()

    db.commit.assert_not_called()


def test_prepare_context_without_knowledge(
    db,
    context,
    llm_response,
    monkeypatch,
):

    request = ConversationGenerationRequest(
        content="How long is it?",
        include_knowledge=False,
    )

    history = make_preparation_history()

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
            history,
        )
    )

    result = engine.prepare_conversation_generation(
        db,
        *context_args(context),
        request,
        enable_context_resolution=True,
    )

    assert result.context_resolution is None

    assert result.knowledge_enabled is False

    generation_mock.assert_called_once_with(
        db,
        context.employee,
        request.content,
        history=history,
        include_knowledge=False,
        knowledge_limit=5,
        service=None,
        intent_detection=detect_intent(
            request.content
        ),
    )

    db.add_all.assert_not_called()

    db.commit.assert_not_called()


# --------------------------------------------------
# INVALID CONTEXT CONFIGURATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "invalid_flag",
    [None, 0, 1, "true", "false", []],
)
def test_prepare_context_rejects_invalid_flag(
    db,
    context,
    request_data,
    llm_response,
    monkeypatch,
    invalid_flag,
):

    context_mock, history_mock, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
        )
    )

    with pytest.raises(engine.ConversationEngineError):

        engine.prepare_conversation_generation(
            db,
            *context_args(context),
            request_data,
            enable_context_resolution=invalid_flag,
        )

    context_mock.assert_not_called()

    history_mock.assert_not_called()

    generation_mock.assert_not_called()

    db.add_all.assert_not_called()

    db.commit.assert_not_called()


# --------------------------------------------------
# INVALID COLLECTED CONTEXT
# --------------------------------------------------


@pytest.mark.parametrize(
    "invalid_case",
    [
        "missing",
        "duplicate",
        "wrong_type",
        "wrong_message",
        "excess_history",
        "modified_resolution",
    ],
)
def test_prepare_context_rejects_invalid_collection(
    db,
    context,
    llm_response,
    monkeypatch,
    invalid_case,
):

    request = ConversationGenerationRequest(
        content="How long is it?",
    )

    resolution = make_preparation_context()

    if invalid_case == "missing":

        collected = []

    elif invalid_case == "duplicate":

        collected = [
            resolution,
            resolution,
        ]

    elif invalid_case == "wrong_type":

        collected = [
            resolution.model_dump(),
        ]

    elif invalid_case == "wrong_message":

        collected = [
            make_preparation_context(
                original_message="What is the fee?",
            ),
        ]

    elif invalid_case == "excess_history":

        collected = [
            make_preparation_context(
                history_messages_used=3,
            ),
        ]

    else:

        collected = [
            resolution.model_copy(
                update={
                    "resolved_subject": None,
                }
            ),
        ]

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
            make_preparation_history(),
        )
    )

    configure_context_collection(
        generation_mock,
        llm_response,
        collected,
    )

    with pytest.raises(engine.ConversationEngineError):

        engine.prepare_conversation_generation(
            db,
            *context_args(context),
            request,
            enable_context_resolution=True,
        )

    generation_mock.assert_called_once()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()


def test_prepare_context_rejects_provider_clarification(
    db,
    context,
    llm_response,
    monkeypatch,
):

    request = ConversationGenerationRequest(
        content="How long is it?",
    )

    resolution = make_preparation_clarification()

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
            make_preparation_history(),
        )
    )

    configure_context_collection(
        generation_mock,
        llm_response,
        [resolution],
    )

    with pytest.raises(engine.ConversationEngineError):

        engine.prepare_conversation_generation(
            db,
            *context_args(context),
            request,
            enable_context_resolution=True,
        )

    generation_mock.assert_called_once()

    db.add_all.assert_not_called()

    db.commit.assert_not_called()


def test_prepare_context_rejects_attempted_clarification(
    db,
    context,
    monkeypatch,
):

    from app.schemas.llm import (
        LLMAttemptedGeneration,
    )

    request = ConversationGenerationRequest(
        content="How long is it?",
    )

    resolution = make_preparation_clarification()

    response = LLMResponse(
        content="Please clarify the course.",
        provider=SAFETY_PROVIDER,
        model=SAFETY_MODEL,
        finish_reason="stop",
        usage=None,
        attempted_generation=LLMAttemptedGeneration(
            provider="mock",
            model="test-model",
            finish_reason="length",
        ),
    )

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            response,
            make_preparation_history(),
        )
    )

    configure_context_collection(
        generation_mock,
        response,
        [resolution],
    )

    with pytest.raises(engine.ConversationEngineError):

        engine.prepare_conversation_generation(
            db,
            *context_args(context),
            request,
            enable_context_resolution=True,
        )

    generation_mock.assert_called_once()

    db.add_all.assert_not_called()

    db.commit.assert_not_called()


def test_prepare_context_provider_failure(
    db,
    context,
    request_data,
    llm_response,
    monkeypatch,
):

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
            make_preparation_history(),
        )
    )

    generation_mock.side_effect = LLMTimeoutError(
        "Provider request timed out"
    )

    with pytest.raises(LLMTimeoutError):

        engine.prepare_conversation_generation(
            db,
            *context_args(context),
            request_data,
            enable_context_resolution=True,
        )

    generation_mock.assert_called_once()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()

# --------------------------------------------------
# CONTEXT-AWARE PERSISTENCE AND TRANSACTION INTEGRITY
# --------------------------------------------------

from app.schemas.context_metadata import (
    ConversationContextMetadata,
)

from app.schemas.llm import (
    LLMAttemptedGeneration,
)


def make_context_prepared(
    prepared,
    **overrides,
):

    resolution = make_preparation_context()

    response = LLMResponse(
        content="The Python course lasts three months.",
        provider="mock",
        model="test-model",
        finish_reason="stop",
        usage=LLMUsage(
            input_tokens=100,
            output_tokens=15,
        ),
    )

    values = {
        "user_content": resolution.original_message,
        "context_resolution": resolution,
        "response": response,
        "intent_detection": detect_intent(
            resolution.original_message
        ),
    }

    values.update(overrides)

    return replace(
        prepared,
        **values,
    )


# --------------------------------------------------
# SUCCESSFUL CONTEXT PERSISTENCE
# --------------------------------------------------


def test_persist_context_follow_up(
    db,
    context,
    prepared,
    monkeypatch,
):

    context_mock = mock_persistence_context(
        monkeypatch,
        context,
    )

    prepared = make_context_prepared(
        prepared
    )

    expected_context = (
        ConversationContextMetadata.from_resolution(
            prepared.context_resolution
        )
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    assert result.generation.context_resolution == (
        expected_context
    )

    user, assistant = (
        db.add_all.call_args.args[0]
    )

    assert user.content == "How long is it?"

    assert assistant.content == (
        prepared.response.content
    )

    assert result.user_message.content == (
        prepared.user_content
    )

    assert result.intent_detection == detect_intent(
        prepared.user_content
    )

    assert user.metadata_["intent_detection"] == (
        result.intent_detection.model_dump(
            mode="json"
        )
    )

    assert assistant.metadata_[
        "context_resolution"
    ] == expected_context.model_dump(
        mode="json"
    )

    assert assistant.metadata_ == {
        "generated_by_ai": True,
        **result.generation.model_dump(
            mode="json"
        ),
    }

    assert result.assistant_message.metadata == (
        assistant.metadata_
    )

    assert "context_resolution" not in user.metadata_

    assert result.lead_qualification is not None

    assert result.ai_action is not None

    assert user.metadata_["ai_action"] == (
        expected_action_metadata(
            result.ai_action
        )
    )

    assert user.created_at < assistant.created_at

    assert context.conversation.updated_at == (
        assistant.created_at
    )

    assert context.conversation.summary is None

    assert (
        context.conversation.summary_updated_at
        is None
    )

    context_mock.assert_called_once_with(
        db,
        *context_args(context),
        lock_for_update=True,
    )

    db.add_all.assert_called_once()

    assert db.flush.call_count == 2

    db.commit.assert_called_once()

    db.rollback.assert_not_called()


def test_persist_context_topic_switch(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    resolution = make_preparation_context(
        original_message="What about Java?",
        retrieval_query="Java course duration",
        resolution_type="topic_switch",
        resolved_subject="Java",
        previous_subject="Python",
        subject_source="current_message",
    )

    response = LLMResponse(
        content="The Java course lasts four months.",
        provider="mock",
        model="test-model",
        finish_reason="stop",
    )

    prepared = make_context_prepared(
        prepared,
        user_content=resolution.original_message,
        context_resolution=resolution,
        response=response,
        intent_detection=detect_intent(
            resolution.original_message
        ),
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    metadata = result.generation.context_resolution

    assert metadata.resolution_type == "topic_switch"

    assert metadata.resolved_subject == "Java"

    assert metadata.previous_subject == "Python"

    assert metadata.requested_attribute == "duration"

    assert result.user_message.content == (
        "What about Java?"
    )

    assert result.intent_detection == detect_intent(
        "What about Java?"
    )

    assert result.assistant_message.metadata[
        "context_resolution"
    ] == metadata.model_dump(
        mode="json"
    )

    db.commit.assert_called_once()

    db.rollback.assert_not_called()


def test_persist_context_standalone(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    resolution = ConversationContextResolution(
        original_message=prepared.user_content,
        retrieval_query=prepared.user_content,
        resolution_type="standalone",
        resolved_subject="Python",
        requested_attribute="fee",
        subject_source="current_message",
        history_messages_used=0,
    )

    prepared = replace(
        prepared,
        context_resolution=resolution,
        history_messages_used=0,
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    metadata = result.generation.context_resolution

    assert metadata.resolution_type == "standalone"

    assert metadata.resolved_subject == "Python"

    assert metadata.history_messages_used == 0

    assert metadata.previous_subject is None

    assert result.generation.history_messages_used == 0

    db.commit.assert_called_once()

    db.rollback.assert_not_called()


@pytest.mark.parametrize(
    "resolution_type",
    ["ambiguous", "unresolved"],
)
def test_persist_context_clarification(
    db,
    context,
    prepared,
    monkeypatch,
    resolution_type,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    resolution = ConversationContextResolution(
        original_message="How long is it?",
        resolution_type=resolution_type,
        requested_attribute="duration",
        history_messages_used=2,
        requires_clarification=True,
    )

    response = make_preparation_safety_response()

    prepared = make_context_prepared(
        prepared,
        context_resolution=resolution,
        response=response,
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    metadata = result.assistant_message.metadata

    assert metadata["generated_by_ai"] is False

    assert metadata["provider"] == SAFETY_PROVIDER

    assert metadata["usage"] is None

    assert metadata["attempted_generation"] is None

    assert metadata["context_resolution"][
        "requires_clarification"
    ] is True

    assert metadata["context_resolution"][
        "resolution_type"
    ] == resolution_type

    assert metadata["context_resolution"][
        "resolved_subject"
    ] is None

    assert result.generation.context_resolution == (
        ConversationContextMetadata.from_resolution(
            resolution
        )
    )

    assert result.user_message.content == (
        resolution.original_message
    )

    assert result.assistant_message.content == (
        response.content
    )

    db.commit.assert_called_once()

    db.rollback.assert_not_called()


def test_persist_context_post_generation_safety(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    attempted = LLMAttemptedGeneration(
        provider="mock",
        model="test-model",
        finish_reason="length",
        usage=LLMUsage(
            input_tokens=100,
            output_tokens=150,
        ),
    )

    response = LLMResponse(
        content="Please contact the institute staff.",
        provider=SAFETY_PROVIDER,
        model=SAFETY_MODEL,
        finish_reason="stop",
        usage=None,
        attempted_generation=attempted,
    )

    prepared = make_context_prepared(
        prepared,
        response=response,
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    metadata = result.assistant_message.metadata

    assert metadata["generated_by_ai"] is False

    assert metadata["usage"] is None

    assert metadata["attempted_generation"] == (
        attempted.model_dump(mode="json")
    )

    assert result.generation.attempted_generation == (
        attempted
    )

    assert metadata["context_resolution"][
        "resolved_subject"
    ] == "Python"

    assert metadata["context_resolution"][
        "requires_clarification"
    ] is False

    db.commit.assert_called_once()

    db.rollback.assert_not_called()


# --------------------------------------------------
# BACKWARD COMPATIBILITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "knowledge_enabled",
    [True, False],
)
def test_persist_context_disabled_legacy_metadata(
    db,
    context,
    prepared,
    monkeypatch,
    knowledge_enabled,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    prepared = replace(
        prepared,
        context_resolution=None,
        knowledge_enabled=knowledge_enabled,
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    expected_generation = {
        "provider": prepared.response.provider,
        "model": prepared.response.model,
        "finish_reason": prepared.response.finish_reason,
        "usage": prepared.response.usage.model_dump(
            mode="json"
        ),
        "attempted_generation": None,
        "history_messages_used": (
            prepared.history_messages_used
        ),
        "knowledge_enabled": knowledge_enabled,
    }

    assert result.generation.context_resolution is None

    assert result.generation.model_dump(
        mode="json"
    ) == expected_generation

    assert result.assistant_message.metadata == {
        "generated_by_ai": True,
        **expected_generation,
    }

    user, assistant = (
        db.add_all.call_args.args[0]
    )

    assert "context_resolution" not in user.metadata_

    assert "context_resolution" not in assistant.metadata_

    assert assistant.metadata_ == (
        result.assistant_message.metadata
    )

    db.commit.assert_called_once()

    db.rollback.assert_not_called()


def test_persist_context_metadata_is_compact(
    db,
    context,
    prepared,
    monkeypatch,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    prepared = make_context_prepared(
        prepared
    )

    result = engine.persist_conversation_generation(
        db,
        prepared,
    )

    metadata = result.assistant_message.metadata[
        "context_resolution"
    ]

    assert set(metadata) == {
        "version",
        "resolution_type",
        "resolved_subject",
        "previous_subject",
        "requested_attribute",
        "subject_source",
        "history_messages_used",
        "requires_clarification",
    }

    assert "original_message" not in metadata

    assert "retrieval_query" not in metadata

    assert "history" not in metadata

    assert "knowledge_results" not in metadata

    assert "system_prompt" not in metadata

    db.commit.assert_called_once()


# --------------------------------------------------
# INVALID PREPARED CONTEXT AND ROLLBACK
# --------------------------------------------------


@pytest.mark.parametrize(
    "invalid_case",
    [
        "wrong_type",
        "wrong_message",
        "knowledge_disabled",
        "excess_history",
        "negative_history",
        "boolean_history",
        "string_history",
        "modified_resolution",
    ],
)
def test_persist_context_rejects_invalid_metadata(
    db,
    context,
    prepared,
    monkeypatch,
    invalid_case,
):

    context_mock = mock_persistence_context(
        monkeypatch,
        context,
    )

    prepared = make_context_prepared(
        prepared
    )

    resolution = prepared.context_resolution

    if invalid_case == "wrong_type":

        prepared = replace(
            prepared,
            context_resolution=resolution.model_dump(),
        )

    elif invalid_case == "wrong_message":

        prepared = replace(
            prepared,
            context_resolution=make_preparation_context(
                original_message="What is the fee?",
            ),
        )

    elif invalid_case == "knowledge_disabled":

        prepared = replace(
            prepared,
            knowledge_enabled=False,
        )

    elif invalid_case == "excess_history":

        prepared = replace(
            prepared,
            history_messages_used=1,
        )

    elif invalid_case == "negative_history":

        prepared = replace(
            prepared,
            history_messages_used=-1,
        )

    elif invalid_case == "boolean_history":

        prepared = replace(
            prepared,
            history_messages_used=True,
        )

    elif invalid_case == "string_history":

        prepared = replace(
            prepared,
            history_messages_used="4",
        )

    else:

        prepared = replace(
            prepared,
            context_resolution=resolution.model_copy(
                update={
                    "resolved_subject": None,
                }
            ),
        )

    with pytest.raises(
        engine.ConversationValidationError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    context_mock.assert_not_called()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()

    db.rollback.assert_called_once()

    assert context.conversation.updated_at == (
        context.now
    )

    assert context.conversation.summary == (
        "Previous summary"
    )


def test_persist_context_rejects_provider_clarification(
    db,
    context,
    prepared,
    monkeypatch,
):

    context_mock = mock_persistence_context(
        monkeypatch,
        context,
    )

    prepared = make_context_prepared(
        prepared,
        context_resolution=(
            make_preparation_clarification()
        ),
    )

    with pytest.raises(
        engine.ConversationValidationError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    context_mock.assert_not_called()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()

    db.rollback.assert_called_once()


def test_persist_context_rejects_attempted_clarification(
    db,
    context,
    prepared,
    monkeypatch,
):

    context_mock = mock_persistence_context(
        monkeypatch,
        context,
    )

    response = LLMResponse(
        content="Please clarify the course.",
        provider=SAFETY_PROVIDER,
        model=SAFETY_MODEL,
        finish_reason="stop",
        usage=None,
        attempted_generation=LLMAttemptedGeneration(
            provider="mock",
            model="test-model",
            finish_reason="length",
        ),
    )

    prepared = make_context_prepared(
        prepared,
        context_resolution=(
            make_preparation_clarification()
        ),
        response=response,
    )

    with pytest.raises(
        engine.ConversationValidationError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    context_mock.assert_not_called()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()

    db.rollback.assert_called_once()


# --------------------------------------------------
# DATABASE FAILURE AND TRANSACTION ROLLBACK
# --------------------------------------------------


@pytest.mark.parametrize(
    "failure_stage",
    [
        "first_flush",
        "second_flush",
        "commit",
    ],
)
def test_persist_context_database_failure_rollback(
    db,
    context,
    prepared,
    monkeypatch,
    failure_stage,
):

    mock_persistence_context(
        monkeypatch,
        context,
    )

    prepared = make_context_prepared(
        prepared
    )

    if failure_stage == "first_flush":

        db.flush.side_effect = RuntimeError(
            "Simulated first flush failure"
        )

    elif failure_stage == "second_flush":

        db.flush.side_effect = [
            None,
            RuntimeError(
                "Simulated second flush failure"
            ),
        ]

    else:

        db.commit.side_effect = RuntimeError(
            "Simulated commit failure"
        )

    with pytest.raises(
        engine.ConversationPersistenceError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    db.rollback.assert_called_once()

    if failure_stage == "first_flush":

        db.flush.assert_called_once()

        db.commit.assert_not_called()

    elif failure_stage == "second_flush":

        assert db.flush.call_count == 2

        db.commit.assert_not_called()

    else:

        assert db.flush.call_count == 2

        db.commit.assert_called_once()

# --------------------------------------------------
# CONTEXT-AWARE GENERATION ORCHESTRATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "mode",
    [
        "default",
        "explicit_disabled",
        "enabled",
    ],
)
def test_generate_context_opt_in_forwarding(
    db,
    context,
    prepared,
    request_data,
    monkeypatch,
    mode,
):

    preparation_mock = MagicMock(
        return_value=prepared
    )

    expected_result = MagicMock()

    persistence_mock = MagicMock(
        return_value=expected_result
    )

    monkeypatch.setattr(
        engine,
        "prepare_conversation_generation",
        preparation_mock,
    )

    monkeypatch.setattr(
        engine,
        "persist_conversation_generation",
        persistence_mock,
    )

    options = {}

    if mode == "explicit_disabled":

        options["enable_context_resolution"] = False

    elif mode == "enabled":

        options["enable_context_resolution"] = True

    service = MagicMock()

    result = engine.generate_conversation_response(
        db,
        *context_args(context),
        request_data,
        service=service,
        **options,
    )

    expected_options = {
        "service": service,
    }

    if mode == "enabled":

        expected_options[
            "enable_context_resolution"
        ] = True

    preparation_mock.assert_called_once_with(
        db,
        *context_args(context),
        request_data,
        **expected_options,
    )

    persistence_mock.assert_called_once_with(
        db,
        prepared,
    )

    assert result is expected_result

    db.rollback.assert_called_once()

    db.commit.assert_not_called()


@pytest.mark.parametrize(
    "invalid_flag",
    [
        None,
        0,
        1,
        "true",
        "false",
        [],
    ],
)
def test_generate_context_rejects_invalid_flag(
    db,
    context,
    request_data,
    monkeypatch,
    invalid_flag,
):

    preparation_mock = MagicMock()

    persistence_mock = MagicMock()

    monkeypatch.setattr(
        engine,
        "prepare_conversation_generation",
        preparation_mock,
    )

    monkeypatch.setattr(
        engine,
        "persist_conversation_generation",
        persistence_mock,
    )

    with pytest.raises(
        engine.ConversationValidationError
    ):

        engine.generate_conversation_response(
            db,
            *context_args(context),
            request_data,
            enable_context_resolution=invalid_flag,
        )

    preparation_mock.assert_not_called()

    persistence_mock.assert_not_called()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()

    db.rollback.assert_called_once()


# --------------------------------------------------
# COMPLETE ENGINE WORKFLOW
# --------------------------------------------------


@pytest.mark.parametrize(
    "mode",
    [
        "enabled",
        "disabled",
        "knowledge_disabled",
        "clarification",
    ],
)
def test_generate_context_complete_workflow(
    db,
    context,
    monkeypatch,
    mode,
):

    request = ConversationGenerationRequest(
        content="How long is it?",
        include_knowledge=(
            mode != "knowledge_disabled"
        ),
    )

    history = make_preparation_history()

    if mode == "clarification":

        resolution = (
            make_preparation_clarification()
        )

        response = (
            make_preparation_safety_response()
        )

    else:

        resolution = make_preparation_context()

        response = LLMResponse(
            content=(
                "Please contact the institute "
                "for course duration details."
            ),
            provider="mock",
            model="test-model",
            finish_reason="stop",
            usage=LLMUsage(
                input_tokens=100,
                output_tokens=15,
            ),
        )

    context_enabled = mode != "disabled"

    expected_context = mode in {
        "enabled",
        "clarification",
    }

    context_mock = mock_persistence_context(
        monkeypatch,
        context,
    )

    history_mock = MagicMock(
        return_value=history
    )

    generation_mock = MagicMock(
        return_value=response
    )

    monkeypatch.setattr(
        engine,
        "retrieve_conversation_history",
        history_mock,
    )

    monkeypatch.setattr(
        engine,
        "generate_employee_response",
        generation_mock,
    )

    if expected_context:

        configure_context_collection(
            generation_mock,
            response,
            [resolution],
        )

    # Track the order of important operations.

    events = []

    def load_context(
        *args,
        **kwargs,
    ):

        if kwargs["lock_for_update"]:

            events.append("write_lock")

        else:

            events.append("read_context")

        return (
            context.conversation,
            context.employee,
        )

    context_mock.side_effect = load_context

    db.rollback.side_effect = (
        lambda: events.append("rollback")
    )

    db.add_all.side_effect = (
        lambda *args: events.append("add_messages")
    )

    db.flush.side_effect = (
        lambda: events.append("flush")
    )

    db.commit.side_effect = (
        lambda: events.append("commit")
    )

    result = engine.generate_conversation_response(
        db,
        *context_args(context),
        request,
        enable_context_resolution=context_enabled,
    )

    assert isinstance(
        result,
        ConversationGenerationResponse,
    )

    assert result.user_message.content == (
        request.content
    )

    assert result.assistant_message.content == (
        response.content
    )

    assert result.intent_detection == detect_intent(
        request.content
    )

    assert result.generation.knowledge_enabled == (
        request.include_knowledge
    )

    assert result.generation.history_messages_used == 2

    assert context_mock.call_count == 2

    assert (
        context_mock.call_args_list[0].kwargs[
            "lock_for_update"
        ]
        is False
    )

    assert (
        context_mock.call_args_list[1].kwargs[
            "lock_for_update"
        ]
        is True
    )

    generation_mock.assert_called_once()

    generation_kwargs = (
        generation_mock.call_args.kwargs
    )

    metadata = result.assistant_message.metadata

    if expected_context:

        expected_metadata = (
            ConversationContextMetadata.from_resolution(
                resolution
            )
        )

        assert result.generation.context_resolution == (
            expected_metadata
        )

        assert metadata["context_resolution"] == (
            expected_metadata.model_dump(
                mode="json"
            )
        )

        assert (
            generation_kwargs[
                "enable_context_resolution"
            ]
            is True
        )

    else:

        assert (
            result.generation.context_resolution
            is None
        )

        assert "context_resolution" not in metadata

        assert (
            "enable_context_resolution"
            not in generation_kwargs
        )

        assert (
            "resolved_contexts"
            not in generation_kwargs
        )

    if mode == "clarification":

        assert metadata["generated_by_ai"] is False

        assert metadata["provider"] == SAFETY_PROVIDER

        assert metadata["usage"] is None

        assert metadata["attempted_generation"] is None

    else:

        assert metadata["generated_by_ai"] is True

    user, assistant = (
        db.add_all.call_args.args[0]
    )

    assert user.content == request.content

    assert assistant.metadata_ == metadata

    assert "context_resolution" not in user.metadata_

    assert result.lead_qualification is not None

    assert result.ai_action is not None

    assert events == [
        "read_context",
        "rollback",
        "write_lock",
        "add_messages",
        "flush",
        "flush",
        "commit",
    ]

    db.rollback.assert_called_once()

    db.commit.assert_called_once()

    db.add_all.assert_called_once()

    assert db.flush.call_count == 2


# --------------------------------------------------
# PREPARATION FAILURE HANDLING
# --------------------------------------------------


@pytest.mark.parametrize(
    "failure_type",
    [
        "provider",
        "validation",
        "unexpected",
    ],
)
def test_generate_context_preparation_failure(
    db,
    context,
    request_data,
    monkeypatch,
    failure_type,
):

    if failure_type == "provider":

        error = LLMTimeoutError(
            "Provider request timed out"
        )

        expected_error = LLMTimeoutError

    elif failure_type == "validation":

        error = engine.ConversationValidationError(
            "Invalid prepared context"
        )

        expected_error = (
            engine.ConversationValidationError
        )

    else:

        error = RuntimeError(
            "Unexpected preparation failure"
        )

        expected_error = (
            engine.ConversationEngineError
        )

    preparation_mock = MagicMock(
        side_effect=error
    )

    persistence_mock = MagicMock()

    monkeypatch.setattr(
        engine,
        "prepare_conversation_generation",
        preparation_mock,
    )

    monkeypatch.setattr(
        engine,
        "persist_conversation_generation",
        persistence_mock,
    )

    with pytest.raises(expected_error):

        engine.generate_conversation_response(
            db,
            *context_args(context),
            request_data,
            enable_context_resolution=True,
        )

    preparation_mock.assert_called_once()

    persistence_mock.assert_not_called()

    db.rollback.assert_called_once()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()


# --------------------------------------------------
# PERSISTENCE FAILURE HANDLING
# --------------------------------------------------


def test_generate_context_persistence_failure(
    db,
    context,
    prepared,
    monkeypatch,
):

    prepared = make_context_prepared(
        prepared
    )

    request = ConversationGenerationRequest(
        content=prepared.user_content,
    )

    preparation_mock = MagicMock(
        return_value=prepared
    )

    monkeypatch.setattr(
        engine,
        "prepare_conversation_generation",
        preparation_mock,
    )

    mock_persistence_context(
        monkeypatch,
        context,
    )

    db.flush.side_effect = RuntimeError(
        "Simulated persistence failure"
    )

    with pytest.raises(
        engine.ConversationPersistenceError
    ):

        engine.generate_conversation_response(
            db,
            *context_args(context),
            request,
            enable_context_resolution=True,
        )

    preparation_mock.assert_called_once()

    db.add_all.assert_called_once()

    db.flush.assert_called_once()

    db.commit.assert_not_called()

    # One rollback ends the preparation transaction.
    # One rollback handles the persistence failure.
    # No additional orchestration rollback is expected.

    assert db.rollback.call_count == 2


def test_generate_context_missing_collection_rollback(
    db,
    context,
    request_data,
    llm_response,
    monkeypatch,
):

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
            make_preparation_history(),
        )
    )

    configure_context_collection(
        generation_mock,
        llm_response,
        [],
    )

    persistence_mock = MagicMock()

    monkeypatch.setattr(
        engine,
        "persist_conversation_generation",
        persistence_mock,
    )

    with pytest.raises(
        engine.ConversationEngineError
    ):

        engine.generate_conversation_response(
            db,
            *context_args(context),
            request_data,
            enable_context_resolution=True,
        )

    generation_mock.assert_called_once()

    persistence_mock.assert_not_called()

    db.rollback.assert_called_once()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()


# --------------------------------------------------
# VOICE LIFECYCLE EXECUTION SECURITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "target",
    ["employee", "conversation", "language"],
)
def test_voice_engine_rejects_stale_preparation(
    db,
    context,
    request_data,
    llm_response,
    monkeypatch,
    target,
):

    context.employee.lifecycle_version = 0
    context.conversation.lifecycle_version = 0
    context.conversation.language_version = 1

    if target == "employee":
        context.employee.lifecycle_version = 2

    elif target == "conversation":
        context.conversation.lifecycle_version = 2

    else:
        context.conversation.language_version = 2

    context_mock, history_mock, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
        )
    )

    with pytest.raises(
        engine.ConversationConflictError
    ):

        engine.prepare_conversation_generation(
            db,
            *context_args(context),
            request_data,
            expected_language_version=1,
            expected_employee_lifecycle_version=0,
            expected_conversation_lifecycle_version=0,
        )

    context_mock.assert_called_once()

    history_mock.assert_not_called()
    generation_mock.assert_not_called()

    db.add_all.assert_not_called()
    db.flush.assert_not_called()
    db.commit.assert_not_called()


def test_voice_engine_preparation_preserves_revisions(
    db,
    context,
    request_data,
    llm_response,
    monkeypatch,
):

    context.employee.lifecycle_version = 5
    context.conversation.lifecycle_version = 8
    context.conversation.language_version = 1

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
        )
    )

    result = engine.prepare_conversation_generation(
        db,
        *context_args(context),
        request_data,
        expected_language_version=1,
        expected_employee_lifecycle_version=5,
        expected_conversation_lifecycle_version=8,
    )

    assert result.expected_language_version == 1
    assert result.expected_employee_lifecycle_version == 5
    assert result.expected_conversation_lifecycle_version == 8

    generation_mock.assert_called_once()

    db.commit.assert_not_called()


@pytest.mark.parametrize(
    "target",
    ["employee", "conversation", "language"],
)
def test_voice_engine_rejects_stale_persistence(
    db,
    context,
    prepared,
    monkeypatch,
    target,
):

    from dataclasses import replace

    context.employee.lifecycle_version = 0
    context.conversation.lifecycle_version = 0
    context.conversation.language_version = 1

    guarded = replace(
        prepared,
        expected_language_version=1,
        expected_employee_lifecycle_version=0,
        expected_conversation_lifecycle_version=0,
    )

    if target == "employee":
        context.employee.lifecycle_version = 2

    elif target == "conversation":
        context.conversation.lifecycle_version = 2

    else:
        context.conversation.language_version = 2

    context_mock = mock_persistence_context(
        monkeypatch,
        context,
    )

    with pytest.raises(
        engine.ConversationConflictError
    ):

        engine.persist_conversation_generation(
            db,
            guarded,
        )

    context_mock.assert_called_once_with(
        db,
        *context_args(context),
        lock_for_update=True,
    )

    db.rollback.assert_called_once()
    db.add_all.assert_not_called()
    db.flush.assert_not_called()
    db.commit.assert_not_called()


def test_voice_engine_persists_matching_revisions(
    db,
    context,
    prepared,
    monkeypatch,
):

    from dataclasses import replace

    context.employee.lifecycle_version = 5
    context.conversation.lifecycle_version = 8
    context.conversation.language_version = 1

    guarded = replace(
        prepared,
        expected_language_version=1,
        expected_employee_lifecycle_version=5,
        expected_conversation_lifecycle_version=8,
    )

    mock_persistence_context(
        monkeypatch,
        context,
    )

    result = engine.persist_conversation_generation(
        db,
        guarded,
    )

    assert isinstance(
        result,
        ConversationGenerationResponse,
    )

    db.add_all.assert_called_once()
    db.commit.assert_called_once()
    db.rollback.assert_not_called()


@pytest.mark.parametrize(
    "target",
    ["employee", "conversation", "language"],
)
@pytest.mark.parametrize("revision", [2, 10])
def test_stale_voice_blocks_business_execution(
    db,
    context,
    request_data,
    llm_response,
    monkeypatch,
    target,
    revision,
):

    context.employee.lifecycle_version = 0
    context.conversation.lifecycle_version = 0
    context.conversation.language_version = 1

    _, _, generation_mock = (
        mock_preparation_dependencies(
            monkeypatch,
            context,
            llm_response,
        )
    )

    prepared = engine.prepare_conversation_generation(
        db,
        *context_args(context),
        request_data,
        expected_language_version=1,
        expected_employee_lifecycle_version=0,
        expected_conversation_lifecycle_version=0,
    )

    generation_mock.assert_called_once()

    db.rollback()

    # Simulate a lifecycle transition after inference.
    # Both entities remain active, reproducing an ABA
    # transition without relying on status alone.

    if target == "employee":
        context.employee.lifecycle_version = revision

    elif target == "conversation":
        context.conversation.lifecycle_version = revision

    else:
        context.conversation.language_version = revision

    context_mock = mock_persistence_context(
        monkeypatch,
        context,
    )

    qualification_mock = MagicMock(
        side_effect=AssertionError(
            "Stale execution reached qualification"
        )
    )

    selection_mock = MagicMock(
        side_effect=AssertionError(
            "Stale execution reached action selection"
        )
    )

    action_mock = MagicMock(
        side_effect=AssertionError(
            "Stale execution reached action persistence"
        )
    )

    monkeypatch.setattr(
        engine,
        "qualify_conversation_message",
        qualification_mock,
    )

    monkeypatch.setattr(
        engine,
        "select_qualification_action",
        selection_mock,
    )

    monkeypatch.setattr(
        engine,
        "persist_selected_action",
        action_mock,
    )

    with pytest.raises(
        engine.ConversationConflictError
    ):

        engine.persist_conversation_generation(
            db,
            prepared,
        )

    context_mock.assert_called_once_with(
        db,
        *context_args(context),
        lock_for_update=True,
    )

    qualification_mock.assert_not_called()
    selection_mock.assert_not_called()
    action_mock.assert_not_called()

    db.add_all.assert_not_called()
    db.flush.assert_not_called()
    db.commit.assert_not_called()

    assert db.rollback.call_count == 2



# Customer generation transactional authorization.


def test_customer_authorization_transaction_success(
    db, context, prepared, monkeypatch,
):

    from unittest.mock import Mock

    mock_persistence_context(monkeypatch, context)

    authorize = Mock()

    result = engine.persist_conversation_generation(
        db,
        prepared,
        authorize=authorize,
    )

    assert result is not None
    assert authorize.call_count == 2

    for call in authorize.call_args_list:
        assert call.args == (db,)

    db.commit.assert_called_once()
    db.rollback.assert_not_called()


@pytest.mark.parametrize("checkpoint", [1, 2])
@pytest.mark.parametrize(
    "error_name",
    [
        "authentication",
        "persistence",
    ],
)
def test_customer_authorization_failure_rolls_back(
    db,
    context,
    prepared,
    monkeypatch,
    checkpoint,
    error_name,
):

    from unittest.mock import Mock

    from app.services.customer_credentials import (
        CustomerAuthenticationError,
    )

    from app.services.customer_session_service import (
        CustomerSessionPersistenceError,
    )

    mock_persistence_context(monkeypatch, context)

    error_class = (
        CustomerAuthenticationError
        if error_name == "authentication"
        else CustomerSessionPersistenceError
    )

    authorize = Mock(
        side_effect=(
            [None] * (checkpoint - 1)
            + [error_class()]
        )
    )

    with pytest.raises(error_class):

        engine.persist_conversation_generation(
            db,
            prepared,
            authorize=authorize,
        )

    assert authorize.call_count == checkpoint

    db.commit.assert_not_called()
    db.rollback.assert_called_once()

    if checkpoint == 1:

        db.add.assert_not_called()
        db.flush.assert_not_called()

        engine.persist_selected_action.assert_not_called()


def test_customer_authorization_checkpoint_order(
    db, context, prepared, monkeypatch,
):

    mock_persistence_context(monkeypatch, context)

    events = []

    def authorize(session):

        assert session is db

        events.append("authorize")

    def flush(*args, **kwargs):

        events.append("flush")

    def commit(*args, **kwargs):

        events.append("commit")

    db.flush.side_effect = flush
    db.commit.side_effect = commit

    engine.persist_conversation_generation(
        db,
        prepared,
        authorize=authorize,
    )

    assert events.count("authorize") == 2
    assert events.count("commit") == 1
    assert "flush" in events

    first = events.index("authorize")
    last = len(events) - 1 - events[::-1].index("authorize")

    assert first < events.index("flush")
    assert last > events.index("flush")
    assert events[-2:] == ["authorize", "commit"]


@pytest.mark.parametrize(
    "authorize",
    [False, True, 1, "invalid", {}],
)
def test_customer_invalid_authorization_callback(
    db, context, prepared, monkeypatch, authorize,
):

    mock_persistence_context(monkeypatch, context)

    with pytest.raises(engine.ConversationValidationError):

        engine.persist_conversation_generation(
            db,
            prepared,
            authorize=authorize,
        )

    db.commit.assert_not_called()
    db.rollback.assert_called_once()
    db.add.assert_not_called()
    db.flush.assert_not_called()



def test_precommit_response_validation_success(
    db, context, prepared, monkeypatch,
):

    from unittest.mock import Mock

    mock_persistence_context(monkeypatch, context)

    validate_response = Mock()

    result = engine.persist_conversation_generation(
        db,
        prepared,
        validate_response=validate_response,
    )

    validate_response.assert_called_once_with(result)

    db.commit.assert_called_once()
    db.rollback.assert_not_called()


def test_precommit_response_validation_failure(
    db, context, prepared, monkeypatch,
):

    from unittest.mock import Mock

    from app.services.customer_voice_response import (
        CustomerVoiceResponseError,
    )

    mock_persistence_context(monkeypatch, context)

    validate_response = Mock(
        side_effect=CustomerVoiceResponseError()
    )

    authorize = Mock()

    with pytest.raises(engine.ConversationPersistenceError):

        engine.persist_conversation_generation(
            db,
            prepared,
            authorize=authorize,
            validate_response=validate_response,
        )

    validate_response.assert_called_once()

    assert authorize.call_count == 1

    db.commit.assert_not_called()
    db.rollback.assert_called_once()


def test_precommit_response_validation_order(
    db, context, prepared, monkeypatch,
):

    mock_persistence_context(monkeypatch, context)

    events = []

    def authorize(session):

        assert session is db

        events.append("authorize")

    def validate_response(result):

        assert result is not None

        events.append("validate_response")

    def commit():

        events.append("commit")

    db.commit.side_effect = commit

    engine.persist_conversation_generation(
        db,
        prepared,
        authorize=authorize,
        validate_response=validate_response,
    )

    assert events == [
        "authorize",
        "validate_response",
        "authorize",
        "commit",
    ]


@pytest.mark.parametrize(
    "callback",
    [False, True, 1, "invalid", {}],
)
def test_precommit_response_invalid_callback(
    db, context, prepared, monkeypatch, callback,
):

    mock_persistence_context(monkeypatch, context)

    with pytest.raises(engine.ConversationValidationError):

        engine.persist_conversation_generation(
            db,
            prepared,
            validate_response=callback,
        )

    db.commit.assert_not_called()
    db.rollback.assert_called_once()
