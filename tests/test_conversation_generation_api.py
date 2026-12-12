from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4
from app.services.intent_detection import detect_intent
import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.core.security import (
    get_current_user,
    require_admin,
)
from app.db.session import get_db

from app.api import conversations as api

from app.schemas.llm import LLMUsage

from app.schemas.conversation_generation import (
    ConversationGenerationRequest,
    ConversationGenerationResponse,
    ConversationGenerationMetadata,
    GeneratedMessageResponse,
)

from app.services.conversation_engine import (
    ConversationEngineError,
    ConversationValidationError,
    ConversationNotFoundError,
    ConversationAccessError,
    ConversationStateError,
    ConversationConflictError,
    ConversationHistoryError,
    ConversationPersistenceError,
)

from app.services.llm_providers.base import (
    LLMError,
    LLMDisabledError,
    LLMConfigurationError,
    LLMAuthenticationError,
    LLMRequestError,
    LLMResponseError,
    LLMTimeoutError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMProviderError,
)


client = TestClient(app)


# --------------------------------------------------
# TEST FIXTURES
# --------------------------------------------------


@pytest.fixture
def context():

    organization_id = uuid4()
    employee_id = uuid4()
    conversation_id = uuid4()

    return SimpleNamespace(
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        admin_id=uuid4(),
    )


@pytest.fixture
def db():

    return MagicMock()


@pytest.fixture
def url(context):

    return (
        f"/api/organizations/{context.organization_id}"
        f"/ai-employees/{context.employee_id}"
        f"/conversations/{context.conversation_id}"
        "/generate"
    )


@pytest.fixture
def payload():

    return {
        "content": "What is the Python course fee?"
    }


@pytest.fixture
def admin(context, db):

    previous_overrides = (
        app.dependency_overrides.copy()
    )

    current_user = SimpleNamespace(
        id=context.admin_id,
        organization_id=context.organization_id,
        role="admin",
    )

    app.dependency_overrides[require_admin] = (
        lambda: current_user
    )

    app.dependency_overrides[get_db] = (
        lambda: db
    )

    try:

        yield current_user

    finally:

        app.dependency_overrides.clear()

        app.dependency_overrides.update(
            previous_overrides
        )


@pytest.fixture
def expected_response(context, payload):

    now = datetime.now(timezone.utc)

    generation = ConversationGenerationMetadata(
        provider="mock",
        model="test-model",
        finish_reason="stop",
        usage=LLMUsage(
            input_tokens=100,
            output_tokens=15,
        ),
        history_messages_used=4,
        knowledge_enabled=True,
    )

    return ConversationGenerationResponse(
        conversation_id=context.conversation_id,

        user_message=GeneratedMessageResponse(
            id=uuid4(),
            conversation_id=context.conversation_id,
            role="user",
            content=payload["content"],
            metadata=None,
            created_at=now,
        ),

        assistant_message=GeneratedMessageResponse(
            id=uuid4(),
            conversation_id=context.conversation_id,
            role="assistant",
            content=(
                "The Python course fee is INR 15000."
            ),
            metadata={
                "generated_by_ai": True,
                **generation.model_dump(mode="json"),
            },
            created_at=(
                now + timedelta(microseconds=1)
            ),
        ),

        generation=generation,
    )


@pytest.fixture
def generation_mock(
    monkeypatch,
    expected_response,
):

    mock = MagicMock(
        return_value=expected_response
    )

    monkeypatch.setattr(
        api,
        "generate_conversation_response",
        mock,
    )

    return mock


# --------------------------------------------------
# OPENAPI REGISTRATION
# --------------------------------------------------


def test_generation_endpoint_registered():

    path = (
        "/api/organizations/{organization_id}"
        "/ai-employees/{employee_id}"
        "/conversations/{conversation_id}/generate"
    )

    schema = app.openapi()

    assert path in schema["paths"]

    operation = schema["paths"][path]["post"]

    assert "201" in operation["responses"]

    assert "422" in operation["responses"]

    assert "requestBody" in operation


# --------------------------------------------------
# SUCCESSFUL GENERATION
# --------------------------------------------------


def test_generate_conversation_success(
    admin,
    url,
    payload,
    generation_mock,
    expected_response,
):

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    assert response.json() == (
        expected_response.model_dump(mode="json")
    )

    generation_mock.assert_called_once()


def test_generation_delegates_correct_context(
    admin,
    db,
    context,
    url,
    payload,
    generation_mock,
):

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    generation_mock.assert_called_once()

    args = generation_mock.call_args.args

    assert args[0] is db

    assert args[1] == context.organization_id

    assert args[2] == context.employee_id

    assert args[3] == context.conversation_id

    assert isinstance(
        args[4],
        ConversationGenerationRequest,
    )

    assert args[4].content == payload["content"]

    assert args[4].history_limit == 20

    assert args[4].include_knowledge is True

    assert args[4].knowledge_limit == 5


def test_generation_custom_configuration(
    admin,
    url,
    generation_mock,
):

    response = client.post(
        url,
        json={
            "content": "  Hello MADHU  ",
            "history_limit": 10,
            "include_knowledge": False,
            "knowledge_limit": 3,
        },
    )

    assert response.status_code == 201

    request = generation_mock.call_args.args[4]

    assert request.content == "Hello MADHU"

    assert request.history_limit == 10

    assert request.include_knowledge is False

    assert request.knowledge_limit == 3


@pytest.mark.parametrize(
    "history_limit",
    [0, 1, 20, 50],
)
def test_generation_accepts_history_limits(
    admin,
    url,
    generation_mock,
    history_limit,
):

    response = client.post(
        url,
        json={
            "content": "Hello",
            "history_limit": history_limit,
        },
    )

    assert response.status_code == 201

    request = generation_mock.call_args.args[4]

    assert request.history_limit == history_limit


@pytest.mark.parametrize(
    "knowledge_limit",
    [1, 5, 20],
)
def test_generation_accepts_knowledge_limits(
    admin,
    url,
    generation_mock,
    knowledge_limit,
):

    response = client.post(
        url,
        json={
            "content": "Hello",
            "knowledge_limit": knowledge_limit,
        },
    )

    assert response.status_code == 201

    request = generation_mock.call_args.args[4]

    assert request.knowledge_limit == knowledge_limit


def test_generation_accepts_telugu_content(
    admin,
    url,
    generation_mock,
):

    content = "పైథాన్ కోర్సు ఫీజు ఎంత?"

    response = client.post(
        url,
        json={"content": content},
    )

    assert response.status_code == 201

    request = generation_mock.call_args.args[4]

    assert request.content == content


def test_generation_response_metadata(
    admin,
    url,
    payload,
    generation_mock,
):

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["user_message"]["role"] == "user"

    assert (
        data["assistant_message"]["role"]
        == "assistant"
    )

    generation = data["generation"]

    assert generation["provider"] == "mock"

    assert generation["model"] == "test-model"

    assert generation["finish_reason"] == "stop"

    assert generation["history_messages_used"] == 4

    assert generation["knowledge_enabled"] is True

    assert generation["usage"] == {
        "input_tokens": 100,
        "output_tokens": 15,
        "total_tokens": 115,
    }

    metadata = data["assistant_message"]["metadata"]

    assert metadata["generated_by_ai"] is True

    assert metadata["provider"] == "mock"

    assert metadata["usage"]["total_tokens"] == 115


def test_generation_without_optional_usage(
    admin,
    url,
    payload,
    generation_mock,
    expected_response,
):

    expected_response.generation.usage = None

    expected_response.generation.finish_reason = None

    expected_response.assistant_message.metadata = None

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    assert data["generation"]["usage"] is None

    assert data["generation"]["finish_reason"] is None


# --------------------------------------------------
# REQUEST VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {},
        {"content": ""},
        {"content": "   "},
        {"content": "a" * 2001},
        {"content": None},
        {"content": 123},
        {"content": []},
        {"content": {}},
    ],
    ids=[
        "missing-content",
        "empty-content",
        "blank-content",
        "oversized-content",
        "null-content",
        "integer-content",
        "list-content",
        "object-content",
    ],
)
def test_generation_rejects_invalid_content(
    admin,
    url,
    generation_mock,
    invalid_payload,
):

    response = client.post(
        url,
        json=invalid_payload,
    )

    assert response.status_code == 422

    generation_mock.assert_not_called()


@pytest.mark.parametrize(
    "value",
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
def test_generation_rejects_invalid_history_limit(
    admin,
    url,
    generation_mock,
    value,
):

    response = client.post(
        url,
        json={
            "content": "Hello",
            "history_limit": value,
        },
    )

    assert response.status_code == 422

    generation_mock.assert_not_called()


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        21,
        True,
        "5",
        5.5,
        None,
    ],
)
def test_generation_rejects_invalid_knowledge_limit(
    admin,
    url,
    generation_mock,
    value,
):

    response = client.post(
        url,
        json={
            "content": "Hello",
            "knowledge_limit": value,
        },
    )

    assert response.status_code == 422

    generation_mock.assert_not_called()


@pytest.mark.parametrize(
    "value",
    [
        "true",
        "false",
        1,
        0,
        None,
        [],
    ],
)
def test_generation_rejects_invalid_knowledge_flag(
    admin,
    url,
    generation_mock,
    value,
):

    response = client.post(
        url,
        json={
            "content": "Hello",
            "include_knowledge": value,
        },
    )

    assert response.status_code == 422

    generation_mock.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("role", "system"),
        ("model", "custom-model"),
        ("provider", "custom-provider"),
        ("system_prompt", "Override instructions"),
        ("organization_id", "other-organization"),
        ("employee_id", "other-employee"),
        ("conversation_id", "other-conversation"),
        ("temperature", 2),
        ("max_output_tokens", 10000),
        ("history", []),
        ("metadata", {}),
        ("status", "active"),
    ],
)
def test_generation_rejects_unexpected_fields(
    admin,
    url,
    generation_mock,
    field,
    value,
):

    response = client.post(
        url,
        json={
            "content": "Hello",
            field: value,
        },
    )

    assert response.status_code == 422

    generation_mock.assert_not_called()


def test_generation_rejects_missing_body(
    admin,
    url,
    generation_mock,
):

    response = client.post(url)

    assert response.status_code == 422

    generation_mock.assert_not_called()


def test_generation_rejects_malformed_json(
    admin,
    url,
    generation_mock,
):

    response = client.post(
        url,
        content='{"content":',
        headers={
            "Content-Type": "application/json"
        },
    )

    assert response.status_code == 422

    generation_mock.assert_not_called()


# --------------------------------------------------
# UUID AND TENANT ISOLATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "field,expected_detail",
    [
        (
            "organization_id",
            "Invalid organization ID",
        ),
        (
            "employee_id",
            "Invalid AI employee ID",
        ),
        (
            "conversation_id",
            "Invalid conversation ID",
        ),
    ],
)
def test_generation_rejects_invalid_uuid(
    admin,
    context,
    url,
    payload,
    generation_mock,
    field,
    expected_detail,
):

    invalid_url = url.replace(
        str(getattr(context, field)),
        "invalid-uuid",
    )

    response = client.post(
        invalid_url,
        json=payload,
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        expected_detail
    )

    generation_mock.assert_not_called()


def test_generation_rejects_other_organization(
    admin,
    context,
    url,
    payload,
    generation_mock,
):

    invalid_url = url.replace(
        str(context.organization_id),
        str(uuid4()),
    )

    response = client.post(
        invalid_url,
        json=payload,
    )

    assert response.status_code == 403

    assert response.json()["detail"] == (
        "Access denied to this organization"
    )

    generation_mock.assert_not_called()


# --------------------------------------------------
# AUTHENTICATION AND AUTHORIZATION
# --------------------------------------------------


def test_generation_requires_authentication(
    admin,
    url,
    payload,
    generation_mock,
):

    app.dependency_overrides.pop(
        require_admin,
        None,
    )

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code in (401, 403)

    generation_mock.assert_not_called()


@pytest.mark.parametrize(
    "role",
    [
        "member",
        "viewer",
        "user",
    ],
)
def test_generation_requires_admin_role(
    admin,
    context,
    url,
    payload,
    generation_mock,
    role,
):

    app.dependency_overrides.pop(
        require_admin,
        None,
    )

    app.dependency_overrides[get_current_user] = (
        lambda: SimpleNamespace(
            id=uuid4(),
            organization_id=context.organization_id,
            role=role,
        )
    )

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 403

    generation_mock.assert_not_called()


def test_generation_accepts_real_admin_dependency(
    admin,
    context,
    url,
    payload,
    generation_mock,
):

    app.dependency_overrides.pop(
        require_admin,
        None,
    )

    app.dependency_overrides[get_current_user] = (
        lambda: SimpleNamespace(
            id=context.admin_id,
            organization_id=context.organization_id,
            role="admin",
        )
    )

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    generation_mock.assert_called_once()


# --------------------------------------------------
# ERROR STATUS MAPPING
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_class,expected_status,expected_detail",
    [
        (
            ConversationValidationError,
            422,
            "Invalid conversation generation request",
        ),
        (
            ConversationNotFoundError,
            404,
            "Conversation or AI employee not found",
        ),
        (
            ConversationAccessError,
            403,
            "Access denied to conversation",
        ),
        (
            ConversationStateError,
            409,
            "Conversation and AI employee must both be active",
        ),
        (
            ConversationConflictError,
            409,
            (
                "Conversation changed during generation. "
                "Please retry the request."
            ),
        ),
        (
            LLMDisabledError,
            503,
            "AI generation is currently disabled",
        ),
        (
            LLMConfigurationError,
            503,
            "AI generation is currently unavailable",
        ),
        (
            LLMAuthenticationError,
            503,
            "AI generation is currently unavailable",
        ),
        (
            LLMTimeoutError,
            504,
            "AI generation request timed out",
        ),
        (
            LLMRateLimitError,
            429,
            (
                "AI generation rate limit reached. "
                "Please try again later."
            ),
        ),
        (
            LLMConnectionError,
            503,
            "Unable to connect to AI provider",
        ),
        (
            LLMRequestError,
            502,
            "AI provider could not generate a response",
        ),
        (
            LLMResponseError,
            502,
            "AI provider could not generate a response",
        ),
        (
            LLMProviderError,
            502,
            "AI provider could not generate a response",
        ),
        (
            ConversationHistoryError,
            500,
            "Unable to retrieve conversation history",
        ),
        (
            ConversationPersistenceError,
            500,
            "Unable to save generated conversation",
        ),
        (
            ConversationEngineError,
            500,
            "Unable to generate conversation response",
        ),
        (
            LLMError,
            500,
            "Unable to generate conversation response",
        ),
    ],
)
def test_generation_error_mapping(
    admin,
    url,
    payload,
    generation_mock,
    error_class,
    expected_status,
    expected_detail,
):

    generation_mock.side_effect = error_class(
        "Sensitive internal error details"
    )

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == expected_status

    assert response.json()["detail"] == (
        expected_detail
    )

    assert "Sensitive" not in response.text

    generation_mock.assert_called_once()


# --------------------------------------------------
# INTERNAL ERROR SANITIZATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_class",
    [
        LLMAuthenticationError,
        LLMConfigurationError,
        LLMProviderError,
        ConversationPersistenceError,
        ConversationEngineError,
    ],
)
def test_generation_never_exposes_internal_details(
    admin,
    url,
    payload,
    generation_mock,
    error_class,
):

    sensitive_message = (
        "api_key=mock-secret-key "
        "database_password=mock-password "
        "internal-provider-response"
    )

    generation_mock.side_effect = error_class(
        sensitive_message
    )

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code >= 500

    assert "mock-secret-key" not in response.text

    assert "mock-password" not in response.text

    assert (
        "internal-provider-response"
        not in response.text
    )


# --------------------------------------------------
# HTTP METHOD PROTECTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "method",
    [
        "GET",
        "PUT",
        "PATCH",
        "DELETE",
    ],
)
def test_generation_rejects_unsupported_methods(
    admin,
    url,
    generation_mock,
    method,
):

    response = client.request(
        method,
        url,
    )

    assert response.status_code == 405

    generation_mock.assert_not_called()


# --------------------------------------------------
# TRANSACTION OWNERSHIP
# --------------------------------------------------


def test_api_delegates_transaction_management(
    admin,
    db,
    url,
    payload,
    generation_mock,
):

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    generation_mock.assert_called_once()

    db.add.assert_not_called()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()

    db.rollback.assert_not_called()


def test_api_does_not_retry_provider_failure(
    admin,
    url,
    payload,
    generation_mock,
):

    generation_mock.side_effect = LLMTimeoutError(
        "Provider timed out"
    )

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 504

    generation_mock.assert_called_once()

# --------------------------------------------------
# DAY 76 - INTENT DETECTION API INTEGRATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "content,expected_intent,expected_human",
    [
        (
            "What is the course fee?",
            "fee_enquiry",
            False,
        ),
        (
            "I want to join today",
            "admission_enquiry",
            False,
        ),
        (
            "I want to talk to a human",
            "human_escalation",
            True,
        ),
        (
            "ఫీజు ఎంత",
            "fee_enquiry",
            False,
        ),
    ],
)
def test_generation_returns_structured_intent(
    admin,
    url,
    generation_mock,
    expected_response,
    content,
    expected_intent,
    expected_human,
):

    detected = detect_intent(content)

    updated_user_message = (
        expected_response.user_message.model_copy(
            update={
                "content": content,
                "metadata": {
                    "intent_detection": (
                        detected.model_dump(
                            mode="json"
                        )
                    ),
                },
            }
        )
    )

    generation_mock.return_value = (
        expected_response.model_copy(
            update={
                "user_message": updated_user_message,
                "intent_detection": detected,
            }
        )
    )

    response = client.post(
        url,
        json={
            "content": content,
        },
    )

    assert response.status_code == 201

    data = response.json()

    intent = data["intent_detection"]

    assert intent["primary_intent"]["intent"] == (
        expected_intent
    )

    assert intent["requires_human"] is expected_human

    assert intent["engine_version"] == "1.0.0"

    assert intent == detected.model_dump(
        mode="json"
    )

    assert data["user_message"]["metadata"][
        "intent_detection"
    ] == intent

    assert data["user_message"]["content"] == content

    assert "intent_detection" not in (
        data["assistant_message"]["metadata"]
    )

    generation_mock.assert_called_once()

# --------------------------------------------------
# LEAD QUALIFICATION API RESPONSE
# --------------------------------------------------


@pytest.mark.parametrize(
    "content,expected_score,expected_category,expected_priority",
    [
        (
            "What is the Python course fee?",
            17,
            "cold",
            "low",
        ),
        (
            "Hello, what is the Python course fee? "
            "I want to attend a demo class. "
            "I am ready to join today.",
            79,
            "hot",
            "high",
        ),
    ],
)
def test_generation_api_lead_qualification(
    admin,
    url,
    generation_mock,
    expected_response,
    content,
    expected_score,
    expected_category,
    expected_priority,
):

    from app.schemas.lead_qualification import (
        LeadQualificationRequest,
    )

    from app.services.lead_qualification import (
        qualify_lead,
    )

    intent = detect_intent(content)

    qualification = qualify_lead(
        LeadQualificationRequest(
            intent_detection=intent
        )
    )

    user_message = expected_response.user_message.model_copy(
        update={
            "content": content,
            "metadata": {
                "intent_detection": intent.model_dump(
                    mode="json"
                ),
                "lead_qualification": (
                    qualification.model_dump(
                        mode="json"
                    )
                ),
            },
        }
    )

    generation_mock.return_value = (
        ConversationGenerationResponse.model_validate(
            {
                **expected_response.model_dump(),
                "user_message": user_message.model_dump(),
                "intent_detection": intent.model_dump(),
                "lead_qualification": (
                    qualification.model_dump()
                ),
            }
        )
    )

    response = client.post(
        url,
        json={"content": content},
    )

    assert response.status_code == 201

    data = response.json()

    result = data["lead_qualification"]

    assert result["score"] == expected_score

    assert result["category"] == expected_category

    assert result["priority"] == expected_priority

    assert result["engine_version"] == "1.0.0"

    assert result["lead_profile_available"] is False

    assert result["customer_message_count"] == 1

    assert data["user_message"]["metadata"][
        "lead_qualification"
    ] == result

    assert data["intent_detection"] == (
        intent.model_dump(mode="json")
    )

    assert "lead_qualification" not in (
        data["assistant_message"]["metadata"]
    )

    generation_mock.assert_called_once()


def test_generation_api_human_assistance_qualification(
    admin,
    url,
    generation_mock,
    expected_response,
):

    from app.schemas.lead_qualification import (
        LeadQualificationRequest,
    )

    from app.services.lead_qualification import (
        qualify_lead,
    )

    content = "I want to speak to a human."

    intent = detect_intent(content)

    qualification = qualify_lead(
        LeadQualificationRequest(
            intent_detection=intent
        )
    )

    user_message = expected_response.user_message.model_copy(
        update={
            "content": content,
            "metadata": {
                "intent_detection": intent.model_dump(
                    mode="json"
                ),
                "lead_qualification": (
                    qualification.model_dump(
                        mode="json"
                    )
                ),
            },
        }
    )

    generation_mock.return_value = (
        ConversationGenerationResponse.model_validate(
            {
                **expected_response.model_dump(),
                "user_message": user_message.model_dump(),
                "intent_detection": intent.model_dump(),
                "lead_qualification": (
                    qualification.model_dump()
                ),
            }
        )
    )

    response = client.post(
        url,
        json={"content": content},
    )

    assert response.status_code == 201

    result = response.json()["lead_qualification"]

    assert result["requires_human"] is True

    assert result["priority"] == "urgent"

    assert result["recommended_action"] == (
        "recommend_human_assistance"
    )


def test_generation_api_legacy_qualification_response(
    admin,
    url,
    payload,
    generation_mock,
):

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    assert response.json()["lead_qualification"] is None



# --------------------------------------------------
# DAY 78 - AI ACTION API INTEGRATION
# --------------------------------------------------


def build_action_api_response(
    context,
    expected_response,
    content,
    *,
    customer_message_count=1,
    failed=False,
):

    from app.schemas.ai_action import AIActionResponse

    from app.services.action_selection import (
        select_qualification_action,
    )

    from app.services.action_execution import (
        execute_selected_action,
    )

    intent = detect_intent(content)

    selected = select_qualification_action(
        organization_id=context.organization_id,
        ai_employee_id=context.employee_id,
        conversation_id=context.conversation_id,
        source_message_id=expected_response.user_message.id,
        content=content,
        customer_message_count=customer_message_count,
        lead_profile=None,
        expected_intent=intent,
    )

    qualification = selected.request.qualification

    result = execute_selected_action(selected)

    if failed:

        result = result.model_copy(
            update={
                "status": "failed",
                "outcome": "execution_failed",
                "reason_code": "execution_error",
                "message": (
                    "Internal action processing failed. "
                    "No external action or CRM "
                    "modification was performed."
                ),
            }
        )

    now = datetime.now(timezone.utc)

    action = AIActionResponse(
        id=uuid4(),
        organization_id=context.organization_id,
        ai_employee_id=context.employee_id,
        conversation_id=context.conversation_id,
        source_message_id=expected_response.user_message.id,
        source=selected.request.source,
        action_type=result.action_type,
        priority=result.priority,
        status=result.status,
        qualification_score=qualification.score,
        result=result,
        created_at=now,
        updated_at=now,
        completed_at=now,
        engine_version=selected.request.engine_version,
    )

    action_metadata = {
        "id": str(action.id),
        "action_type": action.action_type,
        "priority": action.priority,
        "status": action.status,
        "qualification_score": action.qualification_score,
        "engine_version": action.engine_version,
    }

    user_message = (
        expected_response.user_message.model_copy(
            update={
                "content": content,
                "metadata": {
                    "intent_detection": (
                        intent.model_dump(mode="json")
                    ),
                    "lead_qualification": (
                        qualification.model_dump(mode="json")
                    ),
                    "ai_action": action_metadata,
                },
            }
        )
    )

    return ConversationGenerationResponse.model_validate(
        {
            **expected_response.model_dump(),
            "user_message": user_message.model_dump(),
            "intent_detection": intent.model_dump(),
            "lead_qualification": qualification.model_dump(),
            "ai_action": action.model_dump(),
        }
    )


# --------------------------------------------------
# SUCCESSFUL ACTION RESPONSE SERIALIZATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "content,expected_action,expected_priority,expected_score",
    [
        (
            "What is the Python course fee?",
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
            "Hello, what is the Python course fee? "
            "I want to attend a demo class. "
            "I am ready to join today.",
            "prioritize_admission",
            "high",
            79,
        ),
    ],
    ids=[
        "fee-enquiry",
        "greeting",
        "high-interest-admission",
    ],
)
def test_generation_returns_completed_ai_action(
    admin,
    context,
    url,
    generation_mock,
    expected_response,
    content,
    expected_action,
    expected_priority,
    expected_score,
):

    generated = build_action_api_response(
        context,
        expected_response,
        content,
    )

    generation_mock.return_value = generated

    response = client.post(
        url,
        json={"content": content},
    )

    assert response.status_code == 201

    data = response.json()

    action = data["ai_action"]

    assert action is not None

    assert action["action_type"] == expected_action

    assert action["priority"] == expected_priority

    assert action["status"] == "completed"

    assert action["qualification_score"] == expected_score

    assert action["engine_version"] == "1.0.0"

    assert action["source"] == "conversation_qualification"

    assert action["result"]["status"] == "completed"

    assert action["result"]["external_action_performed"] is False

    assert action["result"]["crm_updated"] is False

    assert data == generated.model_dump(mode="json")

    generation_mock.assert_called_once()


# --------------------------------------------------
# ACTION OWNERSHIP SERIALIZATION
# --------------------------------------------------


def test_generation_action_ownership(
    admin,
    context,
    url,
    payload,
    generation_mock,
    expected_response,
):

    generation_mock.return_value = (
        build_action_api_response(
            context,
            expected_response,
            payload["content"],
        )
    )

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    action = data["ai_action"]

    assert action["organization_id"] == (
        str(context.organization_id)
    )

    assert action["ai_employee_id"] == (
        str(context.employee_id)
    )

    assert action["conversation_id"] == (
        str(context.conversation_id)
    )

    assert action["conversation_id"] == (
        data["conversation_id"]
    )

    assert action["source_message_id"] == (
        data["user_message"]["id"]
    )

    assert action["source_message_id"] != (
        data["assistant_message"]["id"]
    )


# --------------------------------------------------
# CUSTOMER MESSAGE ACTION METADATA
# --------------------------------------------------


def test_generation_action_metadata_consistency(
    admin,
    context,
    url,
    payload,
    generation_mock,
    expected_response,
):

    generation_mock.return_value = (
        build_action_api_response(
            context,
            expected_response,
            payload["content"],
        )
    )

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    action = data["ai_action"]

    metadata = data["user_message"]["metadata"]

    assert metadata["ai_action"] == {
        "id": action["id"],
        "action_type": action["action_type"],
        "priority": action["priority"],
        "status": action["status"],
        "qualification_score": action["qualification_score"],
        "engine_version": action["engine_version"],
    }

    assert metadata["intent_detection"] == (
        data["intent_detection"]
    )

    assert metadata["lead_qualification"] == (
        data["lead_qualification"]
    )

    assert "ai_action" not in (
        data["assistant_message"]["metadata"]
    )

    assert "result" not in metadata["ai_action"]


# --------------------------------------------------
# QUALIFICATION CONSISTENCY
# --------------------------------------------------


@pytest.mark.parametrize(
    "customer_message_count",
    [1, 2, 6, 10000],
)
def test_generation_action_qualification_consistency(
    admin,
    context,
    url,
    payload,
    generation_mock,
    expected_response,
    customer_message_count,
):

    generation_mock.return_value = (
        build_action_api_response(
            context,
            expected_response,
            payload["content"],
            customer_message_count=customer_message_count,
        )
    )

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    action = data["ai_action"]

    qualification = data["lead_qualification"]

    assert qualification["customer_message_count"] == (
        customer_message_count
    )

    assert action["qualification_score"] == (
        qualification["score"]
    )

    assert action["action_type"] == (
        qualification["recommended_action"]
    )

    assert action["priority"] == (
        qualification["priority"]
    )

    assert action["result"]["action_type"] == (
        action["action_type"]
    )

    assert action["result"]["priority"] == (
        action["priority"]
    )


# --------------------------------------------------
# HUMAN ASSISTANCE ACTION
# --------------------------------------------------


def test_generation_returns_human_assistance_action(
    admin,
    context,
    url,
    generation_mock,
    expected_response,
):

    content = "I want to speak to a human."

    generation_mock.return_value = (
        build_action_api_response(
            context,
            expected_response,
            content,
        )
    )

    response = client.post(
        url,
        json={"content": content},
    )

    assert response.status_code == 201

    data = response.json()

    action = data["ai_action"]

    assert action["action_type"] == (
        "recommend_human_assistance"
    )

    assert action["priority"] == "urgent"

    assert action["status"] == "completed"

    assert action["result"]["requires_human"] is True

    assert action["result"]["outcome"] == (
        "human_assistance_requested"
    )

    assert action["result"]["external_action_performed"] is False

    assert action["result"]["crm_updated"] is False

    assert data["lead_qualification"]["requires_human"] is True


# --------------------------------------------------
# DEFERRED FOLLOW-UP ACTION
# --------------------------------------------------


def test_generation_returns_deferred_follow_up_action(
    admin,
    context,
    url,
    generation_mock,
    expected_response,
):

    content = (
        "What is the Python course fee? "
        "I want to attend a demo class. "
        "I am ready to join today. "
        "Please call me back."
    )

    generation_mock.return_value = (
        build_action_api_response(
            context,
            expected_response,
            content,
            customer_message_count=6,
        )
    )

    response = client.post(
        url,
        json={"content": content},
    )

    assert response.status_code == 201

    data = response.json()

    action = data["ai_action"]

    assert action["action_type"] == "schedule_follow_up"

    assert action["status"] == "deferred"

    assert action["result"]["status"] == "deferred"

    assert action["result"]["outcome"] == (
        "follow_up_deferred"
    )

    assert action["result"]["reason_code"] == (
        "follow_up_prerequisites_missing"
    )

    assert action["result"]["external_action_performed"] is False

    assert action["result"]["crm_updated"] is False

    assert data["user_message"]["metadata"][
        "ai_action"
    ]["status"] == "deferred"


# --------------------------------------------------
# FAILED ACTION RESPONSE
# --------------------------------------------------


def test_generation_returns_failed_action_result(
    admin,
    context,
    url,
    payload,
    generation_mock,
    expected_response,
):

    generation_mock.return_value = (
        build_action_api_response(
            context,
            expected_response,
            payload["content"],
            failed=True,
        )
    )

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    action = data["ai_action"]

    assert action["status"] == "failed"

    assert action["result"]["status"] == "failed"

    assert action["result"]["outcome"] == (
        "execution_failed"
    )

    assert action["result"]["reason_code"] == (
        "execution_error"
    )

    assert action["result"]["external_action_performed"] is False

    assert action["result"]["crm_updated"] is False

    assert data["user_message"]["metadata"][
        "ai_action"
    ]["status"] == "failed"

    assert action["completed_at"] is not None

    generation_mock.assert_called_once()


# --------------------------------------------------
# ACTION TIMESTAMP SERIALIZATION
# --------------------------------------------------


def test_generation_action_timestamps(
    admin,
    context,
    url,
    payload,
    generation_mock,
    expected_response,
):

    from app.schemas.ai_action import AIActionResponse

    generated = build_action_api_response(
        context,
        expected_response,
        payload["content"],
    )

    generation_mock.return_value = generated

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    action = AIActionResponse.model_validate(
        response.json()["ai_action"]
    )

    assert action == generated.ai_action

    assert action.created_at.utcoffset() is not None

    assert action.updated_at.utcoffset() is not None

    assert action.completed_at.utcoffset() is not None

    assert (
        action.created_at
        <= action.completed_at
        <= action.updated_at
    )


# --------------------------------------------------
# BACKWARD COMPATIBILITY
# --------------------------------------------------


def test_generation_legacy_response_without_ai_action(
    admin,
    url,
    payload,
    generation_mock,
):

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    assert response.json()["ai_action"] is None


# --------------------------------------------------
# ACTION PERSISTENCE ERROR MAPPING
# --------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "Failed to select conversation AI action",
        "Failed to persist conversation AI action",
        "Inconsistent conversation action response",
        "Sensitive action database details",
    ],
)
def test_generation_action_persistence_error_mapping(
    admin,
    url,
    payload,
    generation_mock,
    message,
):

    generation_mock.side_effect = (
        ConversationPersistenceError(message)
    )

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 500

    assert response.json() == {
        "detail": "Unable to save generated conversation"
    }

    assert message not in response.text

    generation_mock.assert_called_once()


# --------------------------------------------------
# ACTION REQUEST INJECTION PROTECTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("ai_action", {}),
        ("action_type", "prioritize_admission"),
        ("action_status", "completed"),
        ("qualification_score", 100),
        ("source_message_id", "forged-message"),
        ("crm_updated", True),
        ("external_action_performed", True),
        ("lead_qualification", {"score": 100}),
    ],
)
def test_generation_rejects_action_injection(
    admin,
    url,
    generation_mock,
    field,
    value,
):

    response = client.post(
        url,
        json={
            "content": "Hello",
            field: value,
        },
    )

    assert response.status_code == 422

    generation_mock.assert_not_called()


# --------------------------------------------------
# TENANT ISOLATION
# --------------------------------------------------


def test_generation_action_cross_tenant_access_rejected(
    admin,
    context,
    url,
    payload,
    generation_mock,
    expected_response,
):

    generation_mock.return_value = (
        build_action_api_response(
            context,
            expected_response,
            payload["content"],
        )
    )

    foreign_url = url.replace(
        str(context.organization_id),
        str(uuid4()),
        1,
    )

    response = client.post(
        foreign_url,
        json=payload,
    )

    assert response.status_code == 403

    assert response.json()["detail"] == (
        "Access denied to this organization"
    )

    generation_mock.assert_not_called()

    assert "ai_action" not in response.json()


# --------------------------------------------------
# API TRANSACTION OWNERSHIP
# --------------------------------------------------


def test_generation_action_transaction_delegation(
    admin,
    db,
    context,
    url,
    payload,
    generation_mock,
    expected_response,
):

    generation_mock.return_value = (
        build_action_api_response(
            context,
            expected_response,
            payload["content"],
        )
    )

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    assert response.json()["ai_action"] is not None

    generation_mock.assert_called_once()

    db.add.assert_not_called()

    db.add_all.assert_not_called()

    db.flush.assert_not_called()

    db.commit.assert_not_called()

    db.rollback.assert_not_called()


# --------------------------------------------------
# OPENAPI RESPONSE SCHEMA
# --------------------------------------------------


def test_generation_openapi_includes_ai_action():

    schema = app.openapi()

    response_schema = schema["components"]["schemas"][
        "ConversationGenerationResponse"
    ]

    assert "ai_action" in response_schema["properties"]

    assert "ai_action" not in (
        response_schema.get("required", [])
    )

    action_schema = schema["components"]["schemas"][
        "AIActionResponse"
    ]

    expected_fields = {
        "id",
        "organization_id",
        "ai_employee_id",
        "conversation_id",
        "source_message_id",
        "source",
        "action_type",
        "priority",
        "status",
        "qualification_score",
        "result",
        "created_at",
        "updated_at",
        "completed_at",
        "engine_version",
    }

    assert expected_fields.issubset(
        action_schema["properties"]
    )

# --------------------------------------------------
# CONTEXT-AWARE HTTP RESPONSE SERIALIZATION
# --------------------------------------------------

from app.schemas.context_metadata import (
    ConversationContextMetadata,
)

from app.schemas.conversation_context import (
    ConversationContextResolution,
)

from app.schemas.llm import (
    LLMAttemptedGeneration,
)

from app.services.response_safety import (
    SAFETY_PROVIDER,
    SAFETY_MODEL,
)


def build_context_http_response(
    expected_response,
    content,
    mode="follow_up",
):

    context_resolution = None

    generation_data = (
        expected_response.generation.model_dump()
    )

    assistant_content = (
        expected_response.assistant_message.content
    )

    generated_by_ai = True

    if mode in {
        "follow_up",
        "post_generation_safety",
    }:

        context_resolution = (
            ConversationContextResolution(
                original_message=content,
                retrieval_query="Python course duration",
                resolution_type="subject_follow_up",
                resolved_subject="Python",
                previous_subject="Python",
                requested_attribute="duration",
                subject_source="conversation_history",
                history_messages_used=2,
            )
        )

    elif mode == "topic_switch":

        context_resolution = (
            ConversationContextResolution(
                original_message=content,
                retrieval_query="Java course duration",
                resolution_type="topic_switch",
                resolved_subject="Java",
                previous_subject="Python",
                requested_attribute="duration",
                subject_source="current_message",
                history_messages_used=2,
            )
        )

    elif mode in {
        "ambiguous",
        "unresolved",
    }:

        context_resolution = (
            ConversationContextResolution(
                original_message=content,
                resolution_type=mode,
                requested_attribute="duration",
                history_messages_used=2,
                requires_clarification=True,
            )
        )

        generation_data.update(
            {
                "provider": SAFETY_PROVIDER,
                "model": SAFETY_MODEL,
                "finish_reason": "stop",
                "usage": None,
                "attempted_generation": None,
            }
        )

        assistant_content = (
            "Could you please clarify which course "
            "or service you are asking about?"
        )

        generated_by_ai = False

    elif mode == "standalone":

        context_resolution = (
            ConversationContextResolution(
                original_message=content,
                retrieval_query=content,
                resolution_type="standalone",
                resolved_subject="Python",
                requested_attribute="fee",
                subject_source="current_message",
                history_messages_used=0,
            )
        )

    elif mode == "knowledge_disabled":

        generation_data["knowledge_enabled"] = False

    elif mode == "legacy":

        pass

    else:

        raise ValueError(
            "Unsupported HTTP test mode"
        )

    if mode == "post_generation_safety":

        generation_data.update(
            {
                "provider": SAFETY_PROVIDER,
                "model": SAFETY_MODEL,
                "finish_reason": "stop",
                "usage": None,
                "attempted_generation": (
                    LLMAttemptedGeneration(
                        provider="mock",
                        model="test-model",
                        finish_reason="length",
                    ).model_dump()
                ),
            }
        )

        assistant_content = (
            "Please contact the institute staff."
        )

        generated_by_ai = False

    if context_resolution is not None:

        generation_data["knowledge_enabled"] = True

        generation_data["context_resolution"] = (
            ConversationContextMetadata.from_resolution(
                context_resolution
            ).model_dump()
        )

    else:

        generation_data["context_resolution"] = None

    generation = type(
        expected_response.generation
    ).model_validate(
        generation_data
    )

    assistant_metadata = {
        "generated_by_ai": generated_by_ai,
        **generation.model_dump(mode="json"),
    }

    user_message = (
        expected_response.user_message.model_copy(
            update={
                "content": content,
            }
        )
    )

    assistant_message = (
        expected_response.assistant_message.model_copy(
            update={
                "content": assistant_content,
                "metadata": assistant_metadata,
            }
        )
    )

    return ConversationGenerationResponse.model_validate(
        {
            **expected_response.model_dump(),
            "user_message": user_message.model_dump(),
            "assistant_message": (
                assistant_message.model_dump()
            ),
            "generation": generation.model_dump(),
        }
    )


# --------------------------------------------------
# LEGACY HTTP RESPONSE COMPATIBILITY
# --------------------------------------------------


def test_http_context_default_legacy_response(
    admin,
    url,
    payload,
    generation_mock,
    expected_response,
):

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    assert data == expected_response.model_dump(
        mode="json"
    )

    assert "context_resolution" not in (
        data["generation"]
    )

    assert "context_resolution" not in (
        data["assistant_message"]["metadata"]
    )

    assert "attempted_generation" in (
        data["generation"]
    )

    assert data["generation"][
        "attempted_generation"
    ] is None

    assert "usage" in data["generation"]

    generation_mock.assert_called_once()

    assert "enable_context_resolution" not in (
        generation_mock.call_args.kwargs
    )


@pytest.mark.parametrize(
    "mode",
    [
        "legacy",
        "knowledge_disabled",
    ],
)
def test_http_context_disabled_serialization(
    admin,
    url,
    payload,
    generation_mock,
    expected_response,
    mode,
):

    request_payload = {
        **payload,
        "include_knowledge": (
            mode != "knowledge_disabled"
        ),
    }

    expected = build_context_http_response(
        expected_response,
        request_payload["content"],
        mode=mode,
    )

    generation_mock.return_value = expected

    response = client.post(
        url,
        json=request_payload,
    )

    assert response.status_code == 201

    data = response.json()

    assert data == expected.model_dump(
        mode="json"
    )

    assert "context_resolution" not in (
        data["generation"]
    )

    assert "context_resolution" not in (
        data["assistant_message"]["metadata"]
    )

    assert data["generation"][
        "knowledge_enabled"
    ] is request_payload["include_knowledge"]

    assert data["generation"][
        "attempted_generation"
    ] is None

    generation_mock.assert_called_once()


def test_http_context_explicit_null_omitted(
    admin,
    url,
    payload,
    generation_mock,
    expected_response,
):

    generation = type(
        expected_response.generation
    ).model_validate(
        {
            **expected_response.generation.model_dump(),
            "context_resolution": None,
            "usage": None,
            "attempted_generation": None,
        }
    )

    assistant = (
        expected_response.assistant_message.model_copy(
            update={
                "metadata": {
                    "generated_by_ai": True,
                    **generation.model_dump(
                        mode="json"
                    ),
                }
            }
        )
    )

    expected = (
        ConversationGenerationResponse.model_validate(
            {
                **expected_response.model_dump(),
                "generation": generation.model_dump(),
                "assistant_message": assistant.model_dump(),
            }
        )
    )

    generation_mock.return_value = expected

    response = client.post(
        url,
        json=payload,
    )

    assert response.status_code == 201

    data = response.json()

    assert "context_resolution" not in (
        data["generation"]
    )

    assert "context_resolution" not in (
        data["assistant_message"]["metadata"]
    )

    assert data["generation"]["usage"] is None

    assert data["generation"][
        "attempted_generation"
    ] is None

    assert data["assistant_message"]["metadata"][
        "usage"
    ] is None


# --------------------------------------------------
# ENABLED CONTEXT HTTP SERIALIZATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "mode,content,subject,previous_subject,attribute",
    [
        (
            "follow_up",
            "How long is it?",
            "Python",
            "Python",
            "duration",
        ),
        (
            "topic_switch",
            "What about Java?",
            "Java",
            "Python",
            "duration",
        ),
        (
            "standalone",
            "What is the Python course fee?",
            "Python",
            None,
            "fee",
        ),
    ],
)
def test_http_context_enabled_serialization(
    admin,
    url,
    payload,
    generation_mock,
    expected_response,
    mode,
    content,
    subject,
    previous_subject,
    attribute,
):

    expected = build_context_http_response(
        expected_response,
        content,
        mode=mode,
    )

    generation_mock.return_value = expected

    response = client.post(
        url,
        json={
            **payload,
            "content": content,
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data == expected.model_dump(
        mode="json"
    )

    metadata = data["generation"][
        "context_resolution"
    ]

    assert metadata["version"] == "1.0.0"

    assert metadata["resolved_subject"] == subject

    assert metadata["previous_subject"] == (
        previous_subject
    )

    assert metadata["requested_attribute"] == (
        attribute
    )

    assert metadata["requires_clarification"] is False

    assert data["user_message"]["content"] == content

    assert data["assistant_message"]["metadata"][
        "context_resolution"
    ] == metadata

    assert data["assistant_message"]["metadata"][
        "generated_by_ai"
    ] is True

    assert "context_resolution" not in (
        data["user_message"]["metadata"] or {}
    )

    assert "enable_context_resolution" not in (
        generation_mock.call_args.kwargs
    )

    generation_mock.assert_called_once()


@pytest.mark.parametrize(
    "mode",
    [
        "ambiguous",
        "unresolved",
    ],
)
def test_http_context_clarification_serialization(
    admin,
    url,
    payload,
    generation_mock,
    expected_response,
    mode,
):

    content = "How long is it?"

    expected = build_context_http_response(
        expected_response,
        content,
        mode=mode,
    )

    generation_mock.return_value = expected

    response = client.post(
        url,
        json={
            **payload,
            "content": content,
        },
    )

    assert response.status_code == 201

    data = response.json()

    generation = data["generation"]

    metadata = generation["context_resolution"]

    assert metadata["resolution_type"] == mode

    assert metadata["requires_clarification"] is True

    assert metadata["resolved_subject"] is None

    assert generation["provider"] == SAFETY_PROVIDER

    assert generation["model"] == SAFETY_MODEL

    assert generation["usage"] is None

    assert generation["attempted_generation"] is None

    assistant_metadata = (
        data["assistant_message"]["metadata"]
    )

    assert assistant_metadata[
        "generated_by_ai"
    ] is False

    assert assistant_metadata[
        "context_resolution"
    ] == metadata

    assert data["user_message"]["content"] == content

    assert data["assistant_message"]["content"] == (
        expected.assistant_message.content
    )

    generation_mock.assert_called_once()


def test_http_context_post_generation_safety(
    admin,
    url,
    payload,
    generation_mock,
    expected_response,
):

    content = "How long is it?"

    expected = build_context_http_response(
        expected_response,
        content,
        mode="post_generation_safety",
    )

    generation_mock.return_value = expected

    response = client.post(
        url,
        json={
            **payload,
            "content": content,
        },
    )

    assert response.status_code == 201

    data = response.json()

    generation = data["generation"]

    assert generation["provider"] == SAFETY_PROVIDER

    assert generation["usage"] is None

    attempted = generation["attempted_generation"]

    assert attempted["provider"] == "mock"

    assert attempted["model"] == "test-model"

    assert attempted["finish_reason"] == "length"

    assert generation["context_resolution"][
        "resolved_subject"
    ] == "Python"

    assert generation["context_resolution"][
        "requires_clarification"
    ] is False

    assistant_metadata = (
        data["assistant_message"]["metadata"]
    )

    assert assistant_metadata[
        "generated_by_ai"
    ] is False

    assert assistant_metadata[
        "attempted_generation"
    ] == attempted

    assert assistant_metadata[
        "context_resolution"
    ] == generation["context_resolution"]


# --------------------------------------------------
# COMPACT METADATA AND INTERNAL DATA PROTECTION
# --------------------------------------------------


def test_http_context_metadata_is_compact(
    admin,
    url,
    payload,
    generation_mock,
    expected_response,
):

    content = "How long is it?"

    generation_mock.return_value = (
        build_context_http_response(
            expected_response,
            content,
        )
    )

    response = client.post(
        url,
        json={
            **payload,
            "content": content,
        },
    )

    assert response.status_code == 201

    data = response.json()

    metadata = data["generation"][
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

    forbidden_fields = {
        "original_message",
        "retrieval_query",
        "history",
        "knowledge_results",
        "system_prompt",
        "provider_request",
        "api_key",
    }

    assert forbidden_fields.isdisjoint(
        metadata
    )

    assert data["assistant_message"]["metadata"][
        "context_resolution"
    ] == metadata


# --------------------------------------------------
# CLIENT-SUPPLIED CONTEXT INJECTION PROTECTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        (
            "enable_context_resolution",
            True,
        ),
        (
            "enable_context_resolution",
            False,
        ),
        (
            "context_resolution",
            {
                "resolved_subject": "Java",
            },
        ),
        (
            "resolved_subject",
            "Java",
        ),
        (
            "retrieval_query",
            "Java course fee",
        ),
        (
            "resolved_contexts",
            [],
        ),
    ],
)
def test_http_context_rejects_client_injection(
    admin,
    url,
    payload,
    generation_mock,
    field,
    value,
):

    response = client.post(
        url,
        json={
            **payload,
            field: value,
        },
    )

    assert response.status_code == 422

    errors = response.json()["detail"]

    assert any(
        error["type"] == "extra_forbidden"
        and error["loc"][-1] == field
        for error in errors
    )

    generation_mock.assert_not_called()


# --------------------------------------------------
# OPENAPI RESPONSE CONTRACT
# --------------------------------------------------


def test_http_context_openapi_contract(
    admin,
):

    response = client.get(
        "/openapi.json"
    )

    assert response.status_code == 200

    schemas = response.json()[
        "components"
    ]["schemas"]

    generation_schema = schemas[
        "ConversationGenerationMetadata"
    ]

    properties = generation_schema[
        "properties"
    ]

    assert {
        "provider",
        "model",
        "finish_reason",
        "usage",
        "attempted_generation",
        "history_messages_used",
        "knowledge_enabled",
        "context_resolution",
    }.issubset(properties)

    assert "context_resolution" not in (
        generation_schema.get("required", [])
    )

    context_schema = schemas[
        "ConversationContextMetadata"
    ]

    assert "resolved_subject" in (
        context_schema["properties"]
    )

    assert "requires_clarification" in (
        context_schema["properties"]
    )

    assert "retrieval_query" not in (
        context_schema["properties"]
    )

    request_schema = schemas[
        "ConversationGenerationRequest"
    ]

    assert "enable_context_resolution" not in (
        request_schema["properties"]
    )

    assert "context_resolution" not in (
        request_schema["properties"]
    )

    assert request_schema[
        "additionalProperties"
    ] is False
