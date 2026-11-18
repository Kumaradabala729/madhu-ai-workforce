
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID
from datetime import datetime, timezone, timedelta
from fastapi.testclient import TestClient

from app.main import app
from app.core.security import require_admin
from app.db.session import get_db


client = TestClient(app)

ORG_ID = "efdfb6e6-0184-4ff6-9bbb-6a99a57b1fc8"
OTHER_ORG_ID = "9b84ee15-28a4-4ed3-9719-09af9038f451"
EMPLOYEE_ID = "11111111-1111-4111-8111-111111111111"
CONVERSATION_ID = "22222222-2222-4222-8222-222222222222"
MESSAGE_ID = "33333333-3333-4333-8333-333333333333"


def override_admin():
    return SimpleNamespace(
        id=UUID("f00ccf60-0f09-47ba-ae67-2c7eb2b0d245"),
        organization_id=UUID(ORG_ID),
        role="admin",
    )


def make_employee(organization_id=ORG_ID):
    return SimpleNamespace(
        id=UUID(EMPLOYEE_ID),
        organization_id=UUID(organization_id),
        status="active",
    )


def make_conversation(status="active"):
    return SimpleNamespace(
        id=UUID(CONVERSATION_ID),
        organization_id=UUID(ORG_ID),
        ai_employee_id=UUID(EMPLOYEE_ID),
        status=status,
        channel="web",
        summary=None,
        summary_updated_at=None,
        created_at=None,
        updated_at=None,
    )


def make_message():
    return SimpleNamespace(
        id=UUID(MESSAGE_ID),
        conversation_id=UUID(CONVERSATION_ID),
        role="user",
        content="Hello MADHU",
        metadata_={"source": "test"},
        created_at=None,
    )


def setup_admin(mock_db=None):
    app.dependency_overrides[require_admin] = override_admin

    if mock_db is not None:
        app.dependency_overrides[get_db] = lambda: mock_db


def teardown():
    app.dependency_overrides.clear()


def base_url():
    return (
        f"/api/organizations/{ORG_ID}/ai-employees/"
        f"{EMPLOYEE_ID}/conversations"
    )


# --------------------------------------------------
# CREATE CONVERSATION
# --------------------------------------------------

def test_create_conversation_successfully():
    mock_db = MagicMock()

    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        make_employee()
    )

    def assign_id(instance):
        instance.id = UUID(CONVERSATION_ID)

    mock_db.add.side_effect = assign_id
    mock_db.refresh.side_effect = lambda instance: None

    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={"channel": "web"},
        )

        assert response.status_code == 201

        data = response.json()["conversation"]

        assert data["id"] == CONVERSATION_ID
        assert data["organization_id"] == ORG_ID
        assert data["ai_employee_id"] == EMPLOYEE_ID
        assert data["status"] == "active"
        assert data["channel"] == "web"

        mock_db.add.assert_called_once()
        mock_db.commit.assert_called_once()
        mock_db.refresh.assert_called_once()

    finally:
        teardown()


def test_create_conversation_rejects_invalid_organization_id():
    setup_admin()

    try:
        response = client.post(
            f"/api/organizations/not-a-uuid/ai-employees/"
            f"{EMPLOYEE_ID}/conversations",
            json={"channel": "web"},
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Invalid organization ID"

    finally:
        teardown()


def test_create_conversation_rejects_invalid_employee_id():
    setup_admin()

    try:
        response = client.post(
            f"/api/organizations/{ORG_ID}/ai-employees/"
            f"not-a-uuid/conversations",
            json={"channel": "web"},
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Invalid AI employee ID"

    finally:
        teardown()


def test_create_conversation_rejects_other_organization():
    setup_admin()

    try:
        response = client.post(
            f"/api/organizations/{OTHER_ORG_ID}/ai-employees/"
            f"{EMPLOYEE_ID}/conversations",
            json={"channel": "web"},
        )

        assert response.status_code == 403
        assert response.json()["detail"] == (
            "Access denied to this organization"
        )

    finally:
        teardown()


def test_create_conversation_returns_404_for_missing_employee():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = None

    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={"channel": "web"},
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "AI employee not found"
        mock_db.add.assert_not_called()

    finally:
        teardown()


def test_create_conversation_rejects_empty_channel():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        make_employee()
    )

    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={"channel": "   "},
        )

        assert response.status_code == 422
        assert response.json()["detail"] == "Channel cannot be empty"
        mock_db.add.assert_not_called()

    finally:
        teardown()


def test_create_conversation_rolls_back_on_database_failure():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        make_employee()
    )
    mock_db.commit.side_effect = Exception("Database failure")

    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={"channel": "web"},
        )

        assert response.status_code == 500
        assert response.json()["detail"] == (
            "Failed to create conversation"
        )
        mock_db.rollback.assert_called_once()

    finally:
        teardown()


# --------------------------------------------------
# LIST CONVERSATIONS
# --------------------------------------------------


def test_list_conversations_successfully():
    mock_db = MagicMock()

    employee_result = MagicMock()
    employee_result.scalar_one_or_none.return_value = make_employee()

    conversation_result = MagicMock()
    conversation_result.scalars.return_value.all.return_value = [
        make_conversation()
    ]

    mock_db.execute.side_effect = [
        employee_result,
        conversation_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(base_url())

        assert response.status_code == 200

        data = response.json()

        assert data["limit"] == 20
        assert data["has_next"] is False
        assert data["next_cursor"] is None
        assert len(data["conversations"]) == 1
        assert data["conversations"][0]["channel"] == "web"

    finally:
        teardown()


def test_list_conversations_supports_status_filter():
    mock_db = MagicMock()

    employee_result = MagicMock()
    employee_result.scalar_one_or_none.return_value = make_employee()

    conversation_result = MagicMock()
    conversation_result.scalars.return_value.all.return_value = [
        make_conversation(status="closed")
    ]

    mock_db.execute.side_effect = [
        employee_result,
        conversation_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"status": "closed"},
        )

        assert response.status_code == 200
        assert response.json()["conversations"][0]["status"] == "closed"

        query = mock_db.execute.call_args_list[1].args[0]
        assert "conversations.status" in str(query)

    finally:
        teardown()


def test_list_conversations_supports_channel_filter():
    mock_db = MagicMock()

    employee_result = MagicMock()
    employee_result.scalar_one_or_none.return_value = make_employee()

    conversation_result = MagicMock()
    conversation_result.scalars.return_value.all.return_value = [
        make_conversation()
    ]

    mock_db.execute.side_effect = [
        employee_result,
        conversation_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"channel": "web"},
        )

        assert response.status_code == 200
        assert len(response.json()["conversations"]) == 1

        query = mock_db.execute.call_args_list[1].args[0]
        assert "conversations.channel" in str(query)

    finally:
        teardown()


def test_list_conversations_supports_search():
    mock_db = MagicMock()

    employee_result = MagicMock()
    employee_result.scalar_one_or_none.return_value = make_employee()

    conversation_result = MagicMock()
    conversation_result.scalars.return_value.all.return_value = [
        make_conversation()
    ]

    mock_db.execute.side_effect = [
        employee_result,
        conversation_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"search": "Hello MADHU"},
        )

        assert response.status_code == 200
        assert len(response.json()["conversations"]) == 1

        query = mock_db.execute.call_args_list[1].args[0]
        query_string = str(query)

        assert "messages.content" in query_string
        assert "LIKE" in query_string
        assert "lower(" in query_string

    finally:
        teardown()


def test_list_conversations_returns_empty_results():
    mock_db = MagicMock()

    employee_result = MagicMock()
    employee_result.scalar_one_or_none.return_value = make_employee()

    conversation_result = MagicMock()
    conversation_result.scalars.return_value.all.return_value = []

    mock_db.execute.side_effect = [
        employee_result,
        conversation_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(base_url())

        assert response.status_code == 200

        data = response.json()

        assert data["conversations"] == []
        assert data["has_next"] is False
        assert data["next_cursor"] is None

    finally:
        teardown()


def test_list_conversations_supports_cursor_pagination():
    mock_db = MagicMock()

    employee_result = MagicMock()
    employee_result.scalar_one_or_none.return_value = make_employee()

    created_at = datetime.now(timezone.utc)

    first = make_conversation()
    first.id = UUID("22222222-2222-4222-8222-222222222223")
    first.created_at = created_at

    second = make_conversation()
    second.id = UUID("22222222-2222-4222-8222-222222222224")
    second.created_at = created_at - timedelta(minutes=1)

    conversation_result = MagicMock()
    conversation_result.scalars.return_value.all.return_value = [
        first,
        second,
    ]

    mock_db.execute.side_effect = [
        employee_result,
        conversation_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"limit": 1},
        )

        assert response.status_code == 200

        data = response.json()

        assert data["limit"] == 1
        assert data["has_next"] is True
        assert data["next_cursor"]["id"] == str(first.id)
        assert len(data["conversations"]) == 1

    finally:
        teardown()


def test_list_conversations_rejects_invalid_status():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        make_employee()
    )

    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"status": "pending"},
        )

        assert response.status_code == 422
        assert response.json()["detail"] == (
            "Invalid conversation status"
        )

    finally:
        teardown()


def test_list_conversations_rejects_invalid_pagination():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        make_employee()
    )

    setup_admin(mock_db)

    try:
        invalid_params = [
            {"limit": 0},
            {"limit": 101},
            {"cursor_id": CONVERSATION_ID},
            {
                "cursor_created_at": "2026-11-17T10:00:00+00:00",
                "cursor_id": "invalid-uuid",
            },
        ]

        for params in invalid_params:
            response = client.get(
                base_url(),
                params=params,
            )

            assert response.status_code == 422

    finally:
        teardown()


# --------------------------------------------------
# RETRIEVE CONVERSATION
# --------------------------------------------------

def test_retrieve_conversation_successfully():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        make_conversation()
    )

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{CONVERSATION_ID}"
        )

        assert response.status_code == 200

        data = response.json()["conversation"]

        assert data["id"] == CONVERSATION_ID
        assert data["organization_id"] == ORG_ID
        assert data["ai_employee_id"] == EMPLOYEE_ID
        assert data["status"] == "active"

    finally:
        teardown()


def test_retrieve_conversation_rejects_invalid_conversation_id():
    setup_admin()

    try:
        response = client.get(
            f"{base_url()}/not-a-uuid"
        )

        assert response.status_code == 400
        assert response.json()["detail"] == (
            "Invalid conversation ID"
        )

    finally:
        teardown()


def test_retrieve_conversation_returns_404_when_missing():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = None

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{CONVERSATION_ID}"
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Conversation not found"

    finally:
        teardown()


# --------------------------------------------------
# UPDATE CONVERSATION
# --------------------------------------------------

def test_update_conversation_status_successfully():
    mock_db = MagicMock()
    conversation = make_conversation()

    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        conversation
    )

    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{CONVERSATION_ID}",
            json={"status": "closed"},
        )

        assert response.status_code == 200
        assert response.json()["conversation"]["status"] == "closed"

        mock_db.commit.assert_called_once()
        mock_db.refresh.assert_called_once_with(conversation)

    finally:
        teardown()


def test_update_conversation_rejects_invalid_status():
    setup_admin()

    try:
        response = client.patch(
            f"{base_url()}/{CONVERSATION_ID}",
            json={"status": "pending"},
        )

        assert response.status_code == 422

    finally:
        teardown()


def test_update_conversation_rolls_back_on_database_failure():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        make_conversation()
    )
    mock_db.commit.side_effect = Exception("Database failure")

    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{CONVERSATION_ID}",
            json={"status": "closed"},
        )

        assert response.status_code == 500
        assert response.json()["detail"] == (
            "Failed to update conversation"
        )
        mock_db.rollback.assert_called_once()

    finally:
        teardown()


# --------------------------------------------------
# CREATE MESSAGE
# --------------------------------------------------

def test_create_message_successfully():
    mock_db = MagicMock()
    conversation = make_conversation()

    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        conversation
    )

    def assign_message_id(instance):
        instance.id = UUID(MESSAGE_ID)

    mock_db.add.side_effect = assign_message_id
    mock_db.refresh.side_effect = lambda instance: None

    setup_admin(mock_db)

    try:
        response = client.post(
            f"{base_url()}/{CONVERSATION_ID}/messages",
            json={
                "role": "user",
                "content": "Hello MADHU",
                "metadata": {"source": "test"},
            },
        )

        assert response.status_code == 201

        data = response.json()["message"]

        assert data["role"] == "user"
        assert data["content"] == "Hello MADHU"
        assert data["metadata"] == {"source": "test"}

        mock_db.add.assert_called_once()
        mock_db.commit.assert_called_once()
        mock_db.refresh.assert_called_once()

    finally:
        teardown()


def test_create_message_rejects_closed_conversation():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        make_conversation(status="closed")
    )

    setup_admin(mock_db)

    try:
        response = client.post(
            f"{base_url()}/{CONVERSATION_ID}/messages",
            json={
                "role": "user",
                "content": "Hello MADHU",
            },
        )

        assert response.status_code == 409
        assert response.json()["detail"] == (
            "Cannot add messages to a closed conversation"
        )
        mock_db.add.assert_not_called()

    finally:
        teardown()


def test_create_message_rejects_empty_content():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        make_conversation()
    )

    setup_admin(mock_db)

    try:
        response = client.post(
            f"{base_url()}/{CONVERSATION_ID}/messages",
            json={
                "role": "user",
                "content": "   ",
            },
        )

        assert response.status_code == 422
        assert response.json()["detail"] == (
            "Message content cannot be empty"
        )
        mock_db.add.assert_not_called()

    finally:
        teardown()


def test_create_message_rejects_invalid_role():
    setup_admin()

    try:
        response = client.post(
            f"{base_url()}/{CONVERSATION_ID}/messages",
            json={
                "role": "system",
                "content": "Test message",
            },
        )

        assert response.status_code == 422

    finally:
        teardown()


def test_create_message_rolls_back_on_database_failure():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        make_conversation()
    )
    mock_db.commit.side_effect = Exception("Database failure")

    setup_admin(mock_db)

    try:
        response = client.post(
            f"{base_url()}/{CONVERSATION_ID}/messages",
            json={
                "role": "user",
                "content": "Hello MADHU",
            },
        )

        assert response.status_code == 500
        assert response.json()["detail"] == (
            "Failed to create message"
        )
        mock_db.rollback.assert_called_once()

    finally:
        teardown()


# --------------------------------------------------
# LIST MESSAGES
# --------------------------------------------------

def test_list_messages_successfully():
    mock_db = MagicMock()

    conversation_result = MagicMock()
    conversation_result.scalar_one_or_none.return_value = (
        make_conversation()
    )

    message_result = MagicMock()
    message_result.scalars.return_value.all.return_value = [
        make_message()
    ]

    mock_db.execute.side_effect = [
        conversation_result,
        message_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{CONVERSATION_ID}/messages"
        )

        assert response.status_code == 200

        data = response.json()

        assert data["limit"] == 50
        assert data["has_next"] is False
        assert data["next_cursor"] is None
        assert len(data["messages"]) == 1
        assert data["messages"][0]["content"] == "Hello MADHU"
        assert data["messages"][0]["role"] == "user"

    finally:
        teardown()


def test_list_messages_returns_empty_results():
    mock_db = MagicMock()

    conversation_result = MagicMock()
    conversation_result.scalar_one_or_none.return_value = (
        make_conversation()
    )

    message_result = MagicMock()
    message_result.scalars.return_value.all.return_value = []

    mock_db.execute.side_effect = [
        conversation_result,
        message_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{CONVERSATION_ID}/messages"
        )

        assert response.status_code == 200

        data = response.json()

        assert data["messages"] == []
        assert data["has_next"] is False
        assert data["next_cursor"] is None

    finally:
        teardown()


def test_list_messages_supports_cursor_pagination():
    mock_db = MagicMock()

    conversation_result = MagicMock()
    conversation_result.scalar_one_or_none.return_value = (
        make_conversation()
    )

    created_at = datetime.now(timezone.utc)

    newer = make_message()
    newer.id = UUID("33333333-3333-4333-8333-333333333334")
    newer.created_at = created_at

    older = make_message()
    older.id = UUID("33333333-3333-4333-8333-333333333335")
    older.created_at = created_at - timedelta(minutes=1)

    message_result = MagicMock()
    message_result.scalars.return_value.all.return_value = [
        newer,
        older,
    ]

    mock_db.execute.side_effect = [
        conversation_result,
        message_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{CONVERSATION_ID}/messages",
            params={"limit": 1},
        )

        assert response.status_code == 200

        data = response.json()

        assert data["limit"] == 1
        assert data["has_next"] is True
        assert data["next_cursor"]["id"] == str(newer.id)
        assert len(data["messages"]) == 1

    finally:
        teardown()


def test_list_messages_rejects_invalid_pagination():
    mock_db = MagicMock()

    conversation_result = MagicMock()
    conversation_result.scalar_one_or_none.return_value = (
        make_conversation()
    )

    mock_db.execute.return_value = conversation_result

    setup_admin(mock_db)

    try:
        invalid_params = [
            {"limit": 0},
            {"limit": 101},
            {"cursor_id": MESSAGE_ID},
            {
                "cursor_created_at": "2026-11-17T10:00:00+00:00",
                "cursor_id": "invalid-uuid",
            },
        ]

        for params in invalid_params:
            response = client.get(
                f"{base_url()}/{CONVERSATION_ID}/messages",
                params=params,
            )

            assert response.status_code == 422

    finally:
        teardown()
# --------------------------------------------------
# GENERATE CONVERSATION SUMMARY
# --------------------------------------------------

def test_generate_conversation_summary_successfully():
    mock_db = MagicMock()
    conversation = make_conversation()

    conversation_result = MagicMock()
    conversation_result.scalar_one_or_none.return_value = conversation

    user_message = make_message()
    user_message.role = "user"
    user_message.content = "I need help with my order."

    assistant_message = make_message()
    assistant_message.role = "assistant"
    assistant_message.content = "Sure, I can help you track your order."

    message_result = MagicMock()
    message_result.scalars.return_value.all.return_value = [
        assistant_message,
        user_message,
    ]

    mock_db.execute.side_effect = [
        conversation_result,
        message_result,
    ]
    mock_db.refresh.side_effect = lambda instance: None

    setup_admin(mock_db)

    try:
        response = client.post(
            f"{base_url()}/{CONVERSATION_ID}/summary"
        )

        assert response.status_code == 200

        data = response.json()

        assert data["conversation_id"] == CONVERSATION_ID
        assert "User: I need help with my order." in data["summary"]
        assert (
            "Assistant: Sure, I can help you track your order."
            in data["summary"]
        )
        assert data["messages_used"] == 2
        assert data["summary_updated_at"] is not None

        assert conversation.summary == data["summary"]
        assert conversation.summary_updated_at is not None

        mock_db.commit.assert_called_once()

    finally:
        teardown()


def test_generate_conversation_summary_rejects_empty_conversation():
    mock_db = MagicMock()

    conversation_result = MagicMock()
    conversation_result.scalar_one_or_none.return_value = (
        make_conversation()
    )

    message_result = MagicMock()
    message_result.scalars.return_value.all.return_value = []

    mock_db.execute.side_effect = [
        conversation_result,
        message_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.post(
            f"{base_url()}/{CONVERSATION_ID}/summary"
        )

        assert response.status_code == 422
        assert response.json()["detail"] == (
            "Cannot generate summary for an empty conversation"
        )

        mock_db.commit.assert_not_called()

    finally:
        teardown()


def test_generate_conversation_summary_returns_404_when_missing():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = None

    setup_admin(mock_db)

    try:
        response = client.post(
            f"{base_url()}/{CONVERSATION_ID}/summary"
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Conversation not found"

    finally:
        teardown()


# --------------------------------------------------
# RETRIEVE CONVERSATION SUMMARY
# --------------------------------------------------

def test_retrieve_conversation_summary_successfully():
    mock_db = MagicMock()
    conversation = make_conversation()

    conversation.summary = (
        "- User: I need help with my order.\n"
        "- Assistant: Sure, I can help you track your order."
    )
    conversation.summary_updated_at = datetime.now(timezone.utc)

    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        conversation
    )

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{CONVERSATION_ID}/summary"
        )

        assert response.status_code == 200

        data = response.json()

        assert data["conversation_id"] == CONVERSATION_ID
        assert data["summary"] == conversation.summary
        assert data["summary_updated_at"] is not None

    finally:
        teardown()


def test_retrieve_conversation_summary_when_not_generated():
    mock_db = MagicMock()
    conversation = make_conversation()

    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        conversation
    )

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{CONVERSATION_ID}/summary"
        )

        assert response.status_code == 200

        data = response.json()

        assert data["conversation_id"] == CONVERSATION_ID
        assert data["summary"] is None
        assert data["summary_updated_at"] is None

    finally:
        teardown()


def test_retrieve_conversation_summary_returns_404_when_missing():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = None

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{CONVERSATION_ID}/summary"
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Conversation not found"

    finally:
        teardown()