from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

from fastapi.testclient import TestClient

from app.core.security import get_current_user
from app.db.session import get_db
from app.main import app


ORG_ID = "efdfb6e6-0184-4ff6-9bbb-6a99a57b1fc8"
OTHER_ORG_ID = "9b84ee15-28a4-4ed3-9719-09af9038f451"

ADMIN_ID = "f00ccf60-0f09-47ba-ae67-2c7eb2b0d245"
MEMBER_ID = "04d10d2d-c299-4799-96ef-3f0026f4a3fa"
OTHER_USER_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"

NOTIFICATION_ID = "22222222-2222-4222-8222-222222222222"
FOLLOW_UP_ID = "33333333-3333-4333-8333-333333333333"

NOW = datetime.now(timezone.utc)

client = TestClient(app)


def make_user(
    user_id=ADMIN_ID,
    organization_id=ORG_ID,
    role="admin",
):
    return SimpleNamespace(
        id=UUID(user_id),
        organization_id=UUID(organization_id),
        role=role,
    )


def make_notification(
    notification_id=NOTIFICATION_ID,
    user_id=ADMIN_ID,
    organization_id=ORG_ID,
    read_at=None,
):
    return SimpleNamespace(
        id=UUID(notification_id),
        organization_id=UUID(organization_id),
        user_id=UUID(user_id),
        follow_up_id=UUID(FOLLOW_UP_ID),
        notification_type="upcoming",
        title="Follow-up reminder",
        message="You have an upcoming follow-up",
        due_at=NOW,
        read_at=read_at,
        created_at=NOW,
    )


def setup_user(mock_db=None, user=None):
    if user is None:
        user = make_user()

    app.dependency_overrides[get_current_user] = lambda: user

    if mock_db is not None:
        app.dependency_overrides[get_db] = lambda: mock_db


def teardown():
    app.dependency_overrides.clear()


def base_url():
    return f"/api/organizations/{ORG_ID}/notifications"


# --------------------------------------------------
# LIST NOTIFICATION TESTS
# --------------------------------------------------


def test_list_notifications_successfully():
    mock_db = MagicMock()
    notification = make_notification()

    count_result = MagicMock()
    count_result.scalar_one.return_value = 1

    list_result = MagicMock()
    list_result.scalars.return_value.all.return_value = [notification]

    mock_db.execute.side_effect = [count_result, list_result]

    setup_user(mock_db)

    try:
        response = client.get(base_url())

        assert response.status_code == 200

        data = response.json()

        assert data["total"] == 1
        assert data["page"] == 1
        assert data["limit"] == 20
        assert data["total_pages"] == 1
        assert len(data["notifications"]) == 1

        item = data["notifications"][0]

        assert item["id"] == NOTIFICATION_ID
        assert item["user_id"] == ADMIN_ID
        assert item["follow_up_id"] == FOLLOW_UP_ID
        assert item["notification_type"] == "upcoming"
        assert item["title"] == "Follow-up reminder"
        assert item["is_read"] is False
    finally:
        teardown()


def test_list_notifications_supports_unread_filter():
    mock_db = MagicMock()

    count_result = MagicMock()
    count_result.scalar_one.return_value = 0

    list_result = MagicMock()
    list_result.scalars.return_value.all.return_value = []

    mock_db.execute.side_effect = [count_result, list_result]

    setup_user(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"is_read": "false"},
        )

        assert response.status_code == 200
        assert response.json()["total"] == 0
        assert response.json()["notifications"] == []
        assert mock_db.execute.call_count == 2
    finally:
        teardown()


def test_staff_member_can_list_own_notifications():
    mock_db = MagicMock()
    member_notification = make_notification(user_id=MEMBER_ID)

    count_result = MagicMock()
    count_result.scalar_one.return_value = 1

    list_result = MagicMock()
    list_result.scalars.return_value.all.return_value = [
        member_notification
    ]

    mock_db.execute.side_effect = [count_result, list_result]

    setup_user(
        mock_db,
        user=make_user(user_id=MEMBER_ID, role="member"),
    )

    try:
        response = client.get(base_url())

        assert response.status_code == 200
        assert response.json()["total"] == 1
        assert response.json()["notifications"][0]["user_id"] == MEMBER_ID
    finally:
        teardown()


def test_list_notifications_rejects_another_organization():
    mock_db = MagicMock()
    setup_user(mock_db)

    try:
        response = client.get(
            f"/api/organizations/{OTHER_ORG_ID}/notifications"
        )

        assert response.status_code == 403
        mock_db.execute.assert_not_called()
    finally:
        teardown()


def test_list_notifications_rejects_invalid_organization_id():
    mock_db = MagicMock()
    setup_user(mock_db)

    try:
        response = client.get(
            "/api/organizations/invalid-org/notifications"
        )

        assert response.status_code == 400
        mock_db.execute.assert_not_called()
    finally:
        teardown()


# --------------------------------------------------
# UNREAD COUNT TESTS
# --------------------------------------------------


def test_get_unread_notification_count():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one.return_value = 5

    setup_user(mock_db)

    try:
        response = client.get(base_url() + "/unread-count")

        assert response.status_code == 200
        assert response.json() == {"unread_count": 5}
        mock_db.execute.assert_called_once()
    finally:
        teardown()


# --------------------------------------------------
# MARK ONE NOTIFICATION AS READ TESTS
# --------------------------------------------------


def test_mark_notification_as_read():
    mock_db = MagicMock()
    notification = make_notification()

    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        notification
    )

    setup_user(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{NOTIFICATION_ID}/read"
        )

        assert response.status_code == 200

        data = response.json()["notification"]

        assert data["id"] == NOTIFICATION_ID
        assert data["is_read"] is True
        assert data["read_at"] is not None

        mock_db.commit.assert_called_once()
        mock_db.refresh.assert_called_once_with(notification)
    finally:
        teardown()


def test_mark_notification_as_read_returns_404_for_another_users_notification():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = None

    setup_user(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{NOTIFICATION_ID}/read"
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Notification not found"
        mock_db.commit.assert_not_called()
    finally:
        teardown()


def test_mark_notification_as_read_rejects_invalid_notification_id():
    mock_db = MagicMock()
    setup_user(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/invalid-id/read"
        )

        assert response.status_code == 400
        mock_db.execute.assert_not_called()
    finally:
        teardown()


def test_mark_already_read_notification_does_not_commit_again():
    mock_db = MagicMock()
    notification = make_notification(read_at=NOW)

    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        notification
    )

    setup_user(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{NOTIFICATION_ID}/read"
        )

        assert response.status_code == 200
        assert response.json()["notification"]["is_read"] is True
        mock_db.commit.assert_not_called()
        mock_db.refresh.assert_not_called()
    finally:
        teardown()


# --------------------------------------------------
# MARK ALL NOTIFICATIONS AS READ TESTS
# --------------------------------------------------


def test_mark_all_notifications_as_read():
    mock_db = MagicMock()
    mock_db.execute.return_value.rowcount = 3

    setup_user(mock_db)

    try:
        response = client.patch(base_url() + "/read-all")

        assert response.status_code == 200
        assert response.json()["updated_count"] == 3
        assert response.json()["message"] == (
            "Unread notifications marked as read"
        )

        mock_db.execute.assert_called_once()
        mock_db.commit.assert_called_once()
    finally:
        teardown()


def test_mark_all_notifications_as_read_when_none_are_unread():
    mock_db = MagicMock()
    mock_db.execute.return_value.rowcount = 0

    setup_user(mock_db)

    try:
        response = client.patch(base_url() + "/read-all")

        assert response.status_code == 200
        assert response.json()["updated_count"] == 0
        mock_db.commit.assert_called_once()
    finally:
        teardown()
