
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import DateTime

from app.core.security import require_admin
from app.db.session import get_db
from app.main import app
from app.models.follow_up import FollowUp


client = TestClient(app)

ORG_ID = "efdfb6e6-0184-4ff6-9bbb-6a99a57b1fc8"
OTHER_ORG_ID = "9b84ee15-28a4-4ed3-9719-09af9038f451"
ADMIN_ID = "f00ccf60-0f09-47ba-ae67-2c7eb2b0d245"
LEAD_ID = "22222222-2222-4222-8222-222222222222"
FOLLOW_UP_ID = "33333333-3333-4333-8333-333333333333"
ASSIGNED_USER_ID = "04d10d2d-c299-4799-96ef-3f0026f4a3fa"
OTHER_USER_ID = "14d10d2d-c299-4799-96ef-3f0026f4a3fa"
THIRD_USER_ID = "24d10d2d-c299-4799-96ef-3f0026f4a3fa"
NOW = datetime.now(timezone.utc)
DUE_AT = NOW + timedelta(days=1)


def override_admin():
    return SimpleNamespace(
        id=UUID(ADMIN_ID),
        organization_id=UUID(ORG_ID),
        role="admin",
    )


def setup_admin(mock_db=None):
    app.dependency_overrides[require_admin] = override_admin

    if mock_db is not None:
        app.dependency_overrides[get_db] = lambda: mock_db


def teardown():
    app.dependency_overrides.clear()


def base_url():
    return f"/api/organizations/{ORG_ID}/follow-ups"


def make_lead(
    lead_id=LEAD_ID,
    organization_id=ORG_ID,
):
    return SimpleNamespace(
        id=UUID(lead_id),
        organization_id=UUID(organization_id),
    )


def make_follow_up(
    follow_up_id=FOLLOW_UP_ID,
    organization_id=ORG_ID,
    lead_id=LEAD_ID,
    assigned_to=None,
    title="Call customer",
    description="Discuss requirements",
    follow_up_type="call",
    follow_up_status="pending",
    due_at=DUE_AT,
    completed_at=None,
):
    return SimpleNamespace(
        id=UUID(follow_up_id),
        organization_id=UUID(organization_id),
        lead_id=UUID(lead_id),
        assigned_to=(
            UUID(assigned_to) if assigned_to else None
        ),
        title=title,
        description=description,
        follow_up_type=follow_up_type,
        status=follow_up_status,
        due_at=due_at,
        completed_at=completed_at,
        created_at=NOW,
        updated_at=NOW,
    )


def assign_follow_up_fields(instance):
    if isinstance(instance, FollowUp):
        instance.id = UUID(FOLLOW_UP_ID)
        instance.organization_id = UUID(ORG_ID)
        instance.created_at = NOW
        instance.updated_at = NOW


# --------------------------------------------------
# FOLLOW-UP MODEL TESTS
# --------------------------------------------------


def test_follow_up_table_name():
    assert FollowUp.__tablename__ == "follow_ups"


def test_follow_up_has_all_expected_columns():
    expected_columns = {
        "id",
        "organization_id",
        "lead_id",
        "assigned_to",
        "title",
        "description",
        "follow_up_type",
        "status",
        "due_at",
        "completed_at",
        "created_at",
        "updated_at",
    }

    actual_columns = set(FollowUp.__table__.columns.keys())

    assert actual_columns == expected_columns


def test_follow_up_required_fields_are_not_nullable():
    required_fields = [
        "id",
        "organization_id",
        "lead_id",
        "title",
        "follow_up_type",
        "status",
        "due_at",
        "created_at",
        "updated_at",
    ]

    for field in required_fields:
        assert FollowUp.__table__.columns[field].nullable is False


def test_follow_up_optional_fields_are_nullable():
    optional_fields = [
        "assigned_to",
        "description",
        "completed_at",
    ]

    for field in optional_fields:
        assert FollowUp.__table__.columns[field].nullable is True


def test_follow_up_default_values():
    assert FollowUp.__table__.columns["follow_up_type"].default.arg == "task"
    assert FollowUp.__table__.columns["status"].default.arg == "pending"


def test_follow_up_date_fields_use_timezone():
    date_fields = [
        "due_at",
        "completed_at",
        "created_at",
        "updated_at",
    ]

    for field in date_fields:
        column_type = FollowUp.__table__.columns[field].type
        assert isinstance(column_type, DateTime)
        assert column_type.timezone is True


def test_follow_up_foreign_keys():
    foreign_keys = {
        (fk.parent.name, fk.target_fullname, fk.ondelete)
        for fk in FollowUp.__table__.foreign_keys
    }

    assert (
        "organization_id",
        "organizations.id",
        "CASCADE",
    ) in foreign_keys

    assert (
        "lead_id",
        "leads.id",
        "CASCADE",
    ) in foreign_keys

    assert (
        "assigned_to",
        "users.id",
        "SET NULL",
    ) in foreign_keys


def test_follow_up_indexes():
    index_names = {
        index.name for index in FollowUp.__table__.indexes
    }

    assert "ix_follow_up_org_lead_due" in index_names
    assert "ix_follow_up_org_status_due" in index_names
    assert "ix_follow_ups_assigned_to" in index_names
    assert "ix_follow_ups_lead_id" in index_names
    assert "ix_follow_ups_organization_id" in index_names


# --------------------------------------------------
# CREATE FOLLOW-UP TESTS
# --------------------------------------------------


def test_create_follow_up_successfully():
    mock_db = MagicMock()
    lead = make_lead()

    mock_db.execute.return_value.scalar_one_or_none.return_value = lead
    mock_db.add.side_effect = assign_follow_up_fields

    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={
                "lead_id": LEAD_ID,
                "title": "Call customer",
                "description": "Discuss requirements",
                "follow_up_type": "call",
                "due_at": DUE_AT.isoformat(),
            },
        )

        assert response.status_code == 201

        data = response.json()["follow_up"]

        assert data["title"] == "Call customer"
        assert data["description"] == "Discuss requirements"
        assert data["follow_up_type"] == "call"
        assert data["status"] == "pending"
        assert data["lead_id"] == LEAD_ID

        mock_db.add.assert_called_once()
        mock_db.commit.assert_called_once()
        mock_db.refresh.assert_called_once()

    finally:
        teardown()


def test_create_follow_up_rejects_invalid_organization():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.post(
            f"/api/organizations/{OTHER_ORG_ID}/follow-ups",
            json={
                "lead_id": LEAD_ID,
                "title": "Call customer",
                "due_at": DUE_AT.isoformat(),
            },
        )

        assert response.status_code == 403
        mock_db.add.assert_not_called()

    finally:
        teardown()


def test_create_follow_up_rejects_invalid_lead_id():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={
                "lead_id": "invalid-id",
                "title": "Call customer",
                "due_at": DUE_AT.isoformat(),
            },
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Invalid lead ID"

    finally:
        teardown()


def test_create_follow_up_rejects_missing_lead():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = None

    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={
                "lead_id": LEAD_ID,
                "title": "Call customer",
                "due_at": DUE_AT.isoformat(),
            },
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Lead not found"

    finally:
        teardown()


def test_create_follow_up_rejects_empty_title():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = make_lead()

    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={
                "lead_id": LEAD_ID,
                "title": "   ",
                "due_at": DUE_AT.isoformat(),
            },
        )

        assert response.status_code == 422
        assert response.json()["detail"] == "Title cannot be empty"

    finally:
        teardown()


def test_create_follow_up_rejects_invalid_type():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={
                "lead_id": LEAD_ID,
                "title": "Call customer",
                "follow_up_type": "invalid",
                "due_at": DUE_AT.isoformat(),
            },
        )

        assert response.status_code == 422

    finally:
        teardown()


def test_create_follow_up_rejects_timezone_naive_due_date():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = make_lead()

    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={
                "lead_id": LEAD_ID,
                "title": "Call customer",
                "due_at": "2026-12-01T10:00:00",
            },
        )

        assert response.status_code == 422
        assert "timezone" in response.json()["detail"].lower()

    finally:
        teardown()


def test_create_follow_up_with_assigned_user():
    mock_db = MagicMock()

    mock_db.execute.side_effect = [
        MagicMock(
            **{
                "scalar_one_or_none.return_value": make_lead()
            }
        ),
        MagicMock(
            **{
                "scalar_one_or_none.return_value": SimpleNamespace(
                    id=UUID(ASSIGNED_USER_ID),
                    organization_id=UUID(ORG_ID),
                )
            }
        ),
    ]

    mock_db.add.side_effect = assign_follow_up_fields

    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={
                "lead_id": LEAD_ID,
                "assigned_to": ASSIGNED_USER_ID,
                "title": "Call customer",
                "due_at": DUE_AT.isoformat(),
            },
        )

        assert response.status_code == 201
        assert response.json()["follow_up"]["assigned_to"] == ASSIGNED_USER_ID

    finally:
        teardown()


def test_create_follow_up_rejects_assigned_user_from_another_organization():
    mock_db = MagicMock()

    mock_db.execute.side_effect = [
        MagicMock(
            **{
                "scalar_one_or_none.return_value": make_lead()
            }
        ),
        MagicMock(
            **{
                "scalar_one_or_none.return_value": None
            }
        ),
    ]

    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={
                "lead_id": LEAD_ID,
                "assigned_to": ASSIGNED_USER_ID,
                "title": "Call customer",
                "due_at": DUE_AT.isoformat(),
            },
        )

        assert response.status_code == 404
        assert "Assigned user not found" in response.json()["detail"]

    finally:
        teardown()


# --------------------------------------------------
# LIST FOLLOW-UP TESTS
# --------------------------------------------------


def test_list_follow_ups_successfully():
    mock_db = MagicMock()
    follow_up = make_follow_up()

    count_result = MagicMock()
    count_result.scalar_one.return_value = 1

    list_result = MagicMock()
    list_result.scalars.return_value.all.return_value = [follow_up]

    mock_db.execute.side_effect = [
        count_result,
        list_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(base_url())

        assert response.status_code == 200

        data = response.json()

        assert data["total"] == 1
        assert data["page"] == 1
        assert data["limit"] == 20
        assert len(data["follow_ups"]) == 1
        assert data["follow_ups"][0]["title"] == "Call customer"

    finally:
        teardown()


def test_list_follow_ups_with_pagination():
    mock_db = MagicMock()

    count_result = MagicMock()
    count_result.scalar_one.return_value = 45

    list_result = MagicMock()
    list_result.scalars.return_value.all.return_value = []

    mock_db.execute.side_effect = [
        count_result,
        list_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"page": 2, "limit": 10},
        )

        assert response.status_code == 200

        data = response.json()

        assert data["total"] == 45
        assert data["page"] == 2
        assert data["limit"] == 10
        assert data["total_pages"] == 5

    finally:
        teardown()


def test_list_follow_ups_rejects_invalid_status():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"status": "invalid"},
        )

        assert response.status_code == 422
        assert response.json()["detail"] == "Invalid follow-up status"

    finally:
        teardown()


def test_list_follow_ups_rejects_invalid_page():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"page": 0},
        )

        assert response.status_code == 422

    finally:
        teardown()


def test_list_follow_ups_rejects_limit_above_100():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"limit": 101},
        )

        assert response.status_code == 422

    finally:
        teardown()


def test_list_overdue_follow_ups():
    mock_db = MagicMock()

    overdue_follow_up = make_follow_up(
        due_at=NOW - timedelta(days=1),
    )

    count_result = MagicMock()
    count_result.scalar_one.return_value = 1

    list_result = MagicMock()
    list_result.scalars.return_value.all.return_value = [
        overdue_follow_up
    ]

    mock_db.execute.side_effect = [
        count_result,
        list_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"overdue": True},
        )

        assert response.status_code == 200
        assert response.json()["total"] == 1
        assert response.json()["follow_ups"][0]["status"] == "pending"

    finally:
        teardown()

def test_list_follow_ups_with_due_after_filter():
    mock_db = MagicMock()

    count_result = MagicMock()
    count_result.scalar_one.return_value = 1

    list_result = MagicMock()
    list_result.scalars.return_value.all.return_value = [
        make_follow_up()
    ]

    mock_db.execute.side_effect = [count_result, list_result]
    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"due_after": NOW.isoformat()},
        )

        assert response.status_code == 200
        assert response.json()["total"] == 1

    finally:
        teardown()


def test_list_follow_ups_with_due_before_filter():
    mock_db = MagicMock()

    count_result = MagicMock()
    count_result.scalar_one.return_value = 1

    list_result = MagicMock()
    list_result.scalars.return_value.all.return_value = [
        make_follow_up()
    ]

    mock_db.execute.side_effect = [count_result, list_result]
    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"due_before": DUE_AT.isoformat()},
        )

        assert response.status_code == 200
        assert response.json()["total"] == 1

    finally:
        teardown()


def test_list_follow_ups_with_due_date_range():
    mock_db = MagicMock()

    count_result = MagicMock()
    count_result.scalar_one.return_value = 1

    list_result = MagicMock()
    list_result.scalars.return_value.all.return_value = [
        make_follow_up()
    ]

    mock_db.execute.side_effect = [count_result, list_result]
    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={
                "due_after": NOW.isoformat(),
                "due_before": DUE_AT.isoformat(),
            },
        )

        assert response.status_code == 200
        assert response.json()["total"] == 1

    finally:
        teardown()


def test_list_follow_ups_rejects_due_after_without_timezone():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"due_after": "2026-11-29T10:00:00"},
        )

        assert response.status_code == 422
        assert response.json()["detail"] == (
            "Due date must include timezone information"
        )

    finally:
        teardown()


def test_list_follow_ups_rejects_due_before_without_timezone():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"due_before": "2026-11-29T10:00:00"},
        )

        assert response.status_code == 422
        assert response.json()["detail"] == (
            "Due date must include timezone information"
        )

    finally:
        teardown()


def test_list_follow_ups_rejects_invalid_due_date_range():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={
                "due_after": DUE_AT.isoformat(),
                "due_before": NOW.isoformat(),
            },
        )

        assert response.status_code == 422
        assert response.json()["detail"] == (
            "due_after must be before or equal to due_before"
        )

    finally:
        teardown()


# --------------------------------------------------
# RETRIEVE FOLLOW-UP TESTS
# --------------------------------------------------


def test_retrieve_follow_up_successfully():
    mock_db = MagicMock()
    follow_up = make_follow_up()

    mock_db.execute.return_value.scalar_one_or_none.return_value = follow_up

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{FOLLOW_UP_ID}"
        )

        assert response.status_code == 200
        assert response.json()["follow_up"]["id"] == FOLLOW_UP_ID

    finally:
        teardown()


def test_retrieve_follow_up_rejects_invalid_id():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/invalid-id"
        )

        assert response.status_code == 400

    finally:
        teardown()


def test_retrieve_follow_up_returns_404_when_not_found():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = None

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{FOLLOW_UP_ID}"
        )

        assert response.status_code == 404

    finally:
        teardown()


# --------------------------------------------------
# UPDATE FOLLOW-UP TESTS
# --------------------------------------------------


def test_update_follow_up_successfully():
    mock_db = MagicMock()
    follow_up = make_follow_up()

    mock_db.execute.return_value.scalar_one_or_none.return_value = follow_up

    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{FOLLOW_UP_ID}",
            json={
                "title": "Updated customer call",
                "description": "Discuss pricing",
            },
        )

        assert response.status_code == 200

        data = response.json()["follow_up"]

        assert data["title"] == "Updated customer call"
        assert data["description"] == "Discuss pricing"

        mock_db.commit.assert_called_once()
        mock_db.refresh.assert_called_once()

    finally:
        teardown()


def test_update_follow_up_rejects_empty_title():
    mock_db = MagicMock()
    follow_up = make_follow_up()

    mock_db.execute.return_value.scalar_one_or_none.return_value = follow_up

    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{FOLLOW_UP_ID}",
            json={"title": "   "},
        )

        assert response.status_code == 422
        assert response.json()["detail"] == "Title cannot be empty"

    finally:
        teardown()


def test_update_follow_up_rejects_naive_due_date():
    mock_db = MagicMock()
    follow_up = make_follow_up()

    mock_db.execute.return_value.scalar_one_or_none.return_value = follow_up

    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{FOLLOW_UP_ID}",
            json={"due_at": "2026-12-01T10:00:00"},
        )

        assert response.status_code == 422

    finally:
        teardown()


def test_update_follow_up_rejects_completed_follow_up():
    mock_db = MagicMock()

    follow_up = make_follow_up(
        follow_up_status="completed",
        completed_at=NOW,
    )

    mock_db.execute.return_value.scalar_one_or_none.return_value = follow_up

    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{FOLLOW_UP_ID}",
            json={"title": "Updated title"},
        )

        assert response.status_code == 409
        assert "Only pending" in response.json()["detail"]

    finally:
        teardown()


# --------------------------------------------------
# COMPLETE FOLLOW-UP TESTS
# --------------------------------------------------


def test_complete_follow_up_successfully():
    mock_db = MagicMock()
    follow_up = make_follow_up()

    mock_db.execute.return_value.scalar_one_or_none.return_value = follow_up

    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{FOLLOW_UP_ID}/complete"
        )

        assert response.status_code == 200

        data = response.json()["follow_up"]

        assert data["status"] == "completed"
        assert data["completed_at"] is not None

        mock_db.commit.assert_called_once()
        mock_db.refresh.assert_called_once()

    finally:
        teardown()


def test_complete_follow_up_rejects_already_completed():
    mock_db = MagicMock()

    follow_up = make_follow_up(
        follow_up_status="completed",
        completed_at=NOW,
    )

    mock_db.execute.return_value.scalar_one_or_none.return_value = follow_up

    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{FOLLOW_UP_ID}/complete"
        )

        assert response.status_code == 409

    finally:
        teardown()


# --------------------------------------------------
# CANCEL FOLLOW-UP TESTS
# --------------------------------------------------


def test_cancel_follow_up_successfully():
    mock_db = MagicMock()
    follow_up = make_follow_up()

    mock_db.execute.return_value.scalar_one_or_none.return_value = follow_up

    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{FOLLOW_UP_ID}/cancel"
        )

        assert response.status_code == 200

        data = response.json()["follow_up"]

        assert data["status"] == "cancelled"
        assert data["completed_at"] is None

        mock_db.commit.assert_called_once()
        mock_db.refresh.assert_called_once()

    finally:
        teardown()


def test_cancel_follow_up_rejects_already_cancelled():
    mock_db = MagicMock()

    follow_up = make_follow_up(
        follow_up_status="cancelled",
    )

    mock_db.execute.return_value.scalar_one_or_none.return_value = follow_up

    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{FOLLOW_UP_ID}/cancel"
        )

        assert response.status_code == 409

    finally:
        teardown()


# --------------------------------------------------
# ORGANIZATION ISOLATION TESTS
# --------------------------------------------------


def test_follow_up_cannot_be_retrieved_from_another_organization():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            f"/api/organizations/{OTHER_ORG_ID}/follow-ups/{FOLLOW_UP_ID}"
        )

        assert response.status_code == 403

    finally:
        teardown()


def test_follow_up_not_found_in_another_organization_scope():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = None

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{FOLLOW_UP_ID}"
        )

        assert response.status_code == 404

    finally:
        teardown()

# --------------------------------------------------
# FOLLOW-UP DASHBOARD SUMMARY TESTS
# --------------------------------------------------



def test_follow_up_summary_returns_all_metrics():
    mock_db = MagicMock()

    summary = SimpleNamespace(
        total=20,
        pending=8,
        completed=7,
        cancelled=5,
        overdue=2,
        due_today=3,
        upcoming=3,

    )

    assigned = [
        SimpleNamespace(
            id=UUID(ASSIGNED_USER_ID),
            name="Alex",
            count=12,
            pending=5,
            completed=6,
            overdue=2,

        ),
        SimpleNamespace(
            id=None,
            name=None,
            count=8,
            pending=3,
            completed=1,
            overdue=0,
        ),
    ]

    types = [
        SimpleNamespace(follow_up_type="call", count=8),
        SimpleNamespace(follow_up_type="email", count=4),
        SimpleNamespace(follow_up_type="meeting", count=3),
        SimpleNamespace(follow_up_type="task", count=5),
    ]

    mock_db.execute.side_effect = [
        SimpleNamespace(one=MagicMock(return_value=summary)),
        SimpleNamespace(all=MagicMock(return_value=assigned)),
        SimpleNamespace(all=MagicMock(return_value=types)),
    ]

    setup_admin(mock_db)

    try:
        response = client.get(f"{base_url()}/summary")

        assert response.status_code == 200
        assert response.json() == {
            "organization_id": ORG_ID,
            "summary": {
                "total": 20,
                "pending": 8,
                "completed": 7,
                "cancelled": 5,
                "overdue": 2,
                "due_today": 3,
                "upcoming": 3,
                "completion_rate": 46.67,
                "overdue_rate": 25.0,
            },
                        "assigned_users": [
                {
                    "user_id": ASSIGNED_USER_ID,
                    "name": "Alex",
                    "count": 12,
                    "pending": 5,
                    "completed": 6,
                    "overdue": 2,
                    "completion_rate": 54.55,
                    "overdue_rate": 40.0,
                    "workload": 12,
                    "rank": 1,
                },
                {
                    "user_id": None,
                    "name": "Unassigned",
                    "count": 8,
                    "pending": 3,
                    "completed": 1,
                    "overdue": 0,
                    "completion_rate": 25.0,
                    "overdue_rate": 0.0,
                    "workload": 8,
                    "rank": None,
                },
            ],
            "follow_up_types": [
                {"follow_up_type": "call", "count": 8},
                {"follow_up_type": "email", "count": 4},
                {"follow_up_type": "meeting", "count": 3},
                {"follow_up_type": "task", "count": 5},
            ],
        }

        assert mock_db.execute.call_count == 3
    finally:
        teardown()




def test_follow_up_summary_returns_zero_metrics_when_empty():
    mock_db = MagicMock()

    summary = SimpleNamespace(
        total=0,
        pending=0,
        completed=0,
        cancelled=0,
        overdue=0,
        due_today=0,
        upcoming=0,
    )

    mock_db.execute.side_effect = [
        SimpleNamespace(one=MagicMock(return_value=summary)),
        SimpleNamespace(all=MagicMock(return_value=[])),
        SimpleNamespace(all=MagicMock(return_value=[])),
    ]

    setup_admin(mock_db)

    try:
        response = client.get(f"{base_url()}/summary")

        assert response.status_code == 200
        assert response.json() == {
            "organization_id": ORG_ID,
            "summary": {
                "total": 0,
                "pending": 0,
                "completed": 0,
                "cancelled": 0,
                "overdue": 0,
                "due_today": 0,
                "upcoming": 0,
                "completion_rate": 0.0,
                "overdue_rate": 0.0,
            },
            "assigned_users": [],
            "follow_up_types": [],
        }

        assert mock_db.execute.call_count == 3
    finally:
        teardown()



def test_follow_up_summary_rejects_invalid_organization_id():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            "/api/organizations/invalid/follow-ups/summary"
        )

        assert response.status_code == 400
        mock_db.execute.assert_not_called()
    finally:
        teardown()


def test_follow_up_summary_rejects_another_organization():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            f"/api/organizations/{OTHER_ORG_ID}/follow-ups/summary"
        )

        assert response.status_code == 403
        mock_db.execute.assert_not_called()
    finally:
        teardown()

def test_follow_up_summary_rejects_due_after_without_timezone():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/summary",
            params={"due_after": "2026-11-29T10:00:00"},
        )

        assert response.status_code == 422
        mock_db.execute.assert_not_called()
    finally:
        teardown()


def test_follow_up_summary_rejects_due_before_without_timezone():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/summary",
            params={"due_before": "2026-11-29T10:00:00"},
        )

        assert response.status_code == 422
        mock_db.execute.assert_not_called()
    finally:
        teardown()


def test_follow_up_summary_rejects_invalid_date_range():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/summary",
            params={
                "due_after": "2026-11-30T10:00:00Z",
                "due_before": "2026-11-29T10:00:00Z",
            },
        )

        assert response.status_code == 422
        assert response.json()["detail"] == (
            "due_after must be before or equal to due_before"
        )
        mock_db.execute.assert_not_called()
    finally:
        teardown()


def test_follow_up_summary_applies_date_filters_to_all_queries():
    mock_db = MagicMock()

    summary = SimpleNamespace(
        total=2,
        pending=1,
        completed=1,
        cancelled=0,
        overdue=0,
        due_today=1,
        upcoming=0,
    )

    mock_db.execute.side_effect = [
        SimpleNamespace(one=MagicMock(return_value=summary)),
        SimpleNamespace(all=MagicMock(return_value=[])),
        SimpleNamespace(all=MagicMock(return_value=[])),
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/summary",
            params={
                "due_after": "2026-11-01T00:00:00Z",
                "due_before": "2026-11-30T23:59:59Z",
            },
        )

        assert response.status_code == 200
        assert mock_db.execute.call_count == 3

        for call in mock_db.execute.call_args_list:
            statement = str(call.args[0])
            assert "follow_ups.due_at >=" in statement
            assert "follow_ups.due_at <=" in statement
    finally:
        teardown()

def test_follow_up_summary_ranks_assigned_users_by_productivity():
    mock_db = MagicMock()

    summary = SimpleNamespace(
        total=30,
        pending=10,
        completed=15,
        cancelled=5,
        overdue=3,
        due_today=0,
        upcoming=0,
    )

    assigned = [
        SimpleNamespace(
            id=UUID(ASSIGNED_USER_ID),
            name="Alex",
            count=10,
            pending=5,
            completed=5,
            overdue=2,
        ),
        SimpleNamespace(
            id=UUID(OTHER_USER_ID),
            name="Bob",
            count=12,
            pending=4,
            completed=8,
            overdue=1,
        ),
        SimpleNamespace(
            id=UUID(THIRD_USER_ID),
            name="Charlie",
            count=8,
            pending=1,
            completed=7,
            overdue=0,
        ),
    ]

    mock_db.execute.side_effect = [
        SimpleNamespace(one=MagicMock(return_value=summary)),
        SimpleNamespace(all=MagicMock(return_value=assigned)),
        SimpleNamespace(all=MagicMock(return_value=[])),
    ]

    setup_admin(mock_db)

    try:
        response = client.get(f"{base_url()}/summary")

        assert response.status_code == 200

        users = response.json()["assigned_users"]

        assert [user["name"] for user in users] == [
            "Charlie",
            "Bob",
            "Alex",
        ]

        assert [user["rank"] for user in users] == [1, 2, 3]

        assert [user["completion_rate"] for user in users] == [
            87.5,
            66.67,
            50.0,
        ]

        assert [user["workload"] for user in users] == [
            8,
            12,
            10,
        ]

        assert mock_db.execute.call_count == 3
    finally:
        teardown()


def test_follow_up_summary_uses_workload_to_break_ranking_ties():
    mock_db = MagicMock()

    summary = SimpleNamespace(
        total=20,
        pending=10,
        completed=10,
        cancelled=0,
        overdue=0,
        due_today=0,
        upcoming=0,
    )

    assigned = [
        SimpleNamespace(
            id=UUID(ASSIGNED_USER_ID),
            name="Alex",
            count=10,
            pending=5,
            completed=5,
            overdue=0,
        ),
        SimpleNamespace(
            id=UUID(OTHER_USER_ID),
            name="Bob",
            count=14,
            pending=7,
            completed=7,
            overdue=0,
        ),
    ]

    mock_db.execute.side_effect = [
        SimpleNamespace(one=MagicMock(return_value=summary)),
        SimpleNamespace(all=MagicMock(return_value=assigned)),
        SimpleNamespace(all=MagicMock(return_value=[])),
    ]

    setup_admin(mock_db)

    try:
        response = client.get(f"{base_url()}/summary")

        assert response.status_code == 200

        users = response.json()["assigned_users"]

        assert [user["name"] for user in users] == ["Bob", "Alex"]
        assert [user["rank"] for user in users] == [1, 2]
    finally:
        teardown()


def test_follow_up_summary_handles_zero_productivity_denominators():
    mock_db = MagicMock()

    summary = SimpleNamespace(
        total=5,
        pending=0,
        completed=0,
        cancelled=5,
        overdue=0,
        due_today=0,
        upcoming=0,
    )

    assigned = [
        SimpleNamespace(
            id=UUID(ASSIGNED_USER_ID),
            name="Alex",
            count=5,
            pending=0,
            completed=0,
            overdue=0,
        ),
    ]

    mock_db.execute.side_effect = [
        SimpleNamespace(one=MagicMock(return_value=summary)),
        SimpleNamespace(all=MagicMock(return_value=assigned)),
        SimpleNamespace(all=MagicMock(return_value=[])),
    ]

    setup_admin(mock_db)

    try:
        response = client.get(f"{base_url()}/summary")

        assert response.status_code == 200

        users = response.json()["assigned_users"]

        assert len(users) == 1
        assert users[0]["completion_rate"] == 0.0
        assert users[0]["overdue_rate"] == 0.0
        assert users[0]["workload"] == 5
        assert users[0]["rank"] is None
    finally:
        teardown()

# --------------------------------------------------
# FOLLOW-UP PRODUCTIVITY TRENDS TESTS
# --------------------------------------------------


def test_follow_up_trends_rejects_invalid_organization_id():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            "/api/organizations/invalid/follow-ups/trends",
            params={
                "start_date": "2026-11-01",
                "end_date": "2026-11-07",
            },
        )

        assert response.status_code == 400
        mock_db.execute.assert_not_called()
    finally:
        teardown()


def test_follow_up_trends_rejects_another_organization():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            f"/api/organizations/{OTHER_ORG_ID}/follow-ups/trends",
            params={
                "start_date": "2026-11-01",
                "end_date": "2026-11-07",
            },
        )

        assert response.status_code == 403
        mock_db.execute.assert_not_called()
    finally:
        teardown()


def test_follow_up_trends_requires_start_and_end_dates():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(f"{base_url()}/trends")

        assert response.status_code == 422
        mock_db.execute.assert_not_called()
    finally:
        teardown()


@pytest.mark.parametrize(
    "params",
    [
        {
            "start_date": "2026-11-10",
            "end_date": "2026-11-01",
        },
        {
            "start_date": "2026-01-01",
            "end_date": "2027-01-03",
        },
        {
            "start_date": "invalid",
            "end_date": "2026-11-07",
        },
    ],
)
def test_follow_up_trends_rejects_invalid_date_ranges(params):
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/trends",
            params=params,
        )

        assert response.status_code == 422
        mock_db.execute.assert_not_called()
    finally:
        teardown()


def test_follow_up_trends_rejects_invalid_granularity():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/trends",
            params={
                "start_date": "2026-11-01",
                "end_date": "2026-11-07",
                "granularity": "monthly",
            },
        )

        assert response.status_code == 422
        mock_db.execute.assert_not_called()
    finally:
        teardown()

def test_follow_up_trends_returns_daily_metrics_and_assignee_comparisons():
    mock_db = MagicMock()

    mock_db.execute.side_effect = [
        SimpleNamespace(
            all=MagicMock(
                return_value=[
                    SimpleNamespace(
                        period=datetime(2026, 11, 1),
                        count=3,
                    ),
                    SimpleNamespace(
                        period=datetime(2026, 11, 3),
                        count=2,
                    ),
                ]
            )
        ),
        SimpleNamespace(
            all=MagicMock(
                return_value=[
                    SimpleNamespace(
                        period=datetime(2026, 11, 2),
                        count=4,
                    )
                ]
            )
        ),
        SimpleNamespace(
            all=MagicMock(
                return_value=[
                    SimpleNamespace(
                        period=datetime(2026, 11, 1),
                        count=2,
                    )
                ]
            )
        ),
        SimpleNamespace(
            all=MagicMock(
                return_value=[
                    SimpleNamespace(
                        user_id=UUID(ASSIGNED_USER_ID),
                        name="Alex",
                        period=datetime(2026, 11, 2),
                        completed=3,
                    ),
                    SimpleNamespace(
                        user_id=None,
                        name=None,
                        period=datetime(2026, 11, 2),
                        completed=1,
                    ),
                ]
            )
        ),
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/trends",
            params={
                "start_date": "2026-11-01",
                "end_date": "2026-11-03",
            },
        )

        assert response.status_code == 200

        data = response.json()

        assert data["organization_id"] == ORG_ID
        assert data["range"] == {
            "start_date": "2026-11-01",
            "end_date": "2026-11-03",
            "granularity": "daily",
        }

        assert data["periods"] == [
            "2026-11-01",
            "2026-11-02",
            "2026-11-03",
        ]

        assert data["series"]["created"] == [
            {"period": "2026-11-01", "count": 3},
            {"period": "2026-11-02", "count": 0},
            {"period": "2026-11-03", "count": 2},
        ]

        assert data["series"]["completed"] == [
            {"period": "2026-11-01", "count": 0},
            {"period": "2026-11-02", "count": 4},
            {"period": "2026-11-03", "count": 0},
        ]

        assert data["series"]["current_overdue_backlog"] == [
            {"period": "2026-11-01", "count": 2},
            {"period": "2026-11-02", "count": 0},
            {"period": "2026-11-03", "count": 0},
        ]

        assert data["assignee_completions"] == [
            {
                "user_id": str(UUID(ASSIGNED_USER_ID)),
                "name": "Alex",
                "total_completed": 3,
                "completed": {
                    "2026-11-01": 0,
                    "2026-11-02": 3,
                    "2026-11-03": 0,
                },
            },
            {
                "user_id": None,
                "name": "Unassigned",
                "total_completed": 1,
                "completed": {
                    "2026-11-01": 0,
                    "2026-11-02": 1,
                    "2026-11-03": 0,
                },
            },
        ]

        assert "not a historical snapshot" in (
            data["overdue_backlog_note"]
        )

        assert mock_db.execute.call_count == 4

    finally:
        teardown()


def test_follow_up_trends_returns_weekly_periods_starting_monday():
    mock_db = MagicMock()

    mock_db.execute.side_effect = [
        SimpleNamespace(
            all=MagicMock(return_value=[])
        ),
        SimpleNamespace(
            all=MagicMock(return_value=[])
        ),
        SimpleNamespace(
            all=MagicMock(return_value=[])
        ),
        SimpleNamespace(
            all=MagicMock(return_value=[])
        ),
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/trends",
            params={
                "start_date": "2026-11-04",
                "end_date": "2026-11-15",
                "granularity": "weekly",
            },
        )

        assert response.status_code == 200

        data = response.json()

        assert data["periods"] == [
            "2026-11-02",
            "2026-11-09",
        ]

        assert data["range"]["granularity"] == "weekly"

        for series_name in (
            "created",
            "completed",
            "current_overdue_backlog",
        ):
            assert data["series"][series_name] == [
                {"period": "2026-11-02", "count": 0},
                {"period": "2026-11-09", "count": 0},
            ]

        assert data["assignee_completions"] == []
        assert mock_db.execute.call_count == 4

    finally:
        teardown()


def test_follow_up_trends_returns_zero_filled_daily_periods_when_empty():
    mock_db = MagicMock()

    mock_db.execute.side_effect = [
        SimpleNamespace(all=MagicMock(return_value=[])),
        SimpleNamespace(all=MagicMock(return_value=[])),
        SimpleNamespace(all=MagicMock(return_value=[])),
        SimpleNamespace(all=MagicMock(return_value=[])),
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/trends",
            params={
                "start_date": "2026-11-01",
                "end_date": "2026-11-03",
            },
        )

        assert response.status_code == 200

        data = response.json()

        assert data["periods"] == [
            "2026-11-01",
            "2026-11-02",
            "2026-11-03",
        ]

        assert all(
            item["count"] == 0
            for series in data["series"].values()
            for item in series
        )

        assert data["assignee_completions"] == []

    finally:
        teardown()
