
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID
from app.models.lead_activity import LeadActivity
import pytest
from fastapi.testclient import TestClient
from app.models.lead import Lead
from app.main import app
from app.core.security import get_current_user, require_admin
from app.db.session import get_db


client = TestClient(app)

ORG_ID = "efdfb6e6-0184-4ff6-9bbb-6a99a57b1fc8"
OTHER_ORG_ID = "9b84ee15-28a4-4ed3-9719-09af9038f451"
ADMIN_ID = "f00ccf60-0f09-47ba-ae67-2c7eb2b0d245"
LEAD_ID = "22222222-2222-4222-8222-222222222222"

NOW = datetime.now(timezone.utc)


def override_admin():
    return SimpleNamespace(
        id=UUID(ADMIN_ID),
        organization_id=UUID(ORG_ID),
        role="admin",
    )


def override_member():
    return SimpleNamespace(
        id=UUID("04d10d2d-c299-4799-96ef-3f0026f4a3fa"),
        organization_id=UUID(ORG_ID),
        role="member",
    )

def make_lead(
    lead_id=LEAD_ID,
    organization_id=ORG_ID,
    assigned_to=None,
    name="Kumar",
    email="kumar@example.com",
    phone="9876543210",
    company="MADHU",
    lead_status="new",
    source="manual",
    notes="Interested customer",
):
    return SimpleNamespace(
        id=UUID(lead_id),
        organization_id=UUID(organization_id),
        assigned_to=assigned_to,
        name=name,
        email=email,
        phone=phone,
        company=company,
        status=lead_status,
        source=source,
        notes=notes,
        score=40,
        score_category="warm",
        contact_permission="unknown",
        permission_reference=None,
        score_reasons=[
            "Email available (+15)",
            "Phone available (+15)",
            "Company available (+10)",
        ],
        score_calculated_at=NOW,
        created_at=NOW,
        updated_at=NOW,
    )


def setup_admin(mock_db=None):
    app.dependency_overrides[require_admin] = override_admin
    if mock_db is not None:
        app.dependency_overrides[get_db] = lambda: mock_db


def teardown():
    app.dependency_overrides.clear()


def base_url():
    return f"/api/organizations/{ORG_ID}/leads"


# --------------------------------------------------
# CREATE LEAD TESTS
# --------------------------------------------------


def test_create_lead_successfully():
    mock_db = MagicMock()
    lead = make_lead()

    def assign_lead_id(instance):
        if isinstance(instance, Lead):
            instance.id = lead.id
            instance.organization_id = UUID(ORG_ID)
            instance.created_at = NOW
            instance.updated_at = NOW

    mock_db.add.side_effect = assign_lead_id
    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={
                "name": "Kumar",
                "email": "kumar@example.com",
                "phone": "9876543210",
                "company": "MADHU",
                "notes": "Interested customer",
            },
        )

        assert response.status_code == 201
        data = response.json()["lead"]

        assert data["name"] == "Kumar"
        assert data["email"] == "kumar@example.com"
        assert data["status"] == "new"
        assert data["source"] == "manual"

        assert mock_db.add.call_count == 2
        mock_db.commit.assert_called_once()
        mock_db.refresh.assert_called_once()
    finally:
        teardown()

def test_create_lead_with_valid_assigned_user():
    mock_db = MagicMock()
    assigned_user_id = UUID("04d10d2d-c299-4799-96ef-3f0026f4a3fa")

    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        SimpleNamespace(
            id=assigned_user_id,
            organization_id=UUID(ORG_ID),
        )
    )

    def assign_lead_id(instance):
        instance.id = UUID(LEAD_ID)
        instance.created_at = NOW
        instance.updated_at = NOW

    mock_db.add.side_effect = assign_lead_id
    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={
                "name": "Assigned Lead",
                "assigned_to": str(assigned_user_id),
            },
        )

        assert response.status_code == 201
        assert response.json()["lead"]["assigned_to"] == str(assigned_user_id)
        mock_db.commit.assert_called_once()
    finally:
        teardown()


def test_create_lead_rejects_invalid_assigned_user_id():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={
                "name": "Assigned Lead",
                "assigned_to": "not-a-uuid",
            },
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Invalid assigned user ID"
        mock_db.add.assert_not_called()
        mock_db.commit.assert_not_called()
    finally:
        teardown()


def test_create_lead_rejects_user_from_another_organization():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = None
    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={
                "name": "Assigned Lead",
                "assigned_to": "04d10d2d-c299-4799-96ef-3f0026f4a3fa",
            },
        )

        assert response.status_code == 404
        assert response.json()["detail"] == (
            "Assigned user not found in this organization"
        )
        mock_db.add.assert_not_called()
        mock_db.commit.assert_not_called()
    finally:
        teardown()

def test_create_lead_rejects_invalid_organization_id():
    setup_admin()

    try:
        response = client.post(
            "/api/organizations/not-a-uuid/leads",
            json={"name": "Kumar"},
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Invalid organization ID"
    finally:
        teardown()


def test_admin_cannot_create_lead_for_another_organization():
    setup_admin()

    try:
        response = client.post(
            f"/api/organizations/{OTHER_ORG_ID}/leads",
            json={"name": "Kumar"},
        )

        assert response.status_code == 403
    finally:
        teardown()


def test_create_lead_rejects_invalid_status():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={
                "name": "Kumar",
                "status": "pending",
            },
        )

        assert response.status_code == 422
        mock_db.add.assert_not_called()
        mock_db.commit.assert_not_called()
    finally:
        teardown()


def test_member_cannot_manage_leads():
    app.dependency_overrides[get_current_user] = override_member

    try:
        response = client.get(base_url())

        assert response.status_code == 403
    finally:
        teardown()


# --------------------------------------------------
# LIST LEAD TESTS
# --------------------------------------------------


def test_list_leads_successfully():
    mock_db = MagicMock()

    count_result = MagicMock()
    count_result.scalar_one.return_value = 1

    leads_result = MagicMock()
    leads_result.scalars.return_value.all.return_value = [make_lead()]

    mock_db.execute.side_effect = [count_result, leads_result]
    setup_admin(mock_db)

    try:
        response = client.get(base_url())

        assert response.status_code == 200
        data = response.json()

        assert data["total"] == 1
        assert data["page"] == 1
        assert data["limit"] == 20
        assert data["total_pages"] == 1
        assert data["leads"][0]["name"] == "Kumar"
    finally:
        teardown()


def test_list_leads_with_search_and_status():
    mock_db = MagicMock()

    count_result = MagicMock()
    count_result.scalar_one.return_value = 1

    leads_result = MagicMock()
    leads_result.scalars.return_value.all.return_value = [make_lead()]

    mock_db.execute.side_effect = [count_result, leads_result]
    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={
                "search": "Kumar",
                "status": "new",
                "page": 1,
                "limit": 10,
            },
        )

        assert response.status_code == 200
        assert response.json()["total"] == 1
        assert response.json()["leads"][0]["status"] == "new"
        assert mock_db.execute.call_count == 2
    finally:
        teardown()
def test_list_leads_filters_by_assigned_user():
    mock_db = MagicMock()
    assigned_user_id = UUID("04d10d2d-c299-4799-96ef-3f0026f4a3fa")

    user_result = MagicMock()
    user_result.scalar_one_or_none.return_value = SimpleNamespace(
        id=assigned_user_id,
        organization_id=UUID(ORG_ID),
    )

    count_result = MagicMock()
    count_result.scalar_one.return_value = 1

    leads_result = MagicMock()
    leads_result.scalars.return_value.all.return_value = [
        make_lead(assigned_to=assigned_user_id)
    ]

    mock_db.execute.side_effect = [
        user_result,
        count_result,
        leads_result,
    ]
    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"assigned_to": str(assigned_user_id)},
        )

        assert response.status_code == 200
        data = response.json()

        assert data["total"] == 1
        assert data["leads"][0]["assigned_to"] == str(assigned_user_id)
        assert mock_db.execute.call_count == 3
    finally:
        teardown()

def test_list_leads_rejects_invalid_status():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            base_url(),
            params={"status": "pending"},
        )

        assert response.status_code == 422
        mock_db.execute.assert_not_called()
    finally:
        teardown()


def test_list_leads_rejects_invalid_pagination():
    setup_admin()

    try:
        response = client.get(base_url(), params={"page": 0})

        assert response.status_code == 422
    finally:
        teardown()


# --------------------------------------------------
# RETRIEVE LEAD TESTS
# --------------------------------------------------


def test_retrieve_lead_successfully():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = make_lead()
    setup_admin(mock_db)

    try:
        response = client.get(f"{base_url()}/{LEAD_ID}")

        assert response.status_code == 200
        assert response.json()["lead"]["name"] == "Kumar"
    finally:
        teardown()


def test_retrieve_lead_rejects_invalid_lead_id():
    setup_admin()

    try:
        response = client.get(f"{base_url()}/not-a-uuid")

        assert response.status_code == 400
        assert response.json()["detail"] == "Invalid lead ID"
    finally:
        teardown()


def test_retrieve_lead_returns_404_when_not_found():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = None
    setup_admin(mock_db)

    try:
        response = client.get(f"{base_url()}/{LEAD_ID}")

        assert response.status_code == 404
        assert response.json()["detail"] == "Lead not found"
    finally:
        teardown()


# --------------------------------------------------
# UPDATE LEAD TESTS
# --------------------------------------------------


def test_update_lead_successfully():
    lead = make_lead()
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = lead
    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{LEAD_ID}",
            json={
                "name": "Kumar Updated",
                "status": "contacted",
            },
        )

        assert response.status_code == 200
        data = response.json()["lead"]

        assert data["name"] == "Kumar Updated"
        assert data["status"] == "contacted"

        mock_db.commit.assert_called_once()
        mock_db.refresh.assert_called_once_with(lead)
    finally:
        teardown()
def test_update_lead_reassigns_to_another_user():
    lead = make_lead()
    assigned_user_id = UUID("04d10d2d-c299-4799-96ef-3f0026f4a3fa")

    mock_db = MagicMock()

    lead_result = MagicMock()
    lead_result.scalar_one_or_none.return_value = lead

    user_result = MagicMock()
    user_result.scalar_one_or_none.return_value = SimpleNamespace(
        id=assigned_user_id,
        organization_id=UUID(ORG_ID),
    )

    mock_db.execute.side_effect = [lead_result, user_result]
    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{LEAD_ID}",
            json={"assigned_to": str(assigned_user_id)},
        )

        assert response.status_code == 200
        assert response.json()["lead"]["assigned_to"] == str(assigned_user_id)
        assert lead.assigned_to == assigned_user_id
        mock_db.commit.assert_called_once()
    finally:
        teardown()


def test_update_lead_clears_assignment():
    assigned_user_id = UUID("04d10d2d-c299-4799-96ef-3f0026f4a3fa")
    lead = make_lead(assigned_to=assigned_user_id)

    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = lead
    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{LEAD_ID}",
            json={"assigned_to": None},
        )

        assert response.status_code == 200
        assert response.json()["lead"]["assigned_to"] is None
        assert lead.assigned_to is None
        mock_db.commit.assert_called_once()
    finally:
        teardown()

def test_update_lead_rejects_empty_name():
    lead = make_lead()
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = lead
    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{LEAD_ID}",
            json={"name": "   "},
        )

        assert response.status_code == 422
        mock_db.commit.assert_not_called()
    finally:
        teardown()


def test_update_lead_with_empty_body_does_not_commit():
    lead = make_lead()
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = lead
    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{LEAD_ID}",
            json={},
        )

        assert response.status_code == 200
        mock_db.commit.assert_not_called()
    finally:
        teardown()


def test_update_lead_rejects_invalid_status():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{LEAD_ID}",
            json={"status": "pending"},
        )

        assert response.status_code == 422
        mock_db.execute.assert_not_called()
        mock_db.commit.assert_not_called()
    finally:
        teardown()


@pytest.mark.parametrize(
    "current_status,new_status",
    [
        ("new", "contacted"),
        ("contacted", "qualified"),
        ("contacted", "converted"),
        ("qualified", "converted"),
        ("lost", "new"),
        ("lost", "contacted"),
    ],
)
def test_update_lead_allows_valid_status_transitions(
    current_status,
    new_status,
):
    lead = make_lead(lead_status=current_status)

    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = lead
    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{LEAD_ID}",
            json={"status": new_status},
        )

        assert response.status_code == 200
        assert response.json()["lead"]["status"] == new_status

        mock_db.commit.assert_called_once()
        mock_db.refresh.assert_called_once_with(lead)
    finally:
        teardown()


def test_update_lead_rejects_invalid_status_transition():
    lead = make_lead(lead_status="converted")

    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = lead
    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{LEAD_ID}",
            json={"status": "contacted"},
        )

        assert response.status_code == 422
        assert "Cannot change lead status" in response.json()["detail"]

        mock_db.commit.assert_not_called()
        mock_db.refresh.assert_not_called()
    finally:
        teardown()


def test_update_lead_allows_same_status():
    lead = make_lead(lead_status="new")

    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = lead
    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{LEAD_ID}",
            json={"status": "new"},
        )

        assert response.status_code == 200
        assert response.json()["lead"]["status"] == "new"
        mock_db.commit.assert_called_once()
    finally:
        teardown()


# --------------------------------------------------
# DELETE LEAD TESTS
# --------------------------------------------------


def test_delete_lead_successfully():
    lead = make_lead()
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = lead
    setup_admin(mock_db)

    try:
        response = client.delete(f"{base_url()}/{LEAD_ID}")

        assert response.status_code == 204
        mock_db.delete.assert_called_once_with(lead)
        mock_db.commit.assert_called_once()
    finally:
        teardown()


# --------------------------------------------------
# DATABASE FAILURE TESTS
# --------------------------------------------------


def test_create_lead_rolls_back_on_database_failure():
    mock_db = MagicMock()
    mock_db.commit.side_effect = Exception("database failure")
    setup_admin(mock_db)

    try:
        response = client.post(
            base_url(),
            json={"name": "Kumar"},
        )

        assert response.status_code == 500
        assert response.json()["detail"] == "Failed to create lead"
        mock_db.rollback.assert_called_once()
    finally:
        teardown()


def test_update_lead_rolls_back_on_database_failure():
    lead = make_lead()
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = lead
    mock_db.commit.side_effect = Exception("database failure")
    setup_admin(mock_db)

    try:
        response = client.patch(
            f"{base_url()}/{LEAD_ID}",
            json={"name": "Updated Kumar"},
        )

        assert response.status_code == 500
        assert response.json()["detail"] == "Failed to update lead"
        mock_db.rollback.assert_called_once()
    finally:
        teardown()


def test_delete_lead_rolls_back_on_database_failure():
    lead = make_lead()
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = lead
    mock_db.commit.side_effect = Exception("database failure")
    setup_admin(mock_db)

    try:
        response = client.delete(f"{base_url()}/{LEAD_ID}")

        assert response.status_code == 500
        assert response.json()["detail"] == "Failed to delete lead"
        mock_db.rollback.assert_called_once()
    finally:
        teardown()

# --------------------------------------------------
# LEAD ACTIVITY HISTORY TESTS
# --------------------------------------------------


def test_list_lead_activities_successfully():
    mock_db = MagicMock()
    lead = make_lead()

    activity = SimpleNamespace(
        id=UUID("33333333-3333-4333-8333-333333333333"),
        organization_id=UUID(ORG_ID),
        lead_id=UUID(LEAD_ID),
        user_id=UUID(ADMIN_ID),
        activity_type="created",
        description="Lead 'Kumar' was created",
        activity_metadata={"status": "new"},
        created_at=NOW,
    )

    lead_result = MagicMock()
    lead_result.scalar_one_or_none.return_value = lead

    count_result = MagicMock()
    count_result.scalar_one.return_value = 1

    activities_result = MagicMock()
    activities_result.scalars.return_value.all.return_value = [activity]

    mock_db.execute.side_effect = [
        lead_result,
        count_result,
        activities_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{LEAD_ID}/activities"
        )

        assert response.status_code == 200

        data = response.json()

        assert data["total"] == 1
        assert data["page"] == 1
        assert data["limit"] == 20
        assert data["total_pages"] == 1
        assert len(data["activities"]) == 1

        returned_activity = data["activities"][0]

        assert returned_activity["lead_id"] == LEAD_ID
        assert returned_activity["activity_type"] == "created"
        assert returned_activity["description"] == (
            "Lead 'Kumar' was created"
        )
        assert returned_activity["metadata"] == {"status": "new"}
        assert returned_activity["user_id"] == ADMIN_ID

    finally:
        teardown()


def test_list_lead_activities_rejects_invalid_lead_id():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/invalid-id/activities"
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "Invalid lead ID"
        mock_db.execute.assert_not_called()

    finally:
        teardown()


def test_list_lead_activities_rejects_missing_lead():
    mock_db = MagicMock()
    mock_db.execute.return_value.scalar_one_or_none.return_value = None

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{LEAD_ID}/activities"
        )

        assert response.status_code == 404
        assert response.json()["detail"] == "Lead not found"

    finally:
        teardown()


def test_list_lead_activities_rejects_other_organization():
    mock_db = MagicMock()
    setup_admin(mock_db)

    try:
        response = client.get(
            f"/api/organizations/{OTHER_ORG_ID}/leads/"
            f"{LEAD_ID}/activities"
        )

        assert response.status_code == 403
        assert response.json()["detail"] == (
            "Access denied to this organization"
        )
        mock_db.execute.assert_not_called()

    finally:
        teardown()


def test_list_lead_activities_supports_pagination():
    mock_db = MagicMock()

    lead_result = MagicMock()
    lead_result.scalar_one_or_none.return_value = make_lead()

    count_result = MagicMock()
    count_result.scalar_one.return_value = 45

    activities_result = MagicMock()
    activities_result.scalars.return_value.all.return_value = []

    mock_db.execute.side_effect = [
        lead_result,
        count_result,
        activities_result,
    ]

    setup_admin(mock_db)

    try:
        response = client.get(
            f"{base_url()}/{LEAD_ID}/activities?page=2&limit=10"
        )

        assert response.status_code == 200

        data = response.json()

        assert data["total"] == 45
        assert data["page"] == 2
        assert data["limit"] == 10
        assert data["total_pages"] == 5
        assert data["activities"] == []

    finally:
        teardown()
