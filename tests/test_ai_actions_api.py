
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4
from datetime import datetime, timezone

import pytest

from fastapi.testclient import TestClient

from app.main import app

from app.api import ai_actions as api

from app.core.security import get_current_user

from app.db.session import get_db

from app.schemas.ai_action import (
    AIActionResponse,
    AIActionExecutionResult,
    AIActionPagination,
    AIActionListResponse,
)

from app.services.action_persistence import (
    ActionResourceNotFoundError,
    ActionDataIntegrityError,
)

from app.services.action_retrieval import (
    ActionRetrievalError,
)


# --------------------------------------------------
# TEST FIXTURES
# --------------------------------------------------


@pytest.fixture
def context():

    return SimpleNamespace(
        organization_id=uuid4(),
        employee_id=uuid4(),
        conversation_id=uuid4(),
        action_id=uuid4(),
        message_id=uuid4(),
    )


@pytest.fixture
def db():

    return MagicMock()


@pytest.fixture
def admin(context):

    return SimpleNamespace(
        id=uuid4(),
        organization_id=context.organization_id,
        role="admin",
    )


@pytest.fixture
def client(db, admin):

    previous_overrides = dict(
        app.dependency_overrides
    )

    app.dependency_overrides[get_db] = (
        lambda: db
    )

    app.dependency_overrides[get_current_user] = (
        lambda: admin
    )

    try:

        with TestClient(app) as test_client:

            yield test_client

    finally:

        app.dependency_overrides.clear()

        app.dependency_overrides.update(
            previous_overrides
        )


@pytest.fixture
def url(context):

    return (
        f"/api/organizations/"
        f"{context.organization_id}"
        f"/ai-employees/"
        f"{context.employee_id}/actions"
    )


@pytest.fixture
def action_response(context):

    now = datetime.now(timezone.utc)

    return AIActionResponse(
        id=context.action_id,
        organization_id=context.organization_id,
        ai_employee_id=context.employee_id,
        conversation_id=context.conversation_id,
        source_message_id=context.message_id,
        source="conversation_qualification",
        action_type="provide_information",
        priority="low",
        status="completed",
        qualification_score=17,
        result=AIActionExecutionResult(
            action_type="provide_information",
            priority="low",
            status="completed",
            outcome="information_recommended",
            reason_code="information_required",
            message=(
                "Information recommendation recorded. "
                "No external communication was performed."
            ),
            requires_human=False,
            external_action_performed=False,
            crm_updated=False,
        ),
        created_at=now,
        updated_at=now,
        completed_at=now,
    )


@pytest.fixture
def list_response(action_response):

    return AIActionListResponse(
        items=[action_response],
        pagination=AIActionPagination(
            total=1,
            page=1,
            limit=20,
            total_pages=1,
            has_next=False,
            has_previous=False,
        ),
    )


@pytest.fixture
def list_mock(monkeypatch, list_response):

    service = MagicMock(
        return_value=list_response
    )

    monkeypatch.setattr(
        api,
        "list_ai_actions",
        service,
    )

    return service


@pytest.fixture
def detail_mock(monkeypatch, action_response):

    service = MagicMock(
        return_value=action_response
    )

    monkeypatch.setattr(
        api,
        "get_ai_action",
        service,
    )

    return service


# --------------------------------------------------
# SUCCESSFUL RETRIEVAL
# --------------------------------------------------


def test_list_actions_success(
    client,
    url,
    db,
    context,
    list_mock,
    list_response,
):

    response = client.get(url)

    assert response.status_code == 200

    assert response.json() == (
        list_response.model_dump(mode="json")
    )

    list_mock.assert_called_once_with(
        db,
        organization_id=context.organization_id,
        employee_id=context.employee_id,
        page=1,
        limit=20,
        status=None,
        action_type=None,
        priority=None,
        conversation_id=None,
        sort_order="newest",
    )

    db.commit.assert_not_called()

    db.add.assert_not_called()


def test_retrieve_action_success(
    client,
    url,
    db,
    context,
    detail_mock,
    action_response,
):

    response = client.get(
        f"{url}/{context.action_id}"
    )

    assert response.status_code == 200

    assert response.json() == (
        action_response.model_dump(mode="json")
    )

    detail_mock.assert_called_once_with(
        db,
        organization_id=context.organization_id,
        employee_id=context.employee_id,
        action_id=context.action_id,
    )

    db.commit.assert_not_called()

    db.add.assert_not_called()


def test_empty_action_list(
    client,
    url,
    list_mock,
):

    list_mock.return_value = AIActionListResponse(
        items=[],
        pagination=AIActionPagination(
            total=0,
            page=1,
            limit=20,
            total_pages=0,
            has_next=False,
            has_previous=False,
        ),
    )

    response = client.get(url)

    assert response.status_code == 200

    assert response.json()["items"] == []

    assert (
        response.json()["pagination"]["total"]
        == 0
    )


# --------------------------------------------------
# FILTER FORWARDING
# --------------------------------------------------


@pytest.mark.parametrize(
    "parameter,value,service_parameter",
    [
        ("page", 2, "page"),
        ("limit", 50, "limit"),
        ("status", "pending", "status"),
        ("status", "completed", "status"),
        ("status", "deferred", "status"),
        ("status", "blocked", "status"),
        ("status", "failed", "status"),
        (
            "action_type",
            "provide_information",
            "action_type",
        ),
        (
            "action_type",
            "clarify_requirements",
            "action_type",
        ),
        (
            "action_type",
            "nurture_lead",
            "action_type",
        ),
        (
            "action_type",
            "schedule_follow_up",
            "action_type",
        ),
        (
            "action_type",
            "prioritize_admission",
            "action_type",
        ),
        (
            "action_type",
            "recommend_human_assistance",
            "action_type",
        ),
        (
            "action_type",
            "no_sales_follow_up",
            "action_type",
        ),
        ("priority", "low", "priority"),
        ("priority", "medium", "priority"),
        ("priority", "high", "priority"),
        ("priority", "urgent", "priority"),
        ("sort_order", "newest", "sort_order"),
        ("sort_order", "oldest", "sort_order"),
    ],
)
def test_valid_filter_forwarding(
    client,
    url,
    list_mock,
    parameter,
    value,
    service_parameter,
):

    response = client.get(
        url,
        params={parameter: value},
    )

    assert response.status_code == 200

    list_mock.assert_called_once()

    assert (
        list_mock.call_args.kwargs[
            service_parameter
        ] == value
    )


def test_conversation_filter(
    client,
    url,
    context,
    list_mock,
):

    response = client.get(
        url,
        params={
            "conversation_id": str(
                context.conversation_id
            ),
        },
    )

    assert response.status_code == 200

    assert (
        list_mock.call_args.kwargs[
            "conversation_id"
        ] == context.conversation_id
    )


def test_combined_filters(
    client,
    url,
    context,
    list_mock,
):

    response = client.get(
        url,
        params={
            "page": 2,
            "limit": 10,
            "status": "completed",
            "action_type": "provide_information",
            "priority": "low",
            "conversation_id": str(
                context.conversation_id
            ),
            "sort_order": "oldest",
        },
    )

    assert response.status_code == 200

    arguments = list_mock.call_args.kwargs

    assert arguments["page"] == 2

    assert arguments["limit"] == 10

    assert arguments["status"] == "completed"

    assert (
        arguments["action_type"]
        == "provide_information"
    )

    assert arguments["priority"] == "low"

    assert (
        arguments["conversation_id"]
        == context.conversation_id
    )

    assert arguments["sort_order"] == "oldest"


# --------------------------------------------------
# INVALID QUERY PARAMETERS
# --------------------------------------------------


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("page", 0),
        ("page", -1),
        ("page", 100001),
        ("page", "invalid"),
        ("page", "1.5"),
        ("limit", 0),
        ("limit", -1),
        ("limit", 101),
        ("limit", "invalid"),
        ("limit", "1.5"),
        ("status", "processing"),
        ("status", "invalid"),
        ("status", ""),
        ("action_type", "invalid"),
        ("action_type", ""),
        ("priority", "invalid"),
        ("priority", ""),
        ("sort_order", "invalid"),
        ("sort_order", ""),
    ],
)
def test_invalid_query_parameters(
    client,
    url,
    list_mock,
    parameter,
    value,
):

    response = client.get(
        url,
        params={parameter: value},
    )

    assert response.status_code == 422

    list_mock.assert_not_called()


# --------------------------------------------------
# UUID VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "invalid_id",
    [
        "invalid",
        "123",
        str(UUID(int=0)),
    ],
)
def test_invalid_organization_id(
    client,
    context,
    list_mock,
    invalid_id,
):

    url = (
        f"/api/organizations/{invalid_id}"
        f"/ai-employees/"
        f"{context.employee_id}/actions"
    )

    response = client.get(url)

    assert response.status_code == 400

    assert (
        response.json()["detail"]
        == "Invalid organization ID"
    )

    list_mock.assert_not_called()


@pytest.mark.parametrize(
    "invalid_id",
    [
        "invalid",
        "123",
        str(UUID(int=0)),
    ],
)
def test_invalid_employee_id(
    client,
    context,
    list_mock,
    invalid_id,
):

    url = (
        f"/api/organizations/"
        f"{context.organization_id}"
        f"/ai-employees/{invalid_id}/actions"
    )

    response = client.get(url)

    assert response.status_code == 400

    assert (
        response.json()["detail"]
        == "Invalid AI employee ID"
    )

    list_mock.assert_not_called()


@pytest.mark.parametrize(
    "invalid_id",
    [
        "invalid",
        "123",
        str(UUID(int=0)),
    ],
)
def test_invalid_action_id(
    client,
    url,
    detail_mock,
    invalid_id,
):

    response = client.get(
        f"{url}/{invalid_id}"
    )

    assert response.status_code == 400

    assert (
        response.json()["detail"]
        == "Invalid action ID"
    )

    detail_mock.assert_not_called()


@pytest.mark.parametrize(
    "invalid_id",
    [
        "invalid",
        "123",
        str(UUID(int=0)),
        "",
    ],
)
def test_invalid_conversation_id(
    client,
    url,
    list_mock,
    invalid_id,
):

    response = client.get(
        url,
        params={
            "conversation_id": invalid_id,
        },
    )

    assert response.status_code == 400

    assert (
        response.json()["detail"]
        == "Invalid conversation ID"
    )

    list_mock.assert_not_called()


# --------------------------------------------------
# AUTHENTICATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "endpoint",
    ["list", "detail"],
)
def test_missing_authentication(
    client,
    url,
    context,
    list_mock,
    detail_mock,
    endpoint,
):

    app.dependency_overrides.pop(
        get_current_user,
        None,
    )

    target = (
        url
        if endpoint == "list"
        else f"{url}/{context.action_id}"
    )

    response = client.get(target)

    assert response.status_code in (401, 403)

    list_mock.assert_not_called()

    detail_mock.assert_not_called()


@pytest.mark.parametrize(
    "endpoint",
    ["list", "detail"],
)
def test_invalid_access_token(
    client,
    url,
    context,
    list_mock,
    detail_mock,
    endpoint,
):

    app.dependency_overrides.pop(
        get_current_user,
        None,
    )

    target = (
        url
        if endpoint == "list"
        else f"{url}/{context.action_id}"
    )

    response = client.get(
        target,
        headers={
            "Authorization": "Bearer invalid-token"
        },
    )

    assert response.status_code == 401

    list_mock.assert_not_called()

    detail_mock.assert_not_called()


# --------------------------------------------------
# ADMIN AUTHORIZATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "role",
    ["member", "viewer", "user", "sales", ""],
)
@pytest.mark.parametrize(
    "endpoint",
    ["list", "detail"],
)
def test_non_admin_rejected(
    client,
    url,
    context,
    admin,
    list_mock,
    detail_mock,
    role,
    endpoint,
):

    admin.role = role

    target = (
        url
        if endpoint == "list"
        else f"{url}/{context.action_id}"
    )

    response = client.get(target)

    assert response.status_code == 403

    assert (
        response.json()["detail"]
        == "Admin access required"
    )

    list_mock.assert_not_called()

    detail_mock.assert_not_called()


# --------------------------------------------------
# TENANT AUTHORIZATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "endpoint",
    ["list", "detail"],
)
def test_cross_tenant_access_rejected(
    client,
    context,
    list_mock,
    detail_mock,
    endpoint,
):

    target = (
        f"/api/organizations/{uuid4()}"
        f"/ai-employees/"
        f"{context.employee_id}/actions"
    )

    if endpoint == "detail":

        target += f"/{context.action_id}"

    response = client.get(target)

    assert response.status_code == 403

    assert (
        response.json()["detail"]
        == "Access denied for this organization"
    )

    list_mock.assert_not_called()

    detail_mock.assert_not_called()


@pytest.mark.parametrize(
    "organization_id",
    [None, "", "invalid"],
)
def test_invalid_user_organization(
    client,
    url,
    admin,
    list_mock,
    organization_id,
):

    admin.organization_id = organization_id

    response = client.get(url)

    assert response.status_code == 403

    list_mock.assert_not_called()


# --------------------------------------------------
# SERVICE ERROR HANDLING
# --------------------------------------------------


@pytest.mark.parametrize(
    "endpoint",
    ["list", "detail"],
)
@pytest.mark.parametrize(
    "error_class,message,expected_status,detail",
    [
        (
            ActionResourceNotFoundError,
            "AI employee not found",
            404,
            "AI employee not found",
        ),
        (
            ActionResourceNotFoundError,
            "AI action not found",
            404,
            "AI action not found",
        ),
        (
            ActionResourceNotFoundError,
            "Conversation not found",
            404,
            "Conversation not found",
        ),
        (
            ActionRetrievalError,
            "Invalid retrieval request",
            400,
            "Invalid retrieval request",
        ),
        (
            ActionDataIntegrityError,
            "Private stored action information",
            500,
            "Unable to retrieve AI actions",
        ),
        (
            RuntimeError,
            "Private database information",
            500,
            "Unable to retrieve AI actions",
        ),
    ],
)
def test_service_error_mapping(
    client,
    url,
    context,
    list_mock,
    detail_mock,
    endpoint,
    error_class,
    message,
    expected_status,
    detail,
):

    if endpoint == "list":

        target = url

        service = list_mock

    else:

        target = f"{url}/{context.action_id}"

        service = detail_mock

    service.side_effect = error_class(message)

    response = client.get(target)

    assert response.status_code == expected_status

    assert response.json()["detail"] == detail

    service.assert_called_once()


# --------------------------------------------------
# READ-ONLY API
# --------------------------------------------------


@pytest.mark.parametrize(
    "method",
    ["POST", "PUT", "PATCH", "DELETE"],
)
@pytest.mark.parametrize(
    "endpoint",
    ["list", "detail"],
)
def test_write_methods_not_allowed(
    client,
    url,
    context,
    list_mock,
    detail_mock,
    method,
    endpoint,
):

    target = (
        url
        if endpoint == "list"
        else f"{url}/{context.action_id}"
    )

    response = client.request(
        method,
        target,
    )

    assert response.status_code == 405

    list_mock.assert_not_called()

    detail_mock.assert_not_called()
