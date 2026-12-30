
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.core.config import settings

from app.models.ai_action import AIAction
from app.models.ai_employee import AIEmployee
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.organization import Organization

from app.schemas.lead_qualification import (
    QualificationLeadProfile,
)

from app.services.action_selection import (
    select_qualification_action,
)

from app.services.action_persistence import (
    ActionDataIntegrityError,
    ActionResourceNotFoundError,
    ActionResourceStateError,
    persist_selected_action,
)


TEST_DATABASE_NAME = "madhu_action_test"

EXPECTED_REVISION = "e107108109aa"

CUSTOMER_CONTENT = "What is the Python course fee?"


# --------------------------------------------------
# ISOLATED DATABASE FIXTURES
# --------------------------------------------------


@pytest.fixture(scope="module")
def test_engine():

    if os.environ.get("MADHU_RUN_DB_TESTS") != "1":

        pytest.skip(
            "Set MADHU_RUN_DB_TESTS=1 "
            "to enable PostgreSQL integration tests"
        )

    development_url = make_url(
        settings.database_url
    )

    assert (
        development_url.get_backend_name()
        == "postgresql"
    )

    assert development_url.host in (
        "localhost",
        "127.0.0.1",
        "::1",
    )

    assert (
        development_url.database
        != TEST_DATABASE_NAME
    )

    test_url = development_url.set(
        database=TEST_DATABASE_NAME
    )

    engine = create_engine(
        test_url,
        pool_pre_ping=True,
    )

    try:

        with engine.connect() as connection:

            database = connection.execute(
                text("SELECT current_database()")
            ).scalar_one()

            assert database == TEST_DATABASE_NAME

            revision = connection.execute(
                text(
                    "SELECT version_num "
                    "FROM alembic_version"
                )
            ).scalar_one()

            assert revision == EXPECTED_REVISION

        yield engine

    finally:

        engine.dispose()


@pytest.fixture
def db(test_engine):

    connection = test_engine.connect()

    transaction = connection.begin()

    session = Session(
        bind=connection,
        autoflush=False,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )

    try:

        yield session

    finally:

        session.close()

        if transaction.is_active:

            transaction.rollback()

        connection.close()


# --------------------------------------------------
# TEST RESOURCE BUILDERS
# --------------------------------------------------


def create_organization(db):

    identifier = uuid4()

    organization = Organization(
        id=identifier,
        name="Action Integration Test",
        slug=f"action-test-{identifier.hex}",
    )

    db.add(organization)

    db.flush()

    return organization


def create_employee(
    db,
    organization,
    status="active",
):

    employee = AIEmployee(
        id=uuid4(),
        organization_id=organization.id,
        name="Test AI Employee",
        role="sales",
        language="en",
        status=status,
    )

    db.add(employee)

    db.flush()

    return employee


def create_conversation(
    db,
    organization,
    employee,
    status="active",
):

    conversation = Conversation(
        id=uuid4(),
        organization_id=organization.id,
        ai_employee_id=employee.id,
        status=status,
        channel="web",
    )

    db.add(conversation)

    db.flush()

    return conversation


def create_message(
    db,
    conversation,
    role="user",
    content=CUSTOMER_CONTENT,
    created_at=None,
):

    message = Message(
        id=uuid4(),
        conversation_id=conversation.id,
        role=role,
        content=content,
        created_at=(
            created_at
            if created_at is not None
            else datetime.now(timezone.utc)
        ),
    )

    db.add(message)

    db.flush()

    return message


@pytest.fixture
def resources(db):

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

    message = create_message(
        db,
        conversation,
    )

    return SimpleNamespace(
        organization=organization,
        employee=employee,
        conversation=conversation,
        message=message,
    )


@pytest.fixture
def other_resources(db):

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

    message = create_message(
        db,
        conversation,
    )

    return SimpleNamespace(
        organization=organization,
        employee=employee,
        conversation=conversation,
        message=message,
    )


def make_selected(resources, **overrides):

    values = {
        "organization_id": resources.organization.id,
        "ai_employee_id": resources.employee.id,
        "conversation_id": resources.conversation.id,
        "source_message_id": resources.message.id,
        "content": resources.message.content,
        "customer_message_count": 1,
    }

    values.update(overrides)

    return select_qualification_action(
        **values
    )


def count_actions(db, source_message_id):

    statement = (
        select(func.count(AIAction.id))
        .where(
            AIAction.source_message_id
            == source_message_id
        )
    )

    return db.execute(
        statement
    ).scalar_one()


# --------------------------------------------------
# SUCCESSFUL PERSISTENCE
# --------------------------------------------------


def test_persist_valid_action(
    db,
    resources,
):

    selected = make_selected(resources)

    response = persist_selected_action(
        db,
        selected,
    )

    assert response.organization_id == (
        resources.organization.id
    )

    assert response.ai_employee_id == (
        resources.employee.id
    )

    assert response.conversation_id == (
        resources.conversation.id
    )

    assert response.source_message_id == (
        resources.message.id
    )

    assert response.action_type == (
        "provide_information"
    )

    assert response.status == "completed"

    assert response.priority == "low"

    assert response.qualification_score == 17

    assert response.result.external_action_performed is False

    assert response.result.crm_updated is False

    assert count_actions(
        db,
        resources.message.id,
    ) == 1

    stored = db.get(
        AIAction,
        response.id,
    )

    assert stored is not None

    assert stored.result == (
        response.result.model_dump(mode="json")
    )


# --------------------------------------------------
# CROSS-TENANT RESOURCE VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "field",
    [
        "organization_id",
        "ai_employee_id",
        "conversation_id",
        "source_message_id",
    ],
)
def test_reject_cross_tenant_resource(
    db,
    resources,
    other_resources,
    field,
):

    other_identifiers = {
        "organization_id": (
            other_resources.organization.id
        ),
        "ai_employee_id": (
            other_resources.employee.id
        ),
        "conversation_id": (
            other_resources.conversation.id
        ),
        "source_message_id": (
            other_resources.message.id
        ),
    }

    selected = make_selected(
        resources,
        **{
            field: other_identifiers[field]
        },
    )

    with pytest.raises(
        ActionResourceNotFoundError
    ):

        persist_selected_action(
            db,
            selected,
        )

    assert count_actions(
        db,
        resources.message.id,
    ) == 0

    assert count_actions(
        db,
        other_resources.message.id,
    ) == 0


@pytest.mark.parametrize(
    "field",
    [
        "organization_id",
        "ai_employee_id",
        "conversation_id",
        "source_message_id",
    ],
)
def test_reject_nonexistent_resource(
    db,
    resources,
    field,
):

    selected = make_selected(
        resources,
        **{field: uuid4()},
    )

    with pytest.raises(
        ActionResourceNotFoundError
    ):

        persist_selected_action(
            db,
            selected,
        )

    assert count_actions(
        db,
        resources.message.id,
    ) == 0


def test_reject_wrong_employee_same_organization(
    db,
    resources,
):

    another_employee = create_employee(
        db,
        resources.organization,
    )

    selected = make_selected(
        resources,
        ai_employee_id=another_employee.id,
    )

    with pytest.raises(
        ActionResourceNotFoundError
    ):

        persist_selected_action(
            db,
            selected,
        )


def test_reject_wrong_conversation_same_employee(
    db,
    resources,
):

    another_conversation = create_conversation(
        db,
        resources.organization,
        resources.employee,
    )

    selected = make_selected(
        resources,
        conversation_id=another_conversation.id,
    )

    with pytest.raises(
        ActionResourceNotFoundError
    ):

        persist_selected_action(
            db,
            selected,
        )


def test_reject_message_from_another_conversation(
    db,
    resources,
):

    another_conversation = create_conversation(
        db,
        resources.organization,
        resources.employee,
    )

    another_message = create_message(
        db,
        another_conversation,
    )

    selected = make_selected(
        resources,
        source_message_id=another_message.id,
    )

    with pytest.raises(
        ActionResourceNotFoundError
    ):

        persist_selected_action(
            db,
            selected,
        )


# --------------------------------------------------
# RESOURCE STATE VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "role",
    ["assistant", "system"],
)
def test_reject_non_customer_message(
    db,
    resources,
    role,
):

    message = create_message(
        db,
        resources.conversation,
        role=role,
    )

    selected = make_selected(
        resources,
        source_message_id=message.id,
    )

    with pytest.raises(
        ActionResourceStateError,
        match="customer message",
    ):

        persist_selected_action(
            db,
            selected,
        )


@pytest.mark.parametrize(
    "status",
    ["draft", "paused"],
)
def test_reject_inactive_employee(
    db,
    resources,
    status,
):

    resources.employee.status = status

    db.flush()

    selected = make_selected(resources)

    with pytest.raises(
        ActionResourceStateError,
        match="employee must be active",
    ):

        persist_selected_action(
            db,
            selected,
        )


def test_reject_closed_conversation(
    db,
    resources,
):

    resources.conversation.status = "closed"

    db.flush()

    selected = make_selected(resources)

    with pytest.raises(
        ActionResourceStateError,
        match="Conversation must be active",
    ):

        persist_selected_action(
            db,
            selected,
        )


# --------------------------------------------------
# TRUSTED QUALIFICATION VALIDATION
# --------------------------------------------------


def test_reject_qualification_from_different_content(
    db,
    resources,
):

    selected = make_selected(
        resources,
        content=(
            "I want to speak to a human."
        ),
    )

    with pytest.raises(
        ActionDataIntegrityError,
        match="qualification mismatch",
    ):

        persist_selected_action(
            db,
            selected,
        )

    assert count_actions(
        db,
        resources.message.id,
    ) == 0


@pytest.mark.parametrize(
    "count",
    [2, 5, 10, 100],
)
def test_reject_incorrect_engagement_count(
    db,
    resources,
    count,
):

    selected = make_selected(
        resources,
        customer_message_count=count,
    )

    with pytest.raises(
        ActionDataIntegrityError,
        match="qualification mismatch",
    ):

        persist_selected_action(
            db,
            selected,
        )


def test_reject_unlinked_crm_profile(
    db,
    resources,
):

    selected = make_selected(
        resources,
        lead_profile=QualificationLeadProfile(
            email_available=True,
            phone_available=True,
        ),
    )

    with pytest.raises(
        ActionResourceStateError,
        match="Linked CRM profiles",
    ):

        persist_selected_action(
            db,
            selected,
        )


# --------------------------------------------------
# CHRONOLOGICAL MESSAGE COUNT
# --------------------------------------------------


def test_counts_previous_customer_messages(
    db,
    resources,
):

    create_message(
        db,
        resources.conversation,
        created_at=(
            resources.message.created_at
            - timedelta(seconds=1)
        ),
    )

    selected = make_selected(
        resources,
        customer_message_count=2,
    )

    response = persist_selected_action(
        db,
        selected,
    )

    assert response.qualification_score == 19


def test_excludes_assistant_and_system_messages(
    db,
    resources,
):

    for role in ("assistant", "system"):

        create_message(
            db,
            resources.conversation,
            role=role,
            created_at=(
                resources.message.created_at
                - timedelta(seconds=1)
            ),
        )

    selected = make_selected(resources)

    response = persist_selected_action(
        db,
        selected,
    )

    assert response.qualification_score == 17


def test_excludes_later_customer_messages(
    db,
    resources,
):

    create_message(
        db,
        resources.conversation,
        created_at=(
            resources.message.created_at
            + timedelta(seconds=1)
        ),
    )

    selected = make_selected(resources)

    response = persist_selected_action(
        db,
        selected,
    )

    assert response.qualification_score == 17


def test_excludes_other_conversation_messages(
    db,
    resources,
    other_resources,
):

    create_message(
        db,
        other_resources.conversation,
        created_at=(
            resources.message.created_at
            - timedelta(seconds=1)
        ),
    )

    selected = make_selected(resources)

    response = persist_selected_action(
        db,
        selected,
    )

    assert response.qualification_score == 17


# --------------------------------------------------
# TRANSACTION SAFETY
# --------------------------------------------------


def test_action_rollback(
    db,
    resources,
):

    selected = make_selected(resources)

    source_message_id = resources.message.id

    nested = db.begin_nested()

    response = persist_selected_action(
        db,
        selected,
    )

    assert count_actions(
        db,
        source_message_id,
    ) == 1

    nested.rollback()

    assert count_actions(
        db,
        source_message_id,
    ) == 0

    assert db.get(
        AIAction,
        response.id,
    ) is None


def test_repeated_action_reuses_existing_record(
    db,
    resources,
    monkeypatch,
):

    selected = make_selected(resources)

    first = persist_selected_action(
        db,
        selected,
    )

    def unexpected_execution(*args, **kwargs):

        pytest.fail(
            "Existing action handler must not execute again"
        )

    monkeypatch.setattr(
        "app.services.action_persistence."
        "execute_selected_action",
        unexpected_execution,
    )

    second = persist_selected_action(
        db,
        selected,
    )

    assert first == second

    assert first.id == second.id

    assert count_actions(
        db,
        resources.message.id,
    ) == 1


def test_workspace_import_consent_and_plan_isolation(db):
    from fastapi import HTTPException
    from app.api import workspace as api
    from app.models.lead import Lead

    owner = SimpleNamespace(organization_id=create_organization(db).id)
    other = SimpleNamespace(organization_id=create_organization(db).id)
    csv = "name,email\nDemo,demo@example.org"
    request = api.Import(text=csv, commit=False)
    assert api.import_leads(request, owner, db) == {"count": 1, "saved": False}
    scope = Lead.organization_id == owner.organization_id
    assert db.scalar(select(Lead).where(scope)) is None
    request.commit = True
    api.import_leads(request, owner, db)
    with pytest.raises(HTTPException) as duplicate:
        api.import_leads(request, owner, db)
    assert duplicate.value.status_code == 409
    lead = db.scalar(select(Lead).where(scope))
    assert lead.contact_permission == "unknown"

    plan = api.Plan(name="Demo", channel="email", segment="new",
                    scheduled_at=datetime.now(timezone.utc)+timedelta(days=1))
    api.create_plan(plan, owner, db)

    def current():
        return api.plans(1, 20, owner, db)["plans"][0]

    assert current()["eligible"] == 0
    assert api.plans(1, 20, other, db)["total"] == 0
    grant = api.Permission(channel="email", reference="test-evidence")
    with pytest.raises(HTTPException) as denied:
        api.permission(lead.id, grant, other, db)
    assert denied.value.status_code == 404
    with pytest.raises(HTTPException) as missing:
        api.permission(lead.id, api.Permission(channel="email"), owner, db)
    assert missing.value.status_code == 422
    api.permission(lead.id, grant, owner, db)
    assert current()["eligible"] == 1
    api.permission(lead.id, api.Permission(channel="blocked"), owner, db)
    assert current()["eligible"] == 0
    with pytest.raises(HTTPException) as blocked:
        api.permission(lead.id, grant, owner, db)
    assert blocked.value.status_code == 409
    with pytest.raises(HTTPException) as foreign:
        api.cancel(current()["id"], other, db)
    assert foreign.value.status_code == 404
    api.cancel(current()["id"], owner, db)
    assert current()["cancelled"]
