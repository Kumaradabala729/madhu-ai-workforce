
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest

from sqlalchemy import func, select, event, text
from sqlalchemy.exc import IntegrityError

from app.models.ai_action import AIAction

from app.services.action_selection import (
    select_qualification_action,
)

from app.services.action_persistence import (
    ActionResourceNotFoundError,
    persist_selected_action,
)

from app.services.action_retrieval import (
    ActionRetrievalError,
    list_ai_actions,
    get_ai_action,
)

from test_action_persistence import (
    test_engine,
    db,
    create_organization,
    create_employee,
    create_conversation,
    create_message,
)


# --------------------------------------------------
# TEST RESOURCE BUILDERS
# --------------------------------------------------


def create_action(
    db,
    organization,
    employee,
    content,
    conversation=None,
):

    if conversation is None:

        conversation = create_conversation(
            db,
            organization,
            employee,
        )

    message = create_message(
        db,
        conversation,
        content=content,
    )

    selected = select_qualification_action(
        organization_id=organization.id,
        ai_employee_id=employee.id,
        conversation_id=conversation.id,
        source_message_id=message.id,
        content=content,
        customer_message_count=1,
    )

    action = persist_selected_action(
        db,
        selected,
    )

    return SimpleNamespace(
        organization=organization,
        employee=employee,
        conversation=conversation,
        message=message,
        action=action,
    )


@pytest.fixture
def dataset(db):

    organization = create_organization(db)

    employee = create_employee(
        db,
        organization,
    )

    contents = [
        "What is the Python course fee?",
        "Hello",
        "I want to speak to a human agent",
        "I want to attend a demo class",
        "I am ready to join today",
    ]

    records = [
        create_action(
            db,
            organization,
            employee,
            content,
        )
        for content in contents
    ]

    other_employee = create_employee(
        db,
        organization,
    )

    other_employee_record = create_action(
        db,
        organization,
        other_employee,
        "What is the Python course fee?",
    )

    other_organization = create_organization(db)

    foreign_employee = create_employee(
        db,
        other_organization,
    )

    foreign_record = create_action(
        db,
        other_organization,
        foreign_employee,
        "What is the Python course fee?",
    )

    now = datetime.now(timezone.utc)

    for index, record in enumerate(records):

        stored = db.get(
            AIAction,
            record.action.id,
        )

        timestamp = now + timedelta(
            seconds=index
        )

        stored.created_at = timestamp

        stored.updated_at = timestamp

        stored.completed_at = timestamp

    db.flush()

    return SimpleNamespace(
        organization=organization,
        employee=employee,
        records=records,
        other_employee=other_employee,
        other_employee_record=other_employee_record,
        other_organization=other_organization,
        foreign_employee=foreign_employee,
        foreign_record=foreign_record,
    )


def retrieve_list(db, dataset, **overrides):

    arguments = {
        "organization_id": dataset.organization.id,
        "employee_id": dataset.employee.id,
    }

    arguments.update(overrides)

    return list_ai_actions(
        db,
        **arguments,
    )


def retrieve_detail(
    db,
    dataset,
    action_id,
    **overrides,
):

    arguments = {
        "organization_id": dataset.organization.id,
        "employee_id": dataset.employee.id,
        "action_id": action_id,
    }

    arguments.update(overrides)

    return get_ai_action(
        db,
        **arguments,
    )


def action_ids(response):

    return [
        item.id
        for item in response.items
    ]


def expected_ids(dataset):

    return {
        record.action.id
        for record in dataset.records
    }


# --------------------------------------------------
# BASIC RETRIEVAL
# --------------------------------------------------


def test_list_returns_only_employee_actions(
    db,
    dataset,
):

    response = retrieve_list(
        db,
        dataset,
    )

    assert response.pagination.total == 5

    assert len(response.items) == 5

    assert set(action_ids(response)) == (
        expected_ids(dataset)
    )

    assert all(
        item.organization_id
        == dataset.organization.id
        for item in response.items
    )

    assert all(
        item.ai_employee_id
        == dataset.employee.id
        for item in response.items
    )


def test_retrieve_single_action(
    db,
    dataset,
):

    expected = dataset.records[0].action

    response = retrieve_detail(
        db,
        dataset,
        expected.id,
    )

    assert response.id == expected.id

    assert (
        response.action_type
        == expected.action_type
    )

    assert response.result == expected.result

    assert (
        response.qualification_score
        == expected.qualification_score
    )


def test_empty_employee_action_list(
    db,
    dataset,
):

    employee = create_employee(
        db,
        dataset.organization,
    )

    response = retrieve_list(
        db,
        dataset,
        employee_id=employee.id,
    )

    assert response.items == []

    assert response.pagination.total == 0

    assert response.pagination.total_pages == 0

    assert response.pagination.has_next is False

    assert (
        response.pagination.has_previous
        is False
    )


# --------------------------------------------------
# TENANT ISOLATION
# --------------------------------------------------


def test_foreign_employee_list_rejected(
    db,
    dataset,
):

    with pytest.raises(
        ActionResourceNotFoundError,
        match="AI employee not found",
    ):

        retrieve_list(
            db,
            dataset,
            employee_id=(
                dataset.foreign_employee.id
            ),
        )


def test_foreign_organization_list_rejected(
    db,
    dataset,
):

    with pytest.raises(
        ActionResourceNotFoundError,
        match="AI employee not found",
    ):

        retrieve_list(
            db,
            dataset,
            organization_id=(
                dataset.other_organization.id
            ),
        )


def test_foreign_action_detail_rejected(
    db,
    dataset,
):

    with pytest.raises(
        ActionResourceNotFoundError,
        match="AI action not found",
    ):

        retrieve_detail(
            db,
            dataset,
            dataset.foreign_record.action.id,
        )


def test_other_employee_action_detail_rejected(
    db,
    dataset,
):

    with pytest.raises(
        ActionResourceNotFoundError,
        match="AI action not found",
    ):

        retrieve_detail(
            db,
            dataset,
            dataset.other_employee_record.action.id,
        )


def test_other_employee_list_isolated(
    db,
    dataset,
):

    response = retrieve_list(
        db,
        dataset,
        employee_id=dataset.other_employee.id,
    )

    assert response.pagination.total == 1

    assert action_ids(response) == [
        dataset.other_employee_record.action.id
    ]


def test_foreign_organization_list_isolated(
    db,
    dataset,
):

    response = retrieve_list(
        db,
        dataset,
        organization_id=(
            dataset.other_organization.id
        ),
        employee_id=dataset.foreign_employee.id,
    )

    assert response.pagination.total == 1

    assert action_ids(response) == [
        dataset.foreign_record.action.id
    ]


def test_missing_employee_rejected(
    db,
    dataset,
):

    with pytest.raises(
        ActionResourceNotFoundError,
        match="AI employee not found",
    ):

        retrieve_list(
            db,
            dataset,
            employee_id=uuid4(),
        )


def test_missing_action_rejected(
    db,
    dataset,
):

    with pytest.raises(
        ActionResourceNotFoundError,
        match="AI action not found",
    ):

        retrieve_detail(
            db,
            dataset,
            uuid4(),
        )


# --------------------------------------------------
# CONVERSATION FILTERING
# --------------------------------------------------


def test_conversation_filter(
    db,
    dataset,
):

    record = dataset.records[0]

    response = retrieve_list(
        db,
        dataset,
        conversation_id=record.conversation.id,
    )

    assert response.pagination.total == 1

    assert action_ids(response) == [
        record.action.id
    ]


@pytest.mark.parametrize(
    "resource",
    [
        "foreign_record",
        "other_employee_record",
    ],
)
def test_inaccessible_conversation_rejected(
    db,
    dataset,
    resource,
):

    record = getattr(dataset, resource)

    with pytest.raises(
        ActionResourceNotFoundError,
        match="Conversation not found",
    ):

        retrieve_list(
            db,
            dataset,
            conversation_id=(
                record.conversation.id
            ),
        )


def test_missing_conversation_rejected(
    db,
    dataset,
):

    with pytest.raises(
        ActionResourceNotFoundError,
        match="Conversation not found",
    ):

        retrieve_list(
            db,
            dataset,
            conversation_id=uuid4(),
        )


def test_empty_conversation(
    db,
    dataset,
):

    conversation = create_conversation(
        db,
        dataset.organization,
        dataset.employee,
    )

    response = retrieve_list(
        db,
        dataset,
        conversation_id=conversation.id,
    )

    assert response.items == []

    assert response.pagination.total == 0


# --------------------------------------------------
# STATUS FILTERS
# --------------------------------------------------


@pytest.mark.parametrize(
    "status",
    [
        "pending",
        "completed",
        "deferred",
        "blocked",
        "failed",
    ],
)
def test_status_filter(
    db,
    dataset,
    status,
):

    response = retrieve_list(
        db,
        dataset,
        status=status,
    )

    expected = {
        record.action.id
        for record in dataset.records
        if record.action.status == status
    }

    assert set(action_ids(response)) == expected

    assert (
        response.pagination.total
        == len(expected)
    )

    assert all(
        item.status == status
        for item in response.items
    )


# --------------------------------------------------
# ACTION TYPE FILTERS
# --------------------------------------------------


@pytest.mark.parametrize(
    "action_type",
    [
        "provide_information",
        "clarify_requirements",
        "nurture_lead",
        "schedule_follow_up",
        "prioritize_admission",
        "recommend_human_assistance",
        "no_sales_follow_up",
    ],
)
def test_action_type_filter(
    db,
    dataset,
    action_type,
):

    response = retrieve_list(
        db,
        dataset,
        action_type=action_type,
    )

    expected = {
        record.action.id
        for record in dataset.records
        if record.action.action_type == action_type
    }

    assert set(action_ids(response)) == expected

    assert (
        response.pagination.total
        == len(expected)
    )


# --------------------------------------------------
# PRIORITY FILTERS
# --------------------------------------------------


@pytest.mark.parametrize(
    "priority",
    [
        "low",
        "medium",
        "high",
        "urgent",
    ],
)
def test_priority_filter(
    db,
    dataset,
    priority,
):

    response = retrieve_list(
        db,
        dataset,
        priority=priority,
    )

    expected = {
        record.action.id
        for record in dataset.records
        if record.action.priority == priority
    }

    assert set(action_ids(response)) == expected

    assert (
        response.pagination.total
        == len(expected)
    )


def test_combined_filters(
    db,
    dataset,
):

    record = dataset.records[0]

    response = retrieve_list(
        db,
        dataset,
        status=record.action.status,
        action_type=record.action.action_type,
        priority=record.action.priority,
        conversation_id=record.conversation.id,
    )

    assert action_ids(response) == [
        record.action.id
    ]

    assert response.pagination.total == 1


# --------------------------------------------------
# SORTING
# --------------------------------------------------


@pytest.mark.parametrize(
    "sort_order",
    ["newest", "oldest"],
)
def test_timestamp_sorting(
    db,
    dataset,
    sort_order,
):

    response = retrieve_list(
        db,
        dataset,
        sort_order=sort_order,
    )

    expected = [
        record.action.id
        for record in dataset.records
    ]

    if sort_order == "newest":

        expected.reverse()

    assert action_ids(response) == expected


@pytest.mark.parametrize(
    "sort_order",
    ["newest", "oldest"],
)
def test_uuid_tiebreaker(
    db,
    dataset,
    sort_order,
):

    now = datetime.now(timezone.utc)

    for record in dataset.records:

        stored = db.get(
            AIAction,
            record.action.id,
        )

        stored.created_at = now

        stored.updated_at = now

        stored.completed_at = now

    db.flush()

    response = retrieve_list(
        db,
        dataset,
        sort_order=sort_order,
    )

    expected = sorted(
        expected_ids(dataset),
        key=lambda value: value.int,
        reverse=sort_order == "newest",
    )

    assert action_ids(response) == expected


# --------------------------------------------------
# PAGINATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "page,expected_count,has_next,has_previous",
    [
        (1, 2, True, False),
        (2, 2, True, True),
        (3, 1, False, True),
        (4, 0, False, True),
        (100000, 0, False, True),
    ],
)
def test_pagination_metadata(
    db,
    dataset,
    page,
    expected_count,
    has_next,
    has_previous,
):

    response = retrieve_list(
        db,
        dataset,
        page=page,
        limit=2,
    )

    metadata = response.pagination

    assert len(response.items) == expected_count

    assert metadata.total == 5

    assert metadata.page == page

    assert metadata.limit == 2

    assert metadata.total_pages == 3

    assert metadata.has_next is has_next

    assert (
        metadata.has_previous
        is has_previous
    )


def test_pages_have_no_duplicates(
    db,
    dataset,
):

    identifiers = []

    for page in (1, 2, 3):

        response = retrieve_list(
            db,
            dataset,
            page=page,
            limit=2,
        )

        identifiers.extend(
            action_ids(response)
        )

    assert len(identifiers) == 5

    assert len(set(identifiers)) == 5

    assert set(identifiers) == (
        expected_ids(dataset)
    )


def test_filtered_empty_page_preserves_total(
    db,
    dataset,
):

    record = dataset.records[0]

    response = retrieve_list(
        db,
        dataset,
        conversation_id=record.conversation.id,
        page=2,
        limit=1,
    )

    assert response.items == []

    assert response.pagination.total == 1

    assert response.pagination.total_pages == 1


# --------------------------------------------------
# HISTORICAL RETRIEVAL
# --------------------------------------------------


@pytest.mark.parametrize(
    "employee_status",
    ["paused", "draft"],
)
def test_inactive_employee_history(
    db,
    dataset,
    employee_status,
):

    dataset.employee.status = employee_status

    db.flush()

    response = retrieve_list(
        db,
        dataset,
    )

    assert response.pagination.total == 5

    detail = retrieve_detail(
        db,
        dataset,
        dataset.records[0].action.id,
    )

    assert detail.id == (
        dataset.records[0].action.id
    )


def test_closed_conversation_history(
    db,
    dataset,
):

    record = dataset.records[0]

    record.conversation.status = "closed"

    db.flush()

    response = retrieve_list(
        db,
        dataset,
        conversation_id=record.conversation.id,
    )

    assert action_ids(response) == [
        record.action.id
    ]

    detail = retrieve_detail(
        db,
        dataset,
        record.action.id,
    )

    assert detail.id == record.action.id


# --------------------------------------------------
# INCONSISTENT OWNERSHIP PROTECTION
# --------------------------------------------------


def test_conversation_cannot_change_tenant_independently(db, dataset):
    record = dataset.records[0]
    with pytest.raises(IntegrityError) as error:
        with db.begin_nested():
            record.conversation.organization_id = dataset.other_organization.id
            db.flush()
    assert error.value.orig.diag.constraint_name == "fk_conversation_employee_scope"
    assert record.conversation.organization_id == dataset.organization.id


@pytest.mark.parametrize(
    "corruption",
    [
        "action_organization",
        "action_employee",
        "action_conversation",
        "conversation_organization",
        "conversation_employee",
        "message_conversation",
        "message_role",
    ],
)
def test_inconsistent_action_hidden(
    db,
    dataset,
    corruption,
):

    record = dataset.records[0]

    stored = db.get(
        AIAction,
        record.action.id,
    )

    if corruption == "action_organization":

        stored.organization_id = (
            dataset.other_organization.id
        )

    elif corruption == "action_employee":

        stored.ai_employee_id = (
            dataset.other_employee.id
        )

    elif corruption == "action_conversation":

        stored.conversation_id = (
            dataset.records[1].conversation.id
        )

    elif corruption == "conversation_organization":

        # The composite FK now prevents this write. Exercise the independent
        # read guard against a legacy inconsistency in a transaction-local
        # copy, without altering constraints or other sessions' rows.
        db.execute(
            text(
                "CREATE TEMP TABLE conversations ON COMMIT DROP AS "
                "SELECT * FROM public.conversations WHERE id = ANY(:ids)"
            ),
            {"ids": [row.conversation.id for row in dataset.records]},
        )
        changed = db.execute(
            text(
                "UPDATE pg_temp.conversations SET organization_id = :org "
                "WHERE id = :id RETURNING ai_employee_id"
            ),
            {"org": dataset.other_organization.id, "id": record.conversation.id},
        )
        assert changed.scalar_one() == dataset.employee.id

    elif corruption == "conversation_employee":

        record.conversation.ai_employee_id = (
            dataset.other_employee.id
        )

    elif corruption == "message_conversation":

        record.message.conversation_id = (
            dataset.records[1].conversation.id
        )

    elif corruption == "message_role":

        record.message.role = "assistant"

    # Preserve timestamp integrity when modifying
    # the action record inside the test transaction.

    if corruption in (
        "action_organization",
        "action_employee",
        "action_conversation",
    ):

        stored.updated_at = max(
            datetime.now(timezone.utc),
            stored.created_at,
            stored.completed_at,
            stored.updated_at,
        ) + timedelta(microseconds=1)

    db.flush()

    response = retrieve_list(
        db,
        dataset,
    )

    assert record.action.id not in (
        action_ids(response)
    )

    assert response.pagination.total == 4

    with pytest.raises(
        ActionResourceNotFoundError,
        match="AI action not found",
    ):

        retrieve_detail(
            db,
            dataset,
            record.action.id,
        )



# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"page": 0},
        {"page": True},
        {"limit": 101},
        {"limit": False},
        {"status": "processing"},
        {"action_type": "invalid"},
        {"priority": "invalid"},
        {"sort_order": "invalid"},
        {"organization_id": UUID(int=0)},
        {"employee_id": UUID(int=0)},
        {"conversation_id": UUID(int=0)},
    ],
)
def test_invalid_retrieval_request(
    db,
    dataset,
    overrides,
):

    with pytest.raises(
        ActionRetrievalError
    ):

        retrieve_list(
            db,
            dataset,
            **overrides,
        )


# --------------------------------------------------
# SINGLE SNAPSHOT PAGINATION
# --------------------------------------------------


def test_count_and_page_use_single_statement(
    db,
    dataset,
):

    statements = []

    connection = db.connection()

    def capture_statement(
        conn,
        cursor,
        statement,
        parameters,
        context,
        executemany,
    ):

        statements.append(statement)

    event.listen(
        connection,
        "before_cursor_execute",
        capture_statement,
    )

    try:

        response = retrieve_list(
            db,
            dataset,
            limit=2,
        )

    finally:

        event.remove(
            connection,
            "before_cursor_execute",
            capture_statement,
        )

    action_queries = [
        statement
        for statement in statements
        if "ai_actions" in statement.lower()
    ]

    assert len(action_queries) == 1

    assert "count(" in (
        action_queries[0].lower()
    )

    assert "limit" in (
        action_queries[0].lower()
    )

    assert response.pagination.total == 5

    assert len(response.items) == 2


# --------------------------------------------------
# READ-ONLY VERIFICATION
# --------------------------------------------------


def test_retrieval_does_not_modify_actions(
    db,
    dataset,
):

    before = db.execute(
        select(func.count())
        .select_from(AIAction)
    ).scalar_one()

    records_before = db.execute(
        select(
            AIAction.id,
            AIAction.status,
            AIAction.result,
            AIAction.updated_at,
        )
        .order_by(AIAction.id)
    ).all()

    retrieve_list(
        db,
        dataset,
    )

    retrieve_detail(
        db,
        dataset,
        dataset.records[0].action.id,
    )

    after = db.execute(
        select(func.count())
        .select_from(AIAction)
    ).scalar_one()

    records_after = db.execute(
        select(
            AIAction.id,
            AIAction.status,
            AIAction.result,
            AIAction.updated_at,
        )
        .order_by(AIAction.id)
    ).all()

    assert before == after

    assert records_before == records_after

    assert not db.new

    assert not db.dirty

    assert not db.deleted
