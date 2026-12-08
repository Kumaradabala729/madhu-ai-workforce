from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import DateTime
from sqlalchemy.dialects import postgresql

from app.core.security import get_current_user, require_admin
from app.db.session import get_db
from app.main import app
from app.models.knowledge_entry import KnowledgeEntry


client = TestClient(app)

ORG_ID = "efdfb6e6-0184-4ff6-9bbb-6a99a57b1fc8"
OTHER_ORG_ID = "9b84ee15-28a4-4ed3-9719-09af9038f451"
ADMIN_ID = "f00ccf60-0f09-47ba-ae67-2c7eb2b0d245"
ENTRY_ID = "44444444-4444-4444-8444-444444444444"

NOW = datetime.now(timezone.utc)


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


def base_url(organization_id=ORG_ID):
    return f"/api/organizations/{organization_id}/knowledge-base"


def entry_url(entry_id=ENTRY_ID, organization_id=ORG_ID):
    return f"{base_url(organization_id)}/{entry_id}"


def override_admin():
    return SimpleNamespace(
        id=UUID(ADMIN_ID),
        organization_id=UUID(ORG_ID),
        role="admin",
    )


def override_member():
    return SimpleNamespace(
        id=UUID(ADMIN_ID),
        organization_id=UUID(ORG_ID),
        role="member",
    )


def setup_admin(mock_db=None):
    app.dependency_overrides[require_admin] = override_admin

    if mock_db is not None:
        app.dependency_overrides[get_db] = lambda: mock_db


@pytest.fixture(autouse=True)
def cleanup_dependencies():
    yield
    app.dependency_overrides.clear()


def make_entry(**overrides):
    fields = {
        "id": UUID(ENTRY_ID),
        "organization_id": UUID(ORG_ID),
        "title": "Python Full Stack Course",
        "category": "course",
        "content": "Course duration is six months.",
        "language": "en",
        "source": "Institute brochure",
        "status": "draft",
        "created_at": NOW,
        "updated_at": NOW,
    }

    fields.update(overrides)

    return SimpleNamespace(**fields)


def assign_entry_fields(instance):
    instance.id = UUID(ENTRY_ID)
    instance.created_at = NOW
    instance.updated_at = NOW


def valid_payload(**overrides):
    payload = {
        "title": "Python Full Stack Course",
        "category": "course",
        "content": "Course duration is six months.",
        "language": "en",
        "source": "Institute brochure",
    }

    payload.update(overrides)

    return payload


def setup_entry_db(entry):
    mock_db = MagicMock()

    mock_db.execute.return_value.scalar_one_or_none.return_value = (
        entry
    )

    setup_admin(mock_db)

    return mock_db


def setup_list_db(entries, total):
    mock_db = MagicMock()

    count_result = MagicMock()
    count_result.scalar_one.return_value = total

    list_result = MagicMock()
    list_result.scalars.return_value.all.return_value = entries

    mock_db.execute.side_effect = [
        count_result,
        list_result,
    ]

    setup_admin(mock_db)

    return mock_db


def compile_statement(statement):
    return statement.compile(
        dialect=postgresql.dialect()
    )


# --------------------------------------------------
# MODEL TESTS
# --------------------------------------------------


def test_knowledge_entry_table_name():
    assert KnowledgeEntry.__tablename__ == "knowledge_entries"


def test_knowledge_entry_columns():
    expected = {
        "id",
        "organization_id",
        "title",
        "category",
        "content",
        "language",
        "source",
        "status",
        "created_at",
        "updated_at",
    }

    assert set(KnowledgeEntry.__table__.columns.keys()) == expected


def test_knowledge_entry_nullability():
    for column in KnowledgeEntry.__table__.columns:
        assert column.nullable == (column.name == "source")


def test_knowledge_entry_defaults():
    columns = KnowledgeEntry.__table__.columns

    assert columns["category"].default.arg == "general"
    assert columns["language"].default.arg == "en"
    assert columns["status"].default.arg == "draft"


def test_knowledge_entry_timezone_fields():
    for field in ["created_at", "updated_at"]:
        column_type = KnowledgeEntry.__table__.columns[field].type

        assert isinstance(column_type, DateTime)
        assert column_type.timezone is True


def test_knowledge_entry_foreign_key():
    foreign_key = next(
        iter(KnowledgeEntry.__table__.foreign_keys)
    )

    assert foreign_key.target_fullname == "organizations.id"
    assert foreign_key.ondelete == "CASCADE"


def test_knowledge_entry_indexes():
    indexes = {
        index.name
        for index in KnowledgeEntry.__table__.indexes
    }

    assert indexes == {
        "ix_knowledge_entries_organization_id",
        "ix_knowledge_entry_org_created",
        "ix_knowledge_entry_org_status_category",
    }


def test_knowledge_entry_check_constraints():
    constraints = {
        constraint.name
        for constraint in KnowledgeEntry.__table__.constraints
    }

    assert "ck_knowledge_entry_status" in constraints
    assert "ck_knowledge_entry_category" in constraints


# --------------------------------------------------
# CREATE ENDPOINT TESTS
# --------------------------------------------------


def test_create_knowledge_entry_successfully():
    mock_db = MagicMock()
    mock_db.add.side_effect = assign_entry_fields

    setup_admin(mock_db)

    response = client.post(
        base_url(),
        json=valid_payload(),
    )

    assert response.status_code == 201

    entry = response.json()["entry"]

    assert entry["id"] == ENTRY_ID
    assert entry["organization_id"] == ORG_ID
    assert entry["title"] == "Python Full Stack Course"
    assert entry["category"] == "course"
    assert entry["content"] == "Course duration is six months."
    assert entry["status"] == "draft"
    assert entry["language"] == "en"
    assert entry["source"] == "Institute brochure"

    mock_db.add.assert_called_once()
    mock_db.commit.assert_called_once()
    mock_db.refresh.assert_called_once()


def test_create_knowledge_entry_default_values():
    mock_db = MagicMock()
    mock_db.add.side_effect = assign_entry_fields

    setup_admin(mock_db)

    response = client.post(
        base_url(),
        json={
            "title": "Institute Information",
            "content": "Contact admissions department.",
        },
    )

    assert response.status_code == 201

    entry = response.json()["entry"]

    assert entry["category"] == "general"
    assert entry["language"] == "en"
    assert entry["source"] is None
    assert entry["status"] == "draft"


def test_create_knowledge_entry_normalizes_whitespace():
    mock_db = MagicMock()
    mock_db.add.side_effect = assign_entry_fields

    setup_admin(mock_db)

    response = client.post(
        base_url(),
        json=valid_payload(
            title="  Python Course  ",
            content="  Six months  ",
            language=" te ",
            source="   ",
        ),
    )

    assert response.status_code == 201

    entry = response.json()["entry"]

    assert entry["title"] == "Python Course"
    assert entry["content"] == "Six months"
    assert entry["language"] == "te"
    assert entry["source"] is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"title": ""},
        {"title": "   "},
        {"title": "x" * 201},
        {"title": None},
        {"content": ""},
        {"content": "   "},
        {"content": "x" * 50001},
        {"content": None},
        {"category": "invalid"},
        {"category": None},
        {"language": "e"},
        {"language": " e "},
        {"language": "   "},
        {"language": None},
        {"source": "x" * 256},
    ],
)
def test_create_knowledge_entry_rejects_invalid_values(overrides):
    mock_db = MagicMock()

    setup_admin(mock_db)

    response = client.post(
        base_url(),
        json=valid_payload(**overrides),
    )

    assert response.status_code == 422

    mock_db.add.assert_not_called()
    mock_db.commit.assert_not_called()


@pytest.mark.parametrize(
    "category",
    [
        "course",
        "fees",
        "admission",
        "schedule",
        "faq",
        "policy",
        "contact",
        "general",
    ],
)
def test_create_knowledge_entry_supported_categories(category):
    mock_db = MagicMock()
    mock_db.add.side_effect = assign_entry_fields

    setup_admin(mock_db)

    response = client.post(
        base_url(),
        json=valid_payload(category=category),
    )

    assert response.status_code == 201
    assert response.json()["entry"]["category"] == category


def test_create_knowledge_entry_cannot_publish_directly():
    mock_db = MagicMock()
    mock_db.add.side_effect = assign_entry_fields

    setup_admin(mock_db)

    response = client.post(
        base_url(),
        json=valid_payload(status="active"),
    )

    assert response.status_code == 201
    assert response.json()["entry"]["status"] == "draft"


def test_create_knowledge_entry_cannot_override_organization():
    mock_db = MagicMock()
    mock_db.add.side_effect = assign_entry_fields

    setup_admin(mock_db)

    response = client.post(
        base_url(),
        json=valid_payload(
            organization_id=OTHER_ORG_ID,
        ),
    )

    assert response.status_code == 201
    assert response.json()["entry"]["organization_id"] == ORG_ID


def test_create_knowledge_entry_database_failure():
    mock_db = MagicMock()
    mock_db.commit.side_effect = RuntimeError("Database failure")

    setup_admin(mock_db)

    response = client.post(
        base_url(),
        json=valid_payload(),
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to save knowledge entry"

    mock_db.rollback.assert_called_once()
    mock_db.refresh.assert_not_called()


# --------------------------------------------------
# LIST AND SEARCH ENDPOINT TESTS
# --------------------------------------------------


def test_list_knowledge_entries_successfully():
    entries = [
        make_entry(),
        make_entry(
            id=UUID("55555555-5555-4555-8555-555555555555"),
            title="Course Fees",
            category="fees",
            status="active",
        ),
    ]

    mock_db = setup_list_db(entries, total=2)

    response = client.get(base_url())

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 2
    assert data["page"] == 1
    assert data["limit"] == 20
    assert data["total_pages"] == 1
    assert data["has_next"] is False
    assert data["has_previous"] is False
    assert len(data["entries"]) == 2

    assert mock_db.execute.call_count == 2


def test_list_knowledge_entries_empty():
    setup_list_db([], total=0)

    response = client.get(base_url())

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 0
    assert data["total_pages"] == 0
    assert data["entries"] == []
    assert data["has_next"] is False
    assert data["has_previous"] is False


def test_list_knowledge_entries_pagination():
    mock_db = setup_list_db(
        [make_entry()],
        total=45,
    )

    response = client.get(
        base_url(),
        params={
            "page": 2,
            "limit": 10,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total"] == 45
    assert data["page"] == 2
    assert data["limit"] == 10
    assert data["total_pages"] == 5
    assert data["has_next"] is True
    assert data["has_previous"] is True

    statement = mock_db.execute.call_args_list[1].args[0]
    compiled = compile_statement(statement)

    assert "LIMIT" in str(compiled)
    assert "OFFSET" in str(compiled)
    assert "knowledge_entries.created_at DESC" in str(compiled)
    assert "knowledge_entries.id DESC" in str(compiled)

    assert compiled.params["param_1"] == 10
    assert compiled.params["param_2"] == 10


def test_list_knowledge_entries_last_page():
    setup_list_db(
        [make_entry()],
        total=21,
    )

    response = client.get(
        base_url(),
        params={
            "page": 3,
            "limit": 10,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_pages"] == 3
    assert data["has_next"] is False
    assert data["has_previous"] is True


def test_list_knowledge_entries_beyond_last_page():
    setup_list_db([], total=10)

    response = client.get(
        base_url(),
        params={
            "page": 5,
            "limit": 10,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["entries"] == []
    assert data["total_pages"] == 1
    assert data["has_next"] is False
    assert data["has_previous"] is True


@pytest.mark.parametrize(
    "params",
    [
        {"page": 0},
        {"page": -1},
        {"limit": 0},
        {"limit": 101},
        {"category": "invalid"},
        {"status": "invalid"},
        {"language": "e"},
        {"language": "   "},
        {"search": "x" * 201},
    ],
)
def test_list_knowledge_entries_rejects_invalid_filters(params):
    mock_db = MagicMock()

    setup_admin(mock_db)

    response = client.get(
        base_url(),
        params=params,
    )

    assert response.status_code == 422

    mock_db.execute.assert_not_called()


def test_list_knowledge_entries_category_filter():
    mock_db = setup_list_db(
        [make_entry(category="fees")],
        total=1,
    )

    response = client.get(
        base_url(),
        params={"category": "fees"},
    )

    assert response.status_code == 200
    assert response.json()["entries"][0]["category"] == "fees"

    for call in mock_db.execute.call_args_list:
        compiled = compile_statement(call.args[0])

        assert "knowledge_entries.category =" in str(compiled)
        assert "fees" in compiled.params.values()


def test_list_knowledge_entries_status_filter():
    mock_db = setup_list_db(
        [make_entry(status="active")],
        total=1,
    )

    response = client.get(
        base_url(),
        params={"status": "active"},
    )

    assert response.status_code == 200
    assert response.json()["entries"][0]["status"] == "active"

    for call in mock_db.execute.call_args_list:
        compiled = compile_statement(call.args[0])

        assert "knowledge_entries.status =" in str(compiled)
        assert "active" in compiled.params.values()


def test_list_knowledge_entries_language_filter():
    mock_db = setup_list_db(
        [make_entry(language="te")],
        total=1,
    )

    response = client.get(
        base_url(),
        params={"language": " TE "},
    )

    assert response.status_code == 200
    assert response.json()["entries"][0]["language"] == "te"

    for call in mock_db.execute.call_args_list:
        compiled = compile_statement(call.args[0])

        assert "lower(knowledge_entries.language)" in str(compiled)
        assert "te" in compiled.params.values()


def test_list_knowledge_entries_search():
    mock_db = setup_list_db(
        [make_entry()],
        total=1,
    )

    response = client.get(
        base_url(),
        params={"search": " Python "},
    )

    assert response.status_code == 200

    for call in mock_db.execute.call_args_list:
        compiled = compile_statement(call.args[0])
        sql = str(compiled)

        assert "knowledge_entries.title" in sql
        assert "knowledge_entries.content" in sql
        assert "ILIKE" in sql
        assert " OR " in sql
        assert "Python" in compiled.params.values()


def test_list_knowledge_entries_escapes_search_wildcards():
    mock_db = setup_list_db([], total=0)

    response = client.get(
        base_url(),
        params={"search": "100%_discount"},
    )

    assert response.status_code == 200

    for call in mock_db.execute.call_args_list:
        compiled = compile_statement(call.args[0])

        assert "ESCAPE" in str(compiled)
        assert "100/%/_discount" in compiled.params.values()


def test_list_knowledge_entries_ignores_blank_search():
    mock_db = setup_list_db([], total=0)

    response = client.get(
        base_url(),
        params={"search": "   "},
    )

    assert response.status_code == 200

    for call in mock_db.execute.call_args_list:
        compiled = compile_statement(call.args[0])

        assert "ILIKE" not in str(compiled)


def test_list_knowledge_entries_combined_filters():
    mock_db = setup_list_db(
        [
            make_entry(
                category="course",
                status="active",
                language="te",
            )
        ],
        total=1,
    )

    response = client.get(
        base_url(),
        params={
            "category": "course",
            "status": "active",
            "language": "te",
            "search": "Python",
        },
    )

    assert response.status_code == 200

    for call in mock_db.execute.call_args_list:
        compiled = compile_statement(call.args[0])
        sql = str(compiled)

        assert "knowledge_entries.organization_id =" in sql
        assert "knowledge_entries.category =" in sql
        assert "knowledge_entries.status =" in sql
        assert "lower(knowledge_entries.language)" in sql
        assert "ILIKE" in sql

        values = list(compiled.params.values())

        assert UUID(ORG_ID) in values
        assert "course" in values
        assert "active" in values
        assert "te" in values
        assert "Python" in values


def test_list_knowledge_entries_enforces_tenant_filter():
    mock_db = setup_list_db([], total=0)

    response = client.get(base_url())

    assert response.status_code == 200

    for call in mock_db.execute.call_args_list:
        compiled = compile_statement(call.args[0])

        assert "knowledge_entries.organization_id =" in str(compiled)
        assert UUID(ORG_ID) in compiled.params.values()
        assert UUID(OTHER_ORG_ID) not in compiled.params.values()


# --------------------------------------------------
# RETRIEVE ENDPOINT TESTS
# --------------------------------------------------


def test_retrieve_knowledge_entry_successfully():
    mock_db = setup_entry_db(make_entry())

    response = client.get(entry_url())

    assert response.status_code == 200

    entry = response.json()["entry"]

    assert entry["id"] == ENTRY_ID
    assert entry["organization_id"] == ORG_ID
    assert entry["title"] == "Python Full Stack Course"

    mock_db.execute.assert_called_once()


def test_retrieve_knowledge_entry_not_found():
    mock_db = setup_entry_db(None)

    response = client.get(entry_url())

    assert response.status_code == 404
    assert response.json()["detail"] == "Knowledge entry not found"

    mock_db.commit.assert_not_called()


def test_retrieve_knowledge_entry_invalid_id():
    mock_db = MagicMock()

    setup_admin(mock_db)

    response = client.get(
        entry_url("not-a-uuid")
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid knowledge entry ID"

    mock_db.execute.assert_not_called()


def test_retrieve_knowledge_entry_enforces_tenant_filter():
    mock_db = setup_entry_db(None)

    response = client.get(entry_url())

    assert response.status_code == 404

    statement = mock_db.execute.call_args.args[0]
    compiled = compile_statement(statement)

    assert "knowledge_entries.id =" in str(compiled)
    assert "knowledge_entries.organization_id =" in str(compiled)

    assert UUID(ENTRY_ID) in compiled.params.values()
    assert UUID(ORG_ID) in compiled.params.values()


@pytest.mark.parametrize(
    "entry_status",
    ["draft", "active", "archived"],
)
def test_retrieve_knowledge_entry_all_statuses(entry_status):
    setup_entry_db(
        make_entry(status=entry_status)
    )

    response = client.get(entry_url())

    assert response.status_code == 200
    assert response.json()["entry"]["status"] == entry_status


# --------------------------------------------------
# UPDATE ENDPOINT TESTS
# --------------------------------------------------


def test_update_knowledge_entry_successfully():
    entry = make_entry()
    mock_db = setup_entry_db(entry)

    response = client.patch(
        entry_url(),
        json={
            "title": "Advanced Python Course",
            "category": "course",
            "content": "Updated course duration.",
            "language": "te",
            "source": "Updated brochure",
        },
    )

    assert response.status_code == 200

    data = response.json()["entry"]

    assert data["title"] == "Advanced Python Course"
    assert data["content"] == "Updated course duration."
    assert data["language"] == "te"
    assert data["source"] == "Updated brochure"
    assert data["status"] == "draft"

    mock_db.commit.assert_called_once()
    mock_db.refresh.assert_called_once_with(entry)


def test_update_knowledge_entry_partial_update():
    entry = make_entry()
    mock_db = setup_entry_db(entry)

    response = client.patch(
        entry_url(),
        json={"title": "Updated Title"},
    )

    assert response.status_code == 200

    data = response.json()["entry"]

    assert data["title"] == "Updated Title"
    assert data["content"] == "Course duration is six months."
    assert data["category"] == "course"
    assert data["language"] == "en"

    mock_db.commit.assert_called_once()


def test_update_knowledge_entry_empty_request():
    entry = make_entry()
    mock_db = setup_entry_db(entry)

    response = client.patch(
        entry_url(),
        json={},
    )

    assert response.status_code == 200
    assert response.json()["entry"]["title"] == entry.title

    mock_db.commit.assert_not_called()
    mock_db.refresh.assert_not_called()


def test_update_knowledge_entry_normalizes_whitespace():
    entry = make_entry()
    mock_db = setup_entry_db(entry)

    response = client.patch(
        entry_url(),
        json={
            "title": "  Updated Course  ",
            "content": "  Updated content  ",
            "language": " te ",
            "source": "  Official brochure  ",
        },
    )

    assert response.status_code == 200

    data = response.json()["entry"]

    assert data["title"] == "Updated Course"
    assert data["content"] == "Updated content"
    assert data["language"] == "te"
    assert data["source"] == "Official brochure"

    mock_db.commit.assert_called_once()


@pytest.mark.parametrize(
    "source",
    [None, "", "   "],
)
def test_update_knowledge_entry_clear_source(source):
    entry = make_entry()
    mock_db = setup_entry_db(entry)

    response = client.patch(
        entry_url(),
        json={"source": source},
    )

    assert response.status_code == 200
    assert response.json()["entry"]["source"] is None

    mock_db.commit.assert_called_once()


@pytest.mark.parametrize(
    "payload",
    [
        {"title": None},
        {"title": ""},
        {"title": "   "},
        {"title": "x" * 201},
        {"content": None},
        {"content": ""},
        {"content": "   "},
        {"content": "x" * 50001},
        {"category": None},
        {"category": "invalid"},
        {"language": None},
        {"language": "e"},
        {"language": " e "},
        {"language": "   "},
        {"source": "x" * 256},
    ],
)
def test_update_knowledge_entry_rejects_invalid_values(payload):
    entry = make_entry()
    original_fields = vars(entry).copy()

    mock_db = setup_entry_db(entry)

    response = client.patch(
        entry_url(),
        json=payload,
    )

    assert response.status_code == 422

    assert vars(entry) == original_fields

    mock_db.commit.assert_not_called()
    mock_db.refresh.assert_not_called()


def test_update_knowledge_entry_rejects_partial_invalid_update():
    entry = make_entry()
    mock_db = setup_entry_db(entry)

    original_title = entry.title

    response = client.patch(
        entry_url(),
        json={
            "title": "New Title",
            "content": "   ",
        },
    )

    assert response.status_code == 422
    assert entry.title == original_title

    mock_db.commit.assert_not_called()


def test_update_active_knowledge_entry():
    entry = make_entry(status="active")
    mock_db = setup_entry_db(entry)

    response = client.patch(
        entry_url(),
        json={"content": "Updated active information."},
    )

    assert response.status_code == 200
    assert response.json()["entry"]["status"] == "active"
    assert entry.content == "Updated active information."

    mock_db.commit.assert_called_once()


def test_update_archived_knowledge_entry_rejected():
    entry = make_entry(status="archived")
    mock_db = setup_entry_db(entry)

    original_title = entry.title

    response = client.patch(
        entry_url(),
        json={"title": "Updated Title"},
    )

    assert response.status_code == 409
    assert entry.title == original_title

    mock_db.commit.assert_not_called()


def test_update_knowledge_entry_cannot_change_status_directly():
    entry = make_entry(status="draft")
    mock_db = setup_entry_db(entry)

    response = client.patch(
        entry_url(),
        json={"status": "active"},
    )

    assert response.status_code == 200
    assert response.json()["entry"]["status"] == "draft"

    mock_db.commit.assert_not_called()


def test_update_knowledge_entry_cannot_change_organization():
    entry = make_entry()
    mock_db = setup_entry_db(entry)

    response = client.patch(
        entry_url(),
        json={"organization_id": OTHER_ORG_ID},
    )

    assert response.status_code == 200
    assert response.json()["entry"]["organization_id"] == ORG_ID

    mock_db.commit.assert_not_called()


def test_update_knowledge_entry_not_found():
    mock_db = setup_entry_db(None)

    response = client.patch(
        entry_url(),
        json={"title": "Updated Title"},
    )

    assert response.status_code == 404

    mock_db.commit.assert_not_called()


def test_update_knowledge_entry_database_failure():
    entry = make_entry()
    mock_db = setup_entry_db(entry)

    mock_db.commit.side_effect = RuntimeError("Database failure")

    response = client.patch(
        entry_url(),
        json={"title": "Updated Title"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to save knowledge entry"

    mock_db.rollback.assert_called_once()
    mock_db.refresh.assert_not_called()


# --------------------------------------------------
# DELETE ENDPOINT TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "entry_status",
    ["draft", "archived"],
)
def test_delete_knowledge_entry_successfully(entry_status):
    entry = make_entry(status=entry_status)
    mock_db = setup_entry_db(entry)

    response = client.delete(entry_url())

    assert response.status_code == 200

    assert response.json()["message"] == (
        "Knowledge entry deleted successfully"
    )

    mock_db.delete.assert_called_once_with(entry)
    mock_db.commit.assert_called_once()


def test_delete_active_knowledge_entry_rejected():
    entry = make_entry(status="active")
    mock_db = setup_entry_db(entry)

    response = client.delete(entry_url())

    assert response.status_code == 409

    mock_db.delete.assert_not_called()
    mock_db.commit.assert_not_called()


def test_delete_knowledge_entry_not_found():
    mock_db = setup_entry_db(None)

    response = client.delete(entry_url())

    assert response.status_code == 404

    mock_db.delete.assert_not_called()
    mock_db.commit.assert_not_called()


def test_delete_knowledge_entry_invalid_id():
    mock_db = MagicMock()

    setup_admin(mock_db)

    response = client.delete(
        entry_url("invalid-id")
    )

    assert response.status_code == 400

    mock_db.execute.assert_not_called()
    mock_db.delete.assert_not_called()


def test_delete_knowledge_entry_database_failure():
    entry = make_entry()
    mock_db = setup_entry_db(entry)

    mock_db.commit.side_effect = RuntimeError("Database failure")

    response = client.delete(entry_url())

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to delete knowledge entry"

    mock_db.rollback.assert_called_once()


# --------------------------------------------------
# LIFECYCLE ENDPOINT TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "action,initial_status,expected_status",
    [
        ("activate", "draft", "active"),
        ("archive", "active", "archived"),
        ("restore", "archived", "active"),
    ],
)
def test_knowledge_entry_valid_status_transition(
    action,
    initial_status,
    expected_status,
):
    entry = make_entry(status=initial_status)
    mock_db = setup_entry_db(entry)

    response = client.post(
        f"{entry_url()}/{action}"
    )

    assert response.status_code == 200
    assert response.json()["entry"]["status"] == expected_status
    assert entry.status == expected_status

    mock_db.commit.assert_called_once()
    mock_db.refresh.assert_called_once_with(entry)


@pytest.mark.parametrize(
    "action,initial_status",
    [
        ("activate", "active"),
        ("activate", "archived"),
        ("archive", "draft"),
        ("archive", "archived"),
        ("restore", "draft"),
        ("restore", "active"),
    ],
)
def test_knowledge_entry_invalid_status_transition(
    action,
    initial_status,
):
    entry = make_entry(status=initial_status)
    mock_db = setup_entry_db(entry)

    response = client.post(
        f"{entry_url()}/{action}"
    )

    assert response.status_code == 409
    assert entry.status == initial_status

    mock_db.commit.assert_not_called()
    mock_db.refresh.assert_not_called()


@pytest.mark.parametrize(
    "action,initial_status",
    [
        ("activate", "draft"),
        ("restore", "archived"),
    ],
)
@pytest.mark.parametrize(
    "invalid_fields",
    [
        {"title": "   "},
        {"content": "   "},
        {"language": "   "},
        {"language": "e"},
    ],
)
def test_publish_knowledge_entry_requires_valid_content(
    action,
    initial_status,
    invalid_fields,
):
    entry = make_entry(
        status=initial_status,
        **invalid_fields,
    )

    mock_db = setup_entry_db(entry)

    response = client.post(
        f"{entry_url()}/{action}"
    )

    assert response.status_code == 422
    assert entry.status == initial_status

    mock_db.commit.assert_not_called()


@pytest.mark.parametrize(
    "action",
    ["activate", "archive", "restore"],
)
def test_knowledge_entry_transition_not_found(action):
    mock_db = setup_entry_db(None)

    response = client.post(
        f"{entry_url()}/{action}"
    )

    assert response.status_code == 404

    mock_db.commit.assert_not_called()


@pytest.mark.parametrize(
    "action",
    ["activate", "archive", "restore"],
)
def test_knowledge_entry_transition_invalid_id(action):
    mock_db = MagicMock()

    setup_admin(mock_db)

    response = client.post(
        f"{entry_url('invalid-id')}/{action}"
    )

    assert response.status_code == 400

    mock_db.execute.assert_not_called()
    mock_db.commit.assert_not_called()


@pytest.mark.parametrize(
    "action,initial_status",
    [
        ("activate", "draft"),
        ("archive", "active"),
        ("restore", "archived"),
    ],
)
def test_knowledge_entry_transition_database_failure(
    action,
    initial_status,
):
    entry = make_entry(status=initial_status)
    mock_db = setup_entry_db(entry)

    mock_db.commit.side_effect = RuntimeError("Database failure")

    response = client.post(
        f"{entry_url()}/{action}"
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Failed to save knowledge entry"

    mock_db.rollback.assert_called_once()
    mock_db.refresh.assert_not_called()


def test_knowledge_entry_complete_lifecycle():
    entry = make_entry(status="draft")
    mock_db = setup_entry_db(entry)

    response = client.post(
        f"{entry_url()}/activate"
    )

    assert response.status_code == 200
    assert entry.status == "active"

    response = client.post(
        f"{entry_url()}/archive"
    )

    assert response.status_code == 200
    assert entry.status == "archived"

    response = client.post(
        f"{entry_url()}/restore"
    )

    assert response.status_code == 200
    assert entry.status == "active"

    assert mock_db.commit.call_count == 3
    assert mock_db.refresh.call_count == 3


# --------------------------------------------------
# AUTHORIZATION AND TENANT ISOLATION TESTS
# --------------------------------------------------


ENDPOINT_CASES = [
    ("POST", "", valid_payload()),
    ("GET", "", None),
    ("GET", f"/{ENTRY_ID}", None),
    ("PATCH", f"/{ENTRY_ID}", {"title": "Updated Title"}),
    ("DELETE", f"/{ENTRY_ID}", None),
    ("POST", f"/{ENTRY_ID}/activate", None),
    ("POST", f"/{ENTRY_ID}/archive", None),
    ("POST", f"/{ENTRY_ID}/restore", None),
]


def send_request(method, url, payload=None):
    if payload is None:
        return client.request(method, url)

    return client.request(
        method,
        url,
        json=payload,
    )


@pytest.mark.parametrize(
    "method,path,payload",
    ENDPOINT_CASES,
)
def test_knowledge_base_rejects_other_organization(
    method,
    path,
    payload,
):
    mock_db = MagicMock()

    setup_admin(mock_db)

    response = send_request(
        method,
        base_url(OTHER_ORG_ID) + path,
        payload,
    )

    assert response.status_code == 403

    mock_db.execute.assert_not_called()
    mock_db.add.assert_not_called()
    mock_db.delete.assert_not_called()
    mock_db.commit.assert_not_called()


@pytest.mark.parametrize(
    "method,path,payload",
    ENDPOINT_CASES,
)
def test_knowledge_base_rejects_invalid_organization_id(
    method,
    path,
    payload,
):
    mock_db = MagicMock()

    setup_admin(mock_db)

    response = send_request(
        method,
        base_url("invalid-organization") + path,
        payload,
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid organization ID"

    mock_db.execute.assert_not_called()
    mock_db.commit.assert_not_called()


@pytest.mark.parametrize(
    "method,path,payload",
    ENDPOINT_CASES,
)
def test_knowledge_base_rejects_member_access(
    method,
    path,
    payload,
):
    mock_db = MagicMock()

    app.dependency_overrides[get_current_user] = override_member
    app.dependency_overrides[get_db] = lambda: mock_db

    response = send_request(
        method,
        base_url() + path,
        payload,
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Admin access required"

    mock_db.execute.assert_not_called()
    mock_db.add.assert_not_called()
    mock_db.delete.assert_not_called()
    mock_db.commit.assert_not_called()


@pytest.mark.parametrize(
    "method,path,payload",
    ENDPOINT_CASES,
)
def test_knowledge_base_rejects_unauthenticated_access(
    method,
    path,
    payload,
):
    mock_db = MagicMock()

    app.dependency_overrides[get_db] = lambda: mock_db

    response = send_request(
        method,
        base_url() + path,
        payload,
    )

    assert response.status_code in (401, 403)

    mock_db.execute.assert_not_called()
    mock_db.commit.assert_not_called()


@pytest.mark.parametrize(
    "method,path,payload",
    [
        ("GET", f"/{ENTRY_ID}", None),
        ("PATCH", f"/{ENTRY_ID}", {"title": "Updated Title"}),
        ("DELETE", f"/{ENTRY_ID}", None),
        ("POST", f"/{ENTRY_ID}/activate", None),
        ("POST", f"/{ENTRY_ID}/archive", None),
        ("POST", f"/{ENTRY_ID}/restore", None),
    ],
)
def test_knowledge_base_entry_queries_are_tenant_scoped(
    method,
    path,
    payload,
):
    mock_db = setup_entry_db(None)

    response = send_request(
        method,
        base_url() + path,
        payload,
    )

    assert response.status_code == 404

    statement = mock_db.execute.call_args.args[0]
    compiled = compile_statement(statement)

    assert "knowledge_entries.id =" in str(compiled)
    assert "knowledge_entries.organization_id =" in str(compiled)

    assert UUID(ENTRY_ID) in compiled.params.values()
    assert UUID(ORG_ID) in compiled.params.values()

    mock_db.commit.assert_not_called()
    mock_db.delete.assert_not_called()