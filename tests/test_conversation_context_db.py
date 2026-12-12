
import os
from uuid import uuid4

import pytest

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.core.config import settings

from app.models.organization import Organization
from app.models.knowledge_entry import KnowledgeEntry

from app.schemas.llm import LLMMessage

from app.services.conversation_context import (
    discover_organization_subjects,
    resolve_organization_conversation_context,
)


TEST_DATABASE_NAME = "madhu_action_test"

EXPECTED_REVISION = "2b5504a7ec5a"


# --------------------------------------------------
# ISOLATED POSTGRESQL FIXTURES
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
        name="Context Integration Test",
        slug=f"context-test-{identifier.hex}",
    )

    db.add(organization)

    db.flush()

    return organization


def create_knowledge(
    db,
    organization,
    title,
    *,
    category="course",
    status="active",
    content="Verified integration test content.",
    language="en",
):

    entry = KnowledgeEntry(
        id=uuid4(),
        organization_id=organization.id,
        title=title,
        category=category,
        status=status,
        content=content,
        language=language,
    )

    db.add(entry)

    db.flush()

    return entry


def user(content):

    return LLMMessage(
        role="user",
        content=content,
    )


def assistant(content):

    return LLMMessage(
        role="assistant",
        content=content,
    )


@pytest.fixture
def organizations(db):

    organization_a = create_organization(db)

    organization_b = create_organization(db)

    return organization_a, organization_b


# --------------------------------------------------
# ORGANIZATION SUBJECT DISCOVERY
# --------------------------------------------------


def test_db_discovers_only_organization_subjects(
    db,
    organizations,
):

    organization_a, organization_b = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    create_knowledge(
        db,
        organization_a,
        "Data Analytics Course",
    )

    create_knowledge(
        db,
        organization_b,
        "Java Course",
    )

    create_knowledge(
        db,
        organization_b,
        "Quantum Computing Course",
    )

    subjects_a = discover_organization_subjects(
        db,
        organization_a.id,
    )

    subjects_b = discover_organization_subjects(
        db,
        organization_b.id,
    )

    assert set(subjects_a) == {
        "Python",
        "Data Analytics",
    }

    assert set(subjects_b) == {
        "Java",
        "Quantum Computing",
    }

    assert set(subjects_a).isdisjoint(
        subjects_b
    )


@pytest.mark.parametrize(
    "status",
    ["draft", "archived"],
)
def test_db_excludes_inactive_subjects(
    db,
    organizations,
    status,
):

    organization_a, _ = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    create_knowledge(
        db,
        organization_a,
        "Java Course",
        status=status,
    )

    subjects = discover_organization_subjects(
        db,
        organization_a.id,
    )

    assert subjects == ("Python",)


@pytest.mark.parametrize(
    "category",
    [
        "admission",
        "schedule",
        "faq",
        "policy",
        "contact",
        "general",
    ],
)
def test_db_excludes_unsupported_categories(
    db,
    organizations,
    category,
):

    organization_a, _ = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    create_knowledge(
        db,
        organization_a,
        "Java Course",
        category=category,
    )

    subjects = discover_organization_subjects(
        db,
        organization_a.id,
    )

    assert subjects == ("Python",)


def test_db_discovers_fee_category(
    db,
    organizations,
):

    organization_a, _ = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course Fees",
        category="fees",
    )

    subjects = discover_organization_subjects(
        db,
        organization_a.id,
    )

    assert subjects == ("Python",)


def test_db_deduplicates_subject_titles(
    db,
    organizations,
):

    organization_a, _ = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    create_knowledge(
        db,
        organization_a,
        "Python Course Fees",
        category="fees",
    )

    create_knowledge(
        db,
        organization_a,
        "Python Duration",
    )

    subjects = discover_organization_subjects(
        db,
        organization_a.id,
    )

    assert subjects == ("Python",)


def test_db_empty_organization_catalog(
    db,
    organizations,
):

    organization_a, organization_b = organizations

    create_knowledge(
        db,
        organization_b,
        "Python Course",
    )

    subjects = discover_organization_subjects(
        db,
        organization_a.id,
    )

    assert subjects == ()


def test_db_unknown_organization_catalog(db):

    subjects = discover_organization_subjects(
        db,
        uuid4(),
    )

    assert subjects == ()


# --------------------------------------------------
# CURRENT MESSAGE TENANT ISOLATION
# --------------------------------------------------


def test_db_resolves_own_organization_subject(
    db,
    organizations,
):

    organization_a, organization_b = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    create_knowledge(
        db,
        organization_b,
        "Java Course",
    )

    result = resolve_organization_conversation_context(
        db,
        organization_a.id,
        "Python course fee",
    )

    assert result.resolved_subject == "Python"

    assert result.requested_attribute == "fee"

    assert result.subject_source == "current_message"

    assert not result.requires_clarification


def test_db_does_not_resolve_foreign_subject(
    db,
    organizations,
):

    organization_a, organization_b = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    create_knowledge(
        db,
        organization_b,
        "Java Course",
    )

    result = resolve_organization_conversation_context(
        db,
        organization_a.id,
        "Java course fee",
    )

    assert result.resolved_subject is None

    assert result.subject_source == "none"

    assert result.original_message == (
        "Java course fee"
    )


def test_db_shared_subject_names_are_allowed(
    db,
    organizations,
):

    organization_a, organization_b = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
        content="Python fee is INR 12000.",
    )

    create_knowledge(
        db,
        organization_b,
        "Python Course",
        content="Python fee is INR 25000.",
    )

    for organization in organizations:

        result = (
            resolve_organization_conversation_context(
                db,
                organization.id,
                "Python course fee",
            )
        )

        assert result.resolved_subject == "Python"

        assert result.requested_attribute == "fee"

        assert result.retrieval_query == (
            "Python course fee"
        )

        assert not result.requires_clarification


# --------------------------------------------------
# MULTI-TURN CONTEXT ISOLATION
# --------------------------------------------------


def test_db_resolves_valid_subject_follow_up(
    db,
    organizations,
):

    organization_a, _ = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    history = [
        user("Python course fee"),
        assistant("The fee is INR 12000."),
    ]

    result = resolve_organization_conversation_context(
        db,
        organization_a.id,
        "How long is it?",
        history=history,
    )

    assert result.resolved_subject == "Python"

    assert result.requested_attribute == "duration"

    assert result.retrieval_query == (
        "Python course duration"
    )

    assert result.subject_source == (
        "conversation_history"
    )

    assert not result.requires_clarification


def test_db_rejects_foreign_historical_subject(
    db,
    organizations,
):

    organization_a, organization_b = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    create_knowledge(
        db,
        organization_b,
        "Java Course",
    )

    result = resolve_organization_conversation_context(
        db,
        organization_a.id,
        "How long is it?",
        history=[
            user("Java course fee"),
        ],
    )

    assert result.resolved_subject is None

    assert result.retrieval_query is None

    assert result.requires_clarification


def test_db_rejects_foreign_topic_switch(
    db,
    organizations,
):

    organization_a, organization_b = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    create_knowledge(
        db,
        organization_b,
        "Java Course",
    )

    result = resolve_organization_conversation_context(
        db,
        organization_a.id,
        "What about Java?",
        history=[
            user("Python course fee"),
        ],
    )

    assert result.resolved_subject is None

    assert result.subject_source == "none"

    assert result.original_message == (
        "What about Java?"
    )


def test_db_resolves_own_topic_switch(
    db,
    organizations,
):

    organization_a, _ = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    create_knowledge(
        db,
        organization_a,
        "Data Analytics Course",
    )

    result = resolve_organization_conversation_context(
        db,
        organization_a.id,
        "What about Data Analytics?",
        history=[
            user("Python course duration"),
        ],
    )

    assert result.previous_subject == "Python"

    assert result.resolved_subject == (
        "Data Analytics"
    )

    assert result.resolution_type == "topic_switch"

    assert result.requested_attribute == "duration"

    assert result.retrieval_query == (
        "Data Analytics course duration"
    )


def test_db_assistant_cannot_establish_subject(
    db,
    organizations,
):

    organization_a, _ = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    result = resolve_organization_conversation_context(
        db,
        organization_a.id,
        "How long is it?",
        history=[
            assistant(
                "The Python course costs INR 12000."
            ),
        ],
    )

    assert result.resolved_subject is None

    assert result.requires_clarification

    assert result.retrieval_query is None


def test_db_archived_subject_cannot_be_inherited(
    db,
    organizations,
):

    organization_a, _ = organizations

    entry = create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    initial = (
        resolve_organization_conversation_context(
            db,
            organization_a.id,
            "Python course fee",
        )
    )

    assert initial.resolved_subject == "Python"

    entry.status = "archived"

    db.flush()

    result = resolve_organization_conversation_context(
        db,
        organization_a.id,
        "How long is it?",
        history=[
            user("Python course fee"),
        ],
    )

    assert result.resolved_subject is None

    assert result.requires_clarification

    assert result.retrieval_query is None


# --------------------------------------------------
# REAL DATABASE OVERFLOW PROTECTION
# --------------------------------------------------


def test_db_catalog_exact_limit(
    db,
    organizations,
):

    organization_a, _ = organizations

    for index in range(5):

        create_knowledge(
            db,
            organization_a,
            f"Subject {index} Course",
        )

    subjects = discover_organization_subjects(
        db,
        organization_a.id,
        limit=5,
    )

    assert len(subjects) == 5


def test_db_catalog_overflow(
    db,
    organizations,
):

    organization_a, _ = organizations

    for index in range(6):

        create_knowledge(
            db,
            organization_a,
            f"Subject {index} Course",
        )

    with pytest.raises(
        ValueError,
        match="Subject discovery limit exceeded",
    ):

        discover_organization_subjects(
            db,
            organization_a.id,
            limit=5,
        )


def test_db_foreign_rows_do_not_trigger_overflow(
    db,
    organizations,
):

    organization_a, organization_b = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    for index in range(10):

        create_knowledge(
            db,
            organization_b,
            f"Foreign Subject {index} Course",
        )

    subjects = discover_organization_subjects(
        db,
        organization_a.id,
        limit=1,
    )

    assert subjects == ("Python",)


def test_db_inactive_rows_do_not_trigger_overflow(
    db,
    organizations,
):

    organization_a, _ = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    for index in range(10):

        create_knowledge(
            db,
            organization_a,
            f"Inactive Subject {index} Course",
            status="archived",
        )

    subjects = discover_organization_subjects(
        db,
        organization_a.id,
        limit=1,
    )

    assert subjects == ("Python",)


def test_db_resolver_rejects_catalog_overflow(
    db,
    organizations,
):

    organization_a, _ = organizations

    create_knowledge(
        db,
        organization_a,
        "Python Course",
    )

    create_knowledge(
        db,
        organization_a,
        "Java Course",
    )

    with pytest.raises(
        ValueError,
        match="Subject discovery limit exceeded",
    ):

        resolve_organization_conversation_context(
            db,
            organization_a.id,
            "Python course fee",
            subject_limit=1,
        )


# --------------------------------------------------
# TRANSACTION ROLLBACK VERIFICATION
# --------------------------------------------------


def test_db_outer_transaction_rolls_back(
    test_engine,
):

    organization_id = uuid4()

    entry_id = uuid4()

    connection = test_engine.connect()

    transaction = connection.begin()

    session = Session(
        bind=connection,
        autoflush=False,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )

    try:

        organization = Organization(
            id=organization_id,
            name="Context Rollback Test",
            slug=f"context-rollback-{organization_id.hex}",
        )

        session.add(organization)

        session.flush()

        entry = KnowledgeEntry(
            id=entry_id,
            organization_id=organization_id,
            title="Python Course",
            category="course",
            status="active",
            content="Rollback verification.",
            language="en",
        )

        session.add(entry)

        session.flush()

        session.commit()

        assert discover_organization_subjects(
            session,
            organization_id,
        ) == ("Python",)

    finally:

        session.close()

        if transaction.is_active:
            transaction.rollback()

        connection.close()

    with Session(test_engine) as verification:

        assert verification.get(
            Organization,
            organization_id,
        ) is None

        assert verification.get(
            KnowledgeEntry,
            entry_id,
        ) is None
