
import os
import threading

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from sqlalchemy import create_engine, delete, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import settings

from app.models.ai_action import AIAction
from app.models.ai_employee import AIEmployee
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.organization import Organization

from app.services.action_selection import (
    select_qualification_action,
)

from app.services.action_persistence import (
    persist_selected_action,
)


TEST_DATABASE_NAME = "madhu_action_test"

EXPECTED_REVISION = "2b5504a7ec5a"

CUSTOMER_CONTENT = "What is the Python course fee?"


# --------------------------------------------------
# ISOLATED POSTGRESQL ENGINE
# --------------------------------------------------


@pytest.fixture(scope="module")
def test_engine():

    if os.environ.get("MADHU_RUN_DB_TESTS") != "1":

        pytest.skip(
            "Set MADHU_RUN_DB_TESTS=1 "
            "to enable PostgreSQL concurrency tests"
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
        pool_size=5,
        max_overflow=5,
        isolation_level="READ COMMITTED",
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


# --------------------------------------------------
# COMMITTED TEST RESOURCES
# --------------------------------------------------


@pytest.fixture
def committed_resources(test_engine):

    organization_id = uuid4()

    employee_id = uuid4()

    conversation_id = uuid4()

    message_id = uuid4()

    identifiers = {
        "organization_id": organization_id,
        "ai_employee_id": employee_id,
        "conversation_id": conversation_id,
        "source_message_id": message_id,
    }

    try:

        with Session(test_engine) as db:

            organization = Organization(
                id=organization_id,
                name="Action Concurrency Test",
                slug=(
                    f"action-test-{organization_id.hex}"
                ),
            )

            db.add(organization)

            db.flush()

            employee = AIEmployee(
                id=employee_id,
                organization_id=organization_id,
                name="Concurrency Test Employee",
                role="sales",
                language="en",
                status="active",
            )

            db.add(employee)

            db.flush()

            conversation = Conversation(
                id=conversation_id,
                organization_id=organization_id,
                ai_employee_id=employee_id,
                status="active",
                channel="web",
            )

            db.add(conversation)

            db.flush()

            message = Message(
                id=message_id,
                conversation_id=conversation_id,
                role="user",
                content=CUSTOMER_CONTENT,
                created_at=datetime.now(timezone.utc),
            )

            db.add(message)

            db.commit()

        yield identifiers

    finally:

        # Delete only resources belonging to this
        # specific synthetic test organization.

        with Session(test_engine) as db:

            db.execute(
                delete(AIAction).where(
                    AIAction.organization_id
                    == organization_id
                )
            )

            db.execute(
                delete(Message).where(
                    Message.conversation_id
                    == conversation_id
                )
            )

            db.execute(
                delete(Conversation).where(
                    Conversation.id
                    == conversation_id,
                    Conversation.organization_id
                    == organization_id,
                )
            )

            db.execute(
                delete(AIEmployee).where(
                    AIEmployee.id == employee_id,
                    AIEmployee.organization_id
                    == organization_id,
                )
            )

            db.execute(
                delete(Organization).where(
                    Organization.id
                    == organization_id
                )
            )

            db.commit()


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


def make_selected(identifiers):

    return select_qualification_action(
        **identifiers,
        content=CUSTOMER_CONTENT,
        customer_message_count=1,
    )


def configure_transaction(db):

    db.execute(
        text(
            "SET LOCAL lock_timeout = '10s'"
        )
    )

    db.execute(
        text(
            "SET LOCAL statement_timeout = '20s'"
        )
    )


def count_actions(
    engine,
    source_message_id,
):

    with Session(engine) as db:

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


def persist_committed_action(
    engine,
    identifiers,
):

    with Session(engine) as db:

        configure_transaction(db)

        response = persist_selected_action(
            db,
            make_selected(identifiers),
        )

        db.commit()

        return response


def make_action_values(
    response,
    **overrides,
):

    values = {
        "id": uuid4(),
        "organization_id": response.organization_id,
        "ai_employee_id": response.ai_employee_id,
        "conversation_id": response.conversation_id,
        "source_message_id": response.source_message_id,
        "source": response.source,
        "action_type": response.action_type,
        "priority": response.priority,
        "status": response.status,
        "qualification_score": (
            response.qualification_score
        ),
        "result": response.result.model_dump(
            mode="json"
        ),
        "engine_version": response.engine_version,
        "created_at": response.created_at,
        "updated_at": response.updated_at,
        "completed_at": response.completed_at,
    }

    values.update(overrides)

    return values


# --------------------------------------------------
# CROSS-TRANSACTION IDEMPOTENCY
# --------------------------------------------------


def test_reuse_across_committed_transactions(
    test_engine,
    committed_resources,
):

    first = persist_committed_action(
        test_engine,
        committed_resources,
    )

    second = persist_committed_action(
        test_engine,
        committed_resources,
    )

    assert first == second

    assert first.id == second.id

    assert count_actions(
        test_engine,
        committed_resources["source_message_id"],
    ) == 1


# --------------------------------------------------
# CONCURRENT EXECUTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "worker_count",
    [2, 3, 5],
)
def test_concurrent_action_persistence(
    test_engine,
    committed_resources,
    worker_count,
    monkeypatch,
):

    import app.services.action_persistence as persistence

    original_execute = (
        persistence.execute_selected_action
    )

    execution_count = 0

    execution_lock = threading.Lock()

    barrier = threading.Barrier(
        worker_count,
        timeout=15,
    )

    def tracked_execution(selected):

        nonlocal execution_count

        with execution_lock:

            execution_count += 1

        return original_execute(selected)

    monkeypatch.setattr(
        persistence,
        "execute_selected_action",
        tracked_execution,
    )

    def worker():

        with Session(test_engine) as db:

            configure_transaction(db)

            backend_pid = db.execute(
                text("SELECT pg_backend_pid()")
            ).scalar_one()

            selected = make_selected(
                committed_resources
            )

            barrier.wait()

            response = persist_selected_action(
                db,
                selected,
            )

            db.commit()

            return backend_pid, response

    with ThreadPoolExecutor(
        max_workers=worker_count
    ) as executor:

        futures = [
            executor.submit(worker)
            for _ in range(worker_count)
        ]

        results = [
            future.result(timeout=45)
            for future in futures
        ]

    backend_pids = {
        pid
        for pid, _ in results
    }

    responses = [
        response
        for _, response in results
    ]

    action_ids = {
        response.id
        for response in responses
    }

    assert len(backend_pids) == worker_count

    assert len(action_ids) == 1

    assert execution_count == 1

    assert all(
        response == responses[0]
        for response in responses
    )

    assert count_actions(
        test_engine,
        committed_resources["source_message_id"],
    ) == 1


# --------------------------------------------------
# ROLLBACK AND REPROCESSING
# --------------------------------------------------


def test_rollback_allows_later_execution(
    test_engine,
    committed_resources,
):

    selected = make_selected(
        committed_resources
    )

    with Session(test_engine) as db:

        configure_transaction(db)

        first = persist_selected_action(
            db,
            selected,
        )

        db.rollback()

    assert count_actions(
        test_engine,
        committed_resources["source_message_id"],
    ) == 0

    second = persist_committed_action(
        test_engine,
        committed_resources,
    )

    assert first.id != second.id

    assert second.status == "completed"

    assert count_actions(
        test_engine,
        committed_resources["source_message_id"],
    ) == 1


# --------------------------------------------------
# DATABASE UNIQUE CONSTRAINT ENFORCEMENT
# --------------------------------------------------


def test_database_rejects_duplicate_source_message(
    test_engine,
    committed_resources,
):

    response = persist_committed_action(
        test_engine,
        committed_resources,
    )

    duplicate = AIAction(
        **make_action_values(response)
    )

    with Session(test_engine) as db:

        configure_transaction(db)

        db.add(duplicate)

        with pytest.raises(
            IntegrityError
        ) as error:

            db.flush()

        assert (
            "uq_ai_action_source_message"
            in str(error.value.orig)
        )

        db.rollback()

    assert count_actions(
        test_engine,
        committed_resources["source_message_id"],
    ) == 1


# --------------------------------------------------
# DATABASE CHECK CONSTRAINT ENFORCEMENT
# --------------------------------------------------


@pytest.mark.parametrize(
    "field,value,constraint",
    [
        (
            "qualification_score",
            -1,
            "ck_ai_action_qualification_score",
        ),
        (
            "qualification_score",
            101,
            "ck_ai_action_qualification_score",
        ),
        (
            "source",
            "unsupported",
            "ck_ai_action_source",
        ),
        (
            "action_type",
            "unsupported",
            "ck_ai_action_type",
        ),
        (
            "priority",
            "unsupported",
            "ck_ai_action_priority",
        ),
        (
            "status",
            "unsupported",
            "ck_ai_action_status",
        ),
        (
            "result",
            None,
            "ck_ai_action_completion_state",
        ),
        (
            "completed_at",
            None,
            "ck_ai_action_completion_state",
        ),
        (
            "result",
            ["invalid"],
            "ck_ai_action_result_object",
        ),
    ],
)
def test_database_rejects_invalid_action(
    test_engine,
    committed_resources,
    field,
    value,
    constraint,
):

    selected = make_selected(
        committed_resources
    )

    with Session(test_engine) as db:

        configure_transaction(db)

        response = persist_selected_action(
            db,
            selected,
        )

        # Roll back the valid action so that the
        # unique constraint does not interfere
        # with the check constraint being tested.

        db.rollback()

    invalid_action = AIAction(
        **make_action_values(
            response,
            **{field: value},
        )
    )

    with Session(test_engine) as db:

        configure_transaction(db)

        db.add(invalid_action)

        with pytest.raises(
            IntegrityError
        ) as error:

            db.flush()

        original_error = error.value.orig

        sqlstate = (
            getattr(original_error, "sqlstate", None)
            or getattr(original_error, "pgcode", None)
        )

        assert sqlstate == "23514"

        allowed_constraints = {constraint}

        if field == "status":

            allowed_constraints.add(
                "ck_ai_action_completion_state"
            )

        actual_constraint = (
            original_error.diag.constraint_name
        )

        assert actual_constraint in allowed_constraints, (
            f"Expected one of {allowed_constraints}, "
            f"but PostgreSQL reported {actual_constraint}"
        )

        db.rollback()

    assert count_actions(
        test_engine,
        committed_resources["source_message_id"],
    ) == 0


# --------------------------------------------------
# FOREIGN KEY ENFORCEMENT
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
def test_database_rejects_missing_foreign_key(
    test_engine,
    committed_resources,
    field,
):

    selected = make_selected(
        committed_resources
    )

    with Session(test_engine) as db:

        configure_transaction(db)

        response = persist_selected_action(
            db,
            selected,
        )

        db.rollback()

    invalid_action = AIAction(
        **make_action_values(
            response,
            **{field: uuid4()},
        )
    )

    with Session(test_engine) as db:

        configure_transaction(db)

        db.add(invalid_action)

        with pytest.raises(
            IntegrityError
        ) as error:

            db.flush()

        original_error = error.value.orig

        sqlstate = (
            getattr(
                original_error,
                "sqlstate",
                None,
            )
            or getattr(
                original_error,
                "pgcode",
                None,
            )
        )

        assert sqlstate == "23503"

        db.rollback()

    assert count_actions(
        test_engine,
        committed_resources["source_message_id"],
    ) == 0
