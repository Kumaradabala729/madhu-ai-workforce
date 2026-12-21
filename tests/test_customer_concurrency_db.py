"""Opt-in PostgreSQL races using committed synthetic tenants and real row locks."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier
from uuid import uuid4

import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateSchema, DropSchema

from app.models.conversation import Conversation
from app.models.customer_language_confirmation import CustomerLanguageConfirmation
from app.models.customer_session import CustomerSession
from app.models.customer_voice_operation import CustomerVoiceOperation
from app.models.customer_voice_rate_limit import CustomerVoiceRateLimit
from app.models.message import Message
from app.schemas.customer_voice import CustomerVoiceGeneratedResponse
from app.schemas.voice import STTRequest
from app.services import customer_operation_service as operations
from app.services import customer_retention_service as retention
from app.services import customer_voice_rate_limit as limits
from app.services.customer_rate_limit_retention import cleanup_expired_rate_limits
from app.services.customer_credentials import CustomerAuthenticationError
from app.services.customer_language_confirmation import (
    CustomerConfirmationError,
    consume_language_confirmation,
    decline_language_confirmation,
)
from app.services.customer_session_service import (
    issue_customer_session,
    revoke_customer_session,
)
from test_action_concurrency import committed_resources, configure_transaction, test_engine


@pytest.fixture
def customer(test_engine, committed_resources):
    scope = dict(
        organization_id=committed_resources["organization_id"],
        employee_id=committed_resources["ai_employee_id"],
        conversation_id=committed_resources["conversation_id"],
    )
    with Session(test_engine) as db, db.begin():
        issued = issue_customer_session(db, **scope)
    return scope, issued


def race(engine, first, second):
    ready = Barrier(2, timeout=15)

    def execute(request):
        with Session(engine) as db, db.begin():
            configure_transaction(db)
            ready.wait()
            return request(db)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(execute, fn) for fn in (first, second)]
        return [future.result(timeout=30) for future in futures]


def operation_arguments(customer):
    scope, issued = customer
    return dict(
        **scope,
        token=issued.raw_token,
        idempotency_key=uuid4().hex,
        request=STTRequest(audio_data=b"synthetic-audio", audio_format="wav", language="te"),
    )


def test_same_key_single_owner_and_expired_lease_recovery(test_engine, customer, monkeypatch):
    args = operation_arguments(customer)

    def reserve(db):
        return operations.reserve_customer_operation(db, **args)

    results = race(test_engine, reserve, reserve)
    assert sorted(r.status for r in results) == ["processing", "reserved"]
    assert len({r.operation_id for r in results}) == 1
    owner, = [r.ownership for r in results if r.ownership is not None]

    with pytest.raises(operations.CustomerOperationConflictError):
        with Session(test_engine) as db, db.begin():
            operations.reserve_customer_operation(
                db, **{**args, "request": args["request"].model_copy(update={"language": "hi"})}
            )

    later = datetime.now(timezone.utc) + operations.OPERATION_LEASE + timedelta(seconds=1)
    monkeypatch.setattr(operations, "_utc_now", lambda: later)
    with Session(test_engine) as db, db.begin():
        assert reserve(db).status == "recovery_required"

    def recover(db):
        return operations.recover_interrupted_customer_operation(
            db, operation_id=owner.operation_id, **args
        )

    recovered = race(test_engine, recover, recover)
    assert all(r.status == "failed" and r.ownership is None for r in recovered)
    with Session(test_engine) as db, db.begin():
        assert reserve(db).status == "failed"
        with pytest.raises(operations.CustomerOperationOwnershipError):
            operations.require_operation_ownership(db, ownership=owner, token=args["token"])


def test_message_and_operation_rollback_then_replay_and_revoke(test_engine, customer):
    scope, issued = customer
    args = operation_arguments(customer)
    with Session(test_engine) as db, db.begin():
        owner = operations.reserve_customer_operation(db, **args).ownership

    def complete(db):
        message = Message(
            id=uuid4(), conversation_id=scope["conversation_id"],
            role="assistant", content="Welcome", created_at=datetime.now(timezone.utc),
        )
        db.add(message)
        db.flush()
        response = CustomerVoiceGeneratedResponse(
            conversation_id=message.conversation_id, message_id=message.id,
            message=message.content, language="te", created_at=message.created_at,
        )
        operations.complete_customer_operation(
            db, ownership=owner, token=issued.raw_token, payload=response
        )
        return response

    with pytest.raises(RuntimeError, match="simulate failed transaction"):
        with Session(test_engine) as db, db.begin():
            abandoned = complete(db)
            raise RuntimeError("simulate failed transaction")
    with Session(test_engine) as db, db.begin():
        assert db.get(Message, abandoned.message_id) is None
        assert db.get(CustomerVoiceOperation, owner.operation_id).status == "processing"
        expected = complete(db)

    def replay(db):
        return operations.replay_customer_operation(db, operation_id=owner.operation_id, **args)

    assert race(test_engine, replay, replay) == [expected, expected]
    with Session(test_engine) as db, db.begin():
        assert revoke_customer_session(db, **scope, session_id=issued.identity.session_id)
    with Session(test_engine) as db, db.begin(), pytest.raises(CustomerAuthenticationError):
        replay(db)


@pytest.mark.parametrize("second", [consume_language_confirmation, decline_language_confirmation])
def test_single_use_confirmation_race(test_engine, customer, second):
    scope, issued = customer
    now = datetime.now(timezone.utc)
    challenge = uuid4()
    with Session(test_engine) as db, db.begin():
        db.add(CustomerLanguageConfirmation(
            id=challenge, customer_session_id=issued.identity.session_id,
            proposed_language="te", expected_language_version=0,
            employee_lifecycle_version=issued.identity.employee_lifecycle_version,
            conversation_lifecycle_version=issued.identity.conversation_lifecycle_version,
            created_at=now, expires_at=now + timedelta(minutes=3),
        ))

    def attempt(fn):
        def request(db):
            try:
                with db.begin_nested():
                    fn(db, **scope, token=issued.raw_token, confirmation_id=challenge)
            except CustomerConfirmationError:
                return "rejected"
            return "confirmed" if fn is consume_language_confirmation else "declined"
        return request

    outcomes = race(test_engine, attempt(consume_language_confirmation), attempt(second))
    assert outcomes.count("rejected") == 1
    confirmed = "confirmed" in outcomes
    with Session(test_engine) as db:
        assert db.get(CustomerLanguageConfirmation, challenge).consumed_at is not None
        state = db.get(Conversation, scope["conversation_id"])
        assert state.language_version == int(confirmed)
        assert state.preferred_language == ("te" if confirmed else None)


@pytest.mark.parametrize("admit,scopes", [
    (limits.admit_customer_voice_request, {"organization", "session"}),
    (limits.admit_customer_confirmation_request, {"confirm_org", "confirm_session"}),
])
def test_quota_race_rolls_back_rejected_increment(test_engine, customer, monkeypatch, admit, scopes):
    scope, issued = customer
    ids = [scope["organization_id"], issued.identity.session_id]
    instant = datetime.now(timezone.utc)
    monkeypatch.setattr(limits, "_database_now", lambda db: instant)

    def request(db):
        try:
            with db.begin_nested():
                admit(db, organization_id=ids[0], session_id=ids[1], session_limit=1)
        except limits.CustomerRateLimitError:
            return "limited"
        return "accepted"

    counter = CustomerVoiceRateLimit
    match = counter.scope_id.in_(ids)
    try:
        assert sorted(race(test_engine, request, request)) == ["accepted", "limited"]
        with Session(test_engine) as db:
            rows = db.scalars(select(counter).where(match)).all()
            assert len(rows) == 2
            assert {row.scope for row in rows} == scopes
            assert all(row.request_count == 1 for row in rows)
    finally:
        with Session(test_engine) as db, db.begin():
            db.execute(delete(counter).where(match))


@pytest.fixture
def isolate_retention(test_engine, customer):
    # Both connections need the same rows. Keep unscoped cleanup away from
    # public tables and other test runs, even if a test fails midway.
    schema = "retention_" + uuid4().hex
    with test_engine.begin() as conn:
        conn.execute(CreateSchema(schema))
        for model in (CustomerSession, CustomerVoiceRateLimit):
            table = model.__tablename__
            conn.execute(text(
                f"CREATE TABLE {schema}.{table} (LIKE public.{table} INCLUDING ALL)"
            ))

    def isolate(db):
        configure_transaction(db)
        db.execute(text(f"SET LOCAL search_path TO {schema}, public"))
        for model in (CustomerSession, CustomerVoiceRateLimit):
            table = model.__tablename__
            assert db.scalar(text(
                f"SELECT '{table}'::regclass = '{schema}.{table}'::regclass"
            )) is True

    try:
        with Session(test_engine) as db, db.begin():
            isolate(db)
            db.execute(text(
                "INSERT INTO customer_sessions SELECT * FROM public.customer_sessions WHERE id = :id"
            ), {"id": customer[1].identity.session_id})
        yield isolate
    finally:
        with test_engine.begin() as conn:
            conn.execute(DropSchema(schema, cascade=True))


def test_retention_skips_locked_rows_then_rechecks_expiry(
    test_engine, customer, isolate_retention
):
    session_id = customer[1].identity.session_id
    now = datetime.now(timezone.utc)
    counter = CustomerVoiceRateLimit
    with Session(test_engine) as db, db.begin():
        isolate_retention(db)
        row = db.get(CustomerSession, session_id)
        row.created_at = now - timedelta(days=3)
        row.expires_at = now - timedelta(days=2)
        db.add(counter(scope="session", scope_id=session_id, window_start=60,
                       request_count=1, expires_at=now - timedelta(hours=1)))

    with Session(test_engine) as owner, owner.begin():
        isolate_retention(owner)
        locked = owner.get(CustomerSession, session_id, with_for_update=True)
        quota = owner.scalars(select(counter).with_for_update()).one()
        with Session(test_engine) as cleaner, cleaner.begin():
            isolate_retention(cleaner)
            assert retention.cleanup_expired_customer_sessions(cleaner).deleted_sessions == 0
            assert cleanup_expired_rate_limits(cleaner) == 0
        locked.expires_at = now - timedelta(hours=1)  # Still inside the grace period.
        quota.expires_at = now + timedelta(hours=1)

    with Session(test_engine) as db, db.begin():
        isolate_retention(db)
        assert retention.cleanup_expired_customer_sessions(db).deleted_sessions == 0
        assert cleanup_expired_rate_limits(db) == 0
        db.get(CustomerSession, session_id).expires_at = now - timedelta(days=2)
        db.scalars(select(counter)).one().expires_at = now - timedelta(hours=1)
        db.flush()
        assert retention.cleanup_expired_customer_sessions(db).deleted_sessions == 1
        assert cleanup_expired_rate_limits(db) == 1
    with Session(test_engine) as db:
        assert db.get(CustomerSession, session_id) is not None


def test_retention_protects_session_until_operation_expires(
    test_engine, customer, isolate_retention, monkeypatch
):
    with Session(test_engine) as db, db.begin():
        result = operations.reserve_customer_operation(db, **operation_arguments(customer))
        assert result.status == "reserved"
        expires = db.get(CustomerVoiceOperation, result.operation_id).expires_at

    # Simulate inconsistent expiry on the isolated copy only. The operation
    # in public must keep the session protected even after its grace period.
    with Session(test_engine) as db, db.begin():
        isolate_retention(db)
        row = db.get(CustomerSession, customer[1].identity.session_id)
        row.created_at -= timedelta(days=3)
        row.expires_at = datetime.now(timezone.utc) - timedelta(days=2)
        db.flush()
        assert retention.cleanup_expired_customer_sessions(db).deleted_sessions == 0
        monkeypatch.setattr(retention, "_utc_now", lambda: expires + timedelta(seconds=1))
        assert retention.cleanup_expired_customer_sessions(db).deleted_sessions == 1
