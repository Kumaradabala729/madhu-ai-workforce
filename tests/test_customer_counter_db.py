"""PostgreSQL checks against a connection-local copy of the migrated table."""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from app.models.customer_voice_rate_limit import CustomerVoiceRateLimit as Counter
from app.services.customer_rate_limit_retention import cleanup_expired_rate_limits
from app.services.customer_voice_rate_limit import (
    CustomerRateLimitError,
    admit_customer_confirmation_request,
    admit_customer_voice_request,
)
from test_action_persistence import db, test_engine


@pytest.fixture
def counters(db):
    # Never run cleanup against other test sessions' counters.
    db.execute(text(
        "CREATE TEMP TABLE customer_voice_rate_limits "
        "(LIKE public.customer_voice_rate_limits INCLUDING ALL) ON COMMIT DROP"
    ))
    assert db.scalar(text(
        "SELECT 'customer_voice_rate_limits'::regclass = "
        "'pg_temp.customer_voice_rate_limits'::regclass"
    )) is True
    return db


def test_mixed_counter_expiry_limit_and_rollback(counters):
    session = counters
    now = datetime.now(timezone.utc)
    scopes = ["organization", "session", "confirm_org", "confirm_session"]
    for i, scope in enumerate(scopes + ["confirm_session"]):
        session.add(Counter(
            scope=scope,
            scope_id=uuid4(),
            window_start=60,
            request_count=1,
            expires_at=now + timedelta(hours=i - 3.5),
        ))
    session.flush()
    active = select(Counter.scope).order_by(Counter.expires_at)

    with pytest.raises(RuntimeError, match="rollback"):
        with session.begin_nested():
            assert cleanup_expired_rate_limits(session, batch_size=3) == 3
            assert list(session.scalars(active)) == ["confirm_session"] * 2
            raise RuntimeError("rollback")

    assert list(session.scalars(active)) == scopes + ["confirm_session"]
    assert cleanup_expired_rate_limits(session) == 4
    assert list(session.scalars(active)) == ["confirm_session"]
    assert cleanup_expired_rate_limits(session) == 0


def test_unknown_scope_rejected_by_migrated_constraint(counters):
    with pytest.raises(IntegrityError) as error:
        with counters.begin_nested():
            counters.add(Counter(
                scope="unknown",
                scope_id=uuid4(),
                window_start=60,
                request_count=1,
                expires_at=datetime.now(timezone.utc),
            ))
            counters.flush()
    assert error.value.orig.diag.constraint_name == "ck_customer_voice_rate_scope"


def test_confirmation_quota_rollback_preserves_voice_counters(counters, monkeypatch):
    # Pin the time so a minute boundary cannot reset the quota mid-test.
    instant = datetime.now(timezone.utc)
    monkeypatch.setattr(
        "app.services.customer_voice_rate_limit._database_now", lambda db: instant
    )
    scope = dict(organization_id=uuid4(), session_id=uuid4(), session_limit=1)
    admit_customer_voice_request(counters, **scope)
    admit_customer_confirmation_request(counters, **scope)
    with pytest.raises(CustomerRateLimitError):
        with counters.begin_nested():
            admit_customer_confirmation_request(counters, **scope)

    assert dict(counters.execute(select(Counter.scope, Counter.request_count)).all()) == {
        "organization": 1,
        "session": 1,
        "confirm_org": 1,
        "confirm_session": 1,
    }
