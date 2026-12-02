
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

import pytest

from app.services.notification_service import (
    generate_follow_up_reminders,
)


ORG_ID = UUID("efdfb6e6-0184-4ff6-9bbb-6a99a57b1fc8")
USER_ID = UUID("f00ccf60-0f09-47ba-ae67-2c7eb2b0d245")

FOLLOW_UP_ID_1 = UUID("33333333-3333-4333-8333-333333333331")
FOLLOW_UP_ID_2 = UUID("33333333-3333-4333-8333-333333333332")
FOLLOW_UP_ID_3 = UUID("33333333-3333-4333-8333-333333333333")

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)


def make_follow_up(
    *,
    follow_up_id=FOLLOW_UP_ID_1,
    due_at=None,
    assigned_to=USER_ID,
    status="pending",
    title="Contact lead",
):
    return SimpleNamespace(
        id=follow_up_id,
        organization_id=ORG_ID,
        assigned_to=assigned_to,
        due_at=due_at or NOW + timedelta(hours=2),
        status=status,
        title=title,
    )


def setup_db(follow_ups, created_count=0):
    db = MagicMock()

    select_result = MagicMock()
    select_result.scalars.return_value.all.return_value = follow_ups

    insert_result = MagicMock()
    insert_result.rowcount = created_count

    db.execute.side_effect = [select_result, insert_result]

    return db


def test_generates_upcoming_reminder():
    follow_up = make_follow_up(
        due_at=NOW + timedelta(hours=3)
    )
    db = setup_db([follow_up], created_count=1)

    result = generate_follow_up_reminders(db, now=NOW)

    assert result == {
        "checked_count": 1,
        "created_count": 1,
        "upcoming_count": 1,
        "overdue_count": 0,
    }

    assert db.execute.call_count == 2
    db.commit.assert_called_once()
    db.rollback.assert_not_called()


def test_generates_overdue_reminder():
    follow_up = make_follow_up(
        due_at=NOW - timedelta(hours=2)
    )
    db = setup_db([follow_up], created_count=1)

    result = generate_follow_up_reminders(db, now=NOW)

    assert result["created_count"] == 1
    assert result["upcoming_count"] == 0
    assert result["overdue_count"] == 1

    db.commit.assert_called_once()


def test_generates_upcoming_and_overdue_reminders_together():
    upcoming = make_follow_up(
        follow_up_id=FOLLOW_UP_ID_1,
        due_at=NOW + timedelta(hours=4),
    )
    overdue = make_follow_up(
        follow_up_id=FOLLOW_UP_ID_2,
        due_at=NOW - timedelta(hours=1),
    )

    db = setup_db([upcoming, overdue], created_count=2)

    result = generate_follow_up_reminders(db, now=NOW)

    assert result["checked_count"] == 2
    assert result["created_count"] == 2
    assert result["upcoming_count"] == 1
    assert result["overdue_count"] == 1


def test_does_not_generate_reminders_when_no_follow_ups_exist():
    db = MagicMock()

    select_result = MagicMock()
    select_result.scalars.return_value.all.return_value = []

    db.execute.return_value = select_result

    result = generate_follow_up_reminders(db, now=NOW)

    assert result == {
        "checked_count": 0,
        "created_count": 0,
        "upcoming_count": 0,
        "overdue_count": 0,
    }

    db.execute.assert_called_once()
    db.commit.assert_not_called()


def test_duplicate_reminders_are_ignored_by_database():
    follow_up = make_follow_up()
    db = setup_db([follow_up], created_count=0)

    result = generate_follow_up_reminders(db, now=NOW)

    assert result["created_count"] == 0
    db.commit.assert_called_once()


def test_database_failure_rolls_back():
    follow_up = make_follow_up()

    db = MagicMock()
    select_result = MagicMock()
    select_result.scalars.return_value.all.return_value = [follow_up]

    db.execute.side_effect = [
        select_result,
        Exception("Database failure"),
    ]

    with pytest.raises(Exception, match="Database failure"):
        generate_follow_up_reminders(db, now=NOW)

    db.rollback.assert_called_once()
    db.commit.assert_not_called()


def test_rejects_timezone_naive_now():
    db = MagicMock()

    with pytest.raises(ValueError, match="timezone"):
        generate_follow_up_reminders(
            db,
            now=datetime(2026, 12, 2, 12, 0),
        )

    db.execute.assert_not_called()


def test_rejects_non_positive_upcoming_window():
    db = MagicMock()

    with pytest.raises(ValueError, match="positive"):
        generate_follow_up_reminders(
            db,
            now=NOW,
            upcoming_window=timedelta(0),
        )

    db.execute.assert_not_called()
