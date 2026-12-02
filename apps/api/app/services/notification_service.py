
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models.follow_up import FollowUp
from app.models.notification import Notification


NOTIFICATION_UNIQUE_CONSTRAINT = (
    "uq_notification_follow_up_user_type_due"
)

DEFAULT_UPCOMING_WINDOW = timedelta(hours=24)


def generate_follow_up_reminders(
    db: Session,
    *,
    now: Optional[datetime] = None,
    upcoming_window: timedelta = DEFAULT_UPCOMING_WINDOW,
) -> dict:
    """
    Generate upcoming and overdue notifications for assigned
    pending follow-ups.

    Upcoming: due after now and within the upcoming window.
    Overdue: due at or before now.

    PostgreSQL's unique constraint prevents duplicate reminders,
    including when multiple workers run concurrently.
    """

    if now is None:
        now = datetime.now(timezone.utc)

    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must include timezone information")

    if upcoming_window <= timedelta(0):
        raise ValueError("upcoming_window must be positive")

    window_end = now + upcoming_window

    statement = (
        select(FollowUp)
        .where(
            FollowUp.status == "pending",
            FollowUp.assigned_to.is_not(None),
            FollowUp.due_at <= window_end,
        )
        .order_by(FollowUp.due_at.asc(), FollowUp.id.asc())
    )

    follow_ups = db.execute(statement).scalars().all()

    notification_rows = []

    for follow_up in follow_ups:
        if follow_up.due_at <= now:
            notification_type = "overdue"
            title = "Overdue follow-up"
            message = (
                f'Follow-up "{follow_up.title}" is overdue.'
            )
        else:
            notification_type = "upcoming"
            title = "Upcoming follow-up"
            message = (
                f'Follow-up "{follow_up.title}" is due soon.'
            )

        notification_rows.append(
            {
                "organization_id": follow_up.organization_id,
                "user_id": follow_up.assigned_to,
                "follow_up_id": follow_up.id,
                "notification_type": notification_type,
                "title": title,
                "message": message,
                "due_at": follow_up.due_at,
            }
        )

    if not notification_rows:
        return {
            "checked_count": len(follow_ups),
            "created_count": 0,
            "upcoming_count": 0,
            "overdue_count": 0,
        }

    insert_statement = (
        insert(Notification)
        .values(notification_rows)
        .on_conflict_do_nothing(
            constraint=NOTIFICATION_UNIQUE_CONSTRAINT
        )
    )

    try:
        result = db.execute(insert_statement)
        db.commit()

    except Exception:
        db.rollback()
        raise

    created_count = result.rowcount or 0

    # The database returns only the total inserted count.
    # These counts describe eligible candidates, not necessarily
    # newly inserted rows when duplicates already exist.
    upcoming_count = sum(
        row["notification_type"] == "upcoming"
        for row in notification_rows
    )
    overdue_count = sum(
        row["notification_type"] == "overdue"
        for row in notification_rows
    )

    return {
        "checked_count": len(follow_ups),
        "created_count": created_count,
        "upcoming_count": upcoming_count,
        "overdue_count": overdue_count,
    }
