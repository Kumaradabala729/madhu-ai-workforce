
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.session import get_db
from app.models.notification import Notification


router = APIRouter(
    prefix="/api/organizations/{organization_id}/notifications",
    tags=["Notifications"],
)


def validate_organization_id(organization_id: str, current_user):
    """Validate organization ID and enforce tenant isolation."""
    try:
        organization_uuid = uuid.UUID(organization_id)
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid organization ID",
        )

    if organization_uuid != current_user.organization_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied to this organization",
        )

    return organization_uuid


def validate_notification_id(notification_id: str) -> uuid.UUID:
    """Validate a notification UUID."""
    try:
        return uuid.UUID(notification_id)
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid notification ID",
        )


def serialize_notification(notification: Notification) -> dict:
    """Serialize a notification for API responses."""
    return {
        "id": str(notification.id),
        "organization_id": str(notification.organization_id),
        "user_id": str(notification.user_id),
        "follow_up_id": str(notification.follow_up_id),
        "notification_type": notification.notification_type,
        "title": notification.title,
        "message": notification.message,
        "due_at": notification.due_at,
        "read_at": notification.read_at,
        "is_read": notification.read_at is not None,
        "created_at": notification.created_at,
    }


@router.get("")
def list_notifications(
    organization_id: str,
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    is_read: Optional[bool] = Query(default=None),
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List the authenticated user's notifications."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )

    filters = [
        Notification.organization_id == organization_uuid,
        Notification.user_id == current_user.id,
    ]

    if is_read is True:
        filters.append(Notification.read_at.is_not(None))
    elif is_read is False:
        filters.append(Notification.read_at.is_(None))

    total = db.execute(
        select(func.count())
        .select_from(Notification)
        .where(*filters)
    ).scalar_one()

    statement = (
        select(Notification)
        .where(*filters)
        .order_by(
            Notification.created_at.desc(),
            Notification.id.desc(),
        )
        .offset((page - 1) * limit)
        .limit(limit)
    )

    notifications = db.execute(statement).scalars().all()

    return {
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": (total + limit - 1) // limit,
        "notifications": [
            serialize_notification(notification)
            for notification in notifications
        ],
    }


@router.get("/unread-count")
def get_unread_notification_count(
    organization_id: str,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return the authenticated user's unread notification count."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )

    count = db.execute(
        select(func.count())
        .select_from(Notification)
        .where(
            Notification.organization_id == organization_uuid,
            Notification.user_id == current_user.id,
            Notification.read_at.is_(None),
        )
    ).scalar_one()

    return {"unread_count": count}


@router.patch("/{notification_id}/read")
def mark_notification_as_read(
    organization_id: str,
    notification_id: str,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mark one of the authenticated user's notifications as read."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )
    notification_uuid = validate_notification_id(notification_id)

    statement = select(Notification).where(
        Notification.id == notification_uuid,
        Notification.organization_id == organization_uuid,
        Notification.user_id == current_user.id,
    )

    notification = db.execute(statement).scalar_one_or_none()

    if notification is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Notification not found",
        )

    if notification.read_at is None:
        notification.read_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(notification)

    return {"notification": serialize_notification(notification)}


@router.patch("/read-all")
def mark_all_notifications_as_read(
    organization_id: str,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mark all of the authenticated user's unread notifications as read."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )

    read_at = datetime.now(timezone.utc)

    statement = (
        update(Notification)
        .where(
            Notification.organization_id == organization_uuid,
            Notification.user_id == current_user.id,
            Notification.read_at.is_(None),
        )
        .values(read_at=read_at)
    )

    result = db.execute(statement)
    db.commit()

    return {
        "message": "Unread notifications marked as read",
        "updated_count": result.rowcount or 0,
    }
