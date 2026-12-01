import uuid
from datetime import date, datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.core.security import require_admin
from app.db.session import get_db
from app.models.follow_up import FollowUp
from app.models.lead import Lead
from app.models.user import User
from app.schemas.follow_up import (
    FollowUpCreateRequest,
    FollowUpUpdateRequest,
)


router = APIRouter(
    prefix="/api/organizations/{organization_id}/follow-ups",
    tags=["Follow-ups"],
)


FOLLOW_UP_TYPES = {"call", "email", "meeting", "task"}
FOLLOW_UP_STATUSES = {"pending", "completed", "cancelled"}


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


def validate_follow_up_id(follow_up_id: str) -> uuid.UUID:
    """Validate a follow-up UUID."""
    try:
        return uuid.UUID(follow_up_id)
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid follow-up ID",
        )


def validate_lead_id(lead_id: str) -> uuid.UUID:
    """Validate a lead UUID."""
    try:
        return uuid.UUID(lead_id)
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid lead ID",
        )


def validate_assigned_user(
    db: Session,
    organization_uuid: uuid.UUID,
    assigned_to: Optional[str],
) -> Optional[uuid.UUID]:
    """Validate that the assigned user belongs to the organization."""
    if assigned_to is None:
        return None

    try:
        user_uuid = uuid.UUID(assigned_to)
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid assigned user ID",
        )

    statement = select(User).where(
        User.id == user_uuid,
        User.organization_id == organization_uuid,
    )

    user = db.execute(statement).scalar_one_or_none()

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Assigned user not found in this organization",
        )

    return user_uuid


def get_lead(
    db: Session,
    organization_uuid: uuid.UUID,
    lead_uuid: uuid.UUID,
) -> Lead:
    """Retrieve a lead belonging to the specified organization."""
    statement = select(Lead).where(
        Lead.id == lead_uuid,
        Lead.organization_id == organization_uuid,
    )

    lead = db.execute(statement).scalar_one_or_none()

    if lead is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Lead not found",
        )

    return lead


def get_follow_up(
    db: Session,
    organization_uuid: uuid.UUID,
    follow_up_uuid: uuid.UUID,
) -> FollowUp:
    """Retrieve a follow-up belonging to the specified organization."""
    statement = select(FollowUp).where(
        FollowUp.id == follow_up_uuid,
        FollowUp.organization_id == organization_uuid,
    )

    follow_up = db.execute(statement).scalar_one_or_none()

    if follow_up is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Follow-up not found",
        )

    return follow_up


def validate_due_at(value: datetime) -> None:
    """Require a timezone-aware due date."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Due date must include timezone information",
        )


def serialize_follow_up(follow_up: FollowUp) -> dict:
    """Serialize a follow-up for API responses."""
    return {
        "id": str(follow_up.id),
        "organization_id": str(follow_up.organization_id),
        "lead_id": str(follow_up.lead_id),
        "assigned_to": (
            str(follow_up.assigned_to)
            if follow_up.assigned_to else None
        ),
        "title": follow_up.title,
        "description": follow_up.description,
        "follow_up_type": follow_up.follow_up_type,
        "status": follow_up.status,
        "due_at": follow_up.due_at,
        "completed_at": follow_up.completed_at,
        "created_at": follow_up.created_at,
        "updated_at": follow_up.updated_at,
    }


def ensure_pending(follow_up: FollowUp) -> None:
    """Prevent changes to completed or cancelled follow-ups."""
    if follow_up.status != "pending":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only pending follow-ups can be modified",
        )


@router.post("", status_code=status.HTTP_201_CREATED)
def create_follow_up(
    organization_id: str,
    request: FollowUpCreateRequest,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Create a follow-up for an organization lead."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    lead_uuid = validate_lead_id(request.lead_id)

    get_lead(db, organization_uuid, lead_uuid)

    validate_due_at(request.due_at)

    assigned_to = validate_assigned_user(
        db,
        organization_uuid,
        request.assigned_to,
    )

    title = request.title.strip()

    if not title:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Title cannot be empty",
        )

    follow_up = FollowUp(
        organization_id=organization_uuid,
        lead_id=lead_uuid,
        assigned_to=assigned_to,
        title=title,
        description=request.description.strip() or None
        if request.description else None,
        follow_up_type=request.follow_up_type,
        status="pending",
        due_at=request.due_at,
    )

    try:
        db.add(follow_up)
        db.commit()
        db.refresh(follow_up)

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create follow-up",
        )

    return {"follow_up": serialize_follow_up(follow_up)}



@router.get("")
def list_follow_ups(
    organization_id: str,
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    follow_up_status: Optional[str] = Query(
        default=None,
        alias="status",
    ),
    lead_id: Optional[str] = Query(default=None),
    assigned_to: Optional[str] = Query(default=None),
    overdue: bool = Query(default=False),
    due_after: Optional[datetime] = Query(default=None),
    due_before: Optional[datetime] = Query(default=None),
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """List organization follow-ups with pagination and filters."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    if due_after is not None:
        validate_due_at(due_after)

    if due_before is not None:
        validate_due_at(due_before)

    if (
        due_after is not None
        and due_before is not None
        and due_after > due_before
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="due_after must be before or equal to due_before",
        )

    filters = [
        FollowUp.organization_id == organization_uuid,
    ]

    if follow_up_status is not None:
        follow_up_status = follow_up_status.strip()

        if follow_up_status not in FOLLOW_UP_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Invalid follow-up status",
            )

        filters.append(FollowUp.status == follow_up_status)

    if lead_id is not None:
        lead_uuid = validate_lead_id(lead_id)
        get_lead(db, organization_uuid, lead_uuid)
        filters.append(FollowUp.lead_id == lead_uuid)

    if assigned_to is not None:
        assigned_user_uuid = validate_assigned_user(
            db,
            organization_uuid,
            assigned_to,
        )
        filters.append(
            FollowUp.assigned_to == assigned_user_uuid
        )

    if overdue:
        filters.append(FollowUp.status == "pending")
        filters.append(
            FollowUp.due_at < datetime.now(timezone.utc)
        )

    if due_after is not None:
        filters.append(FollowUp.due_at >= due_after)

    if due_before is not None:
        filters.append(FollowUp.due_at <= due_before)

    count_statement = (
        select(func.count())
        .select_from(FollowUp)
        .where(*filters)
    )

    total = db.execute(count_statement).scalar_one()

    statement = (
        select(FollowUp)
        .where(*filters)
        .order_by(
            FollowUp.due_at.asc(),
            FollowUp.id.asc(),
        )
        .offset((page - 1) * limit)
        .limit(limit)
    )

    follow_ups = db.execute(statement).scalars().all()

    return {
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": (total + limit - 1) // limit,
        "follow_ups": [
            serialize_follow_up(follow_up)
            for follow_up in follow_ups
        ],
    }



@router.get("/summary")
def get_follow_up_summary(
    organization_id: str,
    due_after: Optional[datetime] = Query(default=None),
    due_before: Optional[datetime] = Query(default=None),
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Return follow-up metrics and analytics for an organization."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    if due_after is not None:
        validate_due_at(due_after)

    if due_before is not None:
        validate_due_at(due_before)

    if (
        due_after is not None
        and due_before is not None
        and due_after > due_before
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="due_after must be before or equal to due_before",
        )

    now = datetime.now(timezone.utc)
    today_start = now.replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0,
    )
    tomorrow_start = today_start + timedelta(days=1)

    filters = [
        FollowUp.organization_id == organization_uuid,
    ]

    if due_after is not None:
        filters.append(FollowUp.due_at >= due_after)

    if due_before is not None:
        filters.append(FollowUp.due_at <= due_before)

    pending = FollowUp.status == "pending"

    # 1. Overall summary metrics.
    summary_statement = select(
        func.count(FollowUp.id).label("total"),
        func.count(
            case((pending, FollowUp.id))
        ).label("pending"),
        func.count(
            case((FollowUp.status == "completed", FollowUp.id))
        ).label("completed"),
        func.count(
            case((FollowUp.status == "cancelled", FollowUp.id))
        ).label("cancelled"),
        func.count(
            case(
                (
                    pending & (FollowUp.due_at < now),
                    FollowUp.id,
                )
            )
        ).label("overdue"),
        func.count(
            case(
                (
                    pending
                    & (FollowUp.due_at >= today_start)
                    & (FollowUp.due_at < tomorrow_start),
                    FollowUp.id,
                )
            )
        ).label("due_today"),
        func.count(
            case(
                (
                    pending & (FollowUp.due_at >= tomorrow_start),
                    FollowUp.id,
                )
            )
        ).label("upcoming"),
    ).where(*filters)

    summary_result = db.execute(
        summary_statement
    ).one()


    # 2. Assigned-user workload breakdown, including unassigned follow-ups.
    assigned_statement = (
        select(
            User.id,
            User.name,
            func.count(FollowUp.id).label("count"),
            func.count(
                case((FollowUp.status == "pending", FollowUp.id))
            ).label("pending"),
            func.count(
                case((FollowUp.status == "completed", FollowUp.id))
            ).label("completed"),
            func.count(
                case(
                    (
                        pending & (FollowUp.due_at < now),
                        FollowUp.id,
                    )
                )
            ).label("overdue"),
        )
        .outerjoin(
            User,
            (FollowUp.assigned_to == User.id)
            & (User.organization_id == organization_uuid),
        )
        .where(*filters)
        .group_by(User.id, User.name)
        .order_by(User.name.asc(), User.id.asc())
    )

    assigned_results = db.execute(
        assigned_statement
    ).all()

    assigned_users = []

    for row in assigned_results:
        user_pending = row.pending or 0
        user_completed = row.completed or 0
        user_overdue = row.overdue or 0
        workload = row.count or 0

        completion_denominator = user_completed + user_pending

        user_completion_rate = (
            round(
                user_completed * 100 / completion_denominator,
                2,
            )
            if completion_denominator
            else 0.0
        )

        user_overdue_rate = (
            round(
                user_overdue * 100 / user_pending,
                2,
            )
            if user_pending
            else 0.0
        )

        assigned_users.append(
            {
                "user_id": str(row.id) if row.id else None,
                "name": row.name or "Unassigned",
                "count": workload,
                "pending": user_pending,
                "completed": user_completed,
                "overdue": user_overdue,
                "completion_rate": user_completion_rate,
                "overdue_rate": user_overdue_rate,
                "workload": workload,
                "rank": None,
            }
        )

    ranked_users = [
        user
        for user in assigned_users
        if user["user_id"] is not None
        and (user["completed"] + user["pending"]) > 0
    ]

    ranked_users.sort(
        key=lambda user: (
            -user["completion_rate"],
            -user["workload"],
            user["name"].casefold(),
            user["user_id"],
        )
    )

    for rank, user in enumerate(ranked_users, start=1):
        user["rank"] = rank

    assigned_users = ranked_users + [
        user
        for user in assigned_users
        if user["user_id"] is None
        or (user["completed"] + user["pending"]) == 0
    ]


    # 3. Follow-up-type breakdown.
    type_statement = (
        select(
            FollowUp.follow_up_type,
            func.count(FollowUp.id).label("count"),
        )
        .where(*filters)
        .group_by(FollowUp.follow_up_type)
        .order_by(FollowUp.follow_up_type.asc())
    )

    type_results = db.execute(type_statement).all()

    follow_up_types = [
        {
            "follow_up_type": row.follow_up_type,
            "count": row.count,
        }
        for row in type_results
    ]

    completed_count = summary_result.completed or 0
    pending_count = summary_result.pending or 0
    overdue_count = summary_result.overdue or 0

    completion_denominator = completed_count + pending_count

    completion_rate = (
        round(
            completed_count * 100 / completion_denominator,
            2,
        )
        if completion_denominator
        else 0.0
    )

    overdue_rate = (
        round(
            overdue_count * 100 / pending_count,
            2,
        )
        if pending_count
        else 0.0
    )

    return {
        "organization_id": str(organization_uuid),
        "summary": {
            "total": summary_result.total or 0,
            "pending": summary_result.pending or 0,
            "completed": summary_result.completed or 0,
            "cancelled": summary_result.cancelled or 0,
            "overdue": summary_result.overdue or 0,
            "due_today": summary_result.due_today or 0,
            "upcoming": summary_result.upcoming or 0,
            "completion_rate": completion_rate,
            "overdue_rate": overdue_rate,
        },
        "assigned_users": assigned_users,
        "follow_up_types": follow_up_types,
    }


# --------------------------------------------------
# FOLLOW-UP PRODUCTIVITY TRENDS
# --------------------------------------------------


@router.get("/trends")
def get_follow_up_trends(
    organization_id: str,
    start_date: date = Query(...),
    end_date: date = Query(...),
    granularity: str = Query(
        default="daily",
        pattern="^(daily|weekly)$",
    ),
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Return follow-up productivity trends for an organization."""

    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    # Validate date range.
    if end_date < start_date:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="end_date must be on or after start_date",
        )

    if (end_date - start_date).days > 365:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Date range cannot exceed 366 days",
        )

    # Convert inclusive date boundaries to UTC timestamps.
    start_datetime = datetime(
        start_date.year,
        start_date.month,
        start_date.day,
        tzinfo=timezone.utc,
    )

    end_exclusive_date = end_date + timedelta(days=1)

    end_datetime = datetime(
        end_exclusive_date.year,
        end_exclusive_date.month,
        end_exclusive_date.day,
        tzinfo=timezone.utc,
    )

    now = datetime.now(timezone.utc)

    # Build zero-filled periods.
    if granularity == "daily":
        cursor = start_date
        last_period = end_date
        increment = timedelta(days=1)
    else:
        cursor = start_date - timedelta(
            days=start_date.weekday()
        )
        last_period = end_date - timedelta(
            days=end_date.weekday()
        )
        increment = timedelta(days=7)

    periods = []

    while cursor <= last_period:
        periods.append(cursor.isoformat())
        cursor += increment

    # PostgreSQL UTC period grouping.
    def period_expression(column):
        return func.date_trunc(
            granularity,
            func.timezone("UTC", column),
        )

    def period_key(value):
        if isinstance(value, datetime):
            value = value.date()

        return value.isoformat()

    def zero_filled_counts():
        return {
            period: 0
            for period in periods
        }

    # --------------------------------------------------
    # 1. FOLLOW-UPS CREATED PER PERIOD
    # --------------------------------------------------

    created_period = period_expression(
        FollowUp.created_at
    )

    created_statement = (
        select(
            created_period.label("period"),
            func.count(FollowUp.id).label("count"),
        )
        .where(
            FollowUp.organization_id == organization_uuid,
            FollowUp.created_at >= start_datetime,
            FollowUp.created_at < end_datetime,
        )
        .group_by(created_period)
        .order_by(created_period)
    )

    created_results = db.execute(
        created_statement
    ).all()

    created_counts = zero_filled_counts()

    for row in created_results:
        created_counts[period_key(row.period)] = row.count or 0

    # --------------------------------------------------
    # 2. FOLLOW-UPS COMPLETED PER PERIOD
    # --------------------------------------------------

    completed_period = period_expression(
        FollowUp.completed_at
    )

    completed_statement = (
        select(
            completed_period.label("period"),
            func.count(FollowUp.id).label("count"),
        )
        .where(
            FollowUp.organization_id == organization_uuid,
            FollowUp.status == "completed",
            FollowUp.completed_at >= start_datetime,
            FollowUp.completed_at < end_datetime,
        )
        .group_by(completed_period)
        .order_by(completed_period)
    )

    completed_results = db.execute(
        completed_statement
    ).all()

    completed_counts = zero_filled_counts()

    for row in completed_results:
        completed_counts[period_key(row.period)] = row.count or 0

    # --------------------------------------------------
    # 3. CURRENTLY OVERDUE PENDING BACKLOG
    # --------------------------------------------------

    overdue_period = period_expression(
        FollowUp.due_at
    )

    overdue_statement = (
        select(
            overdue_period.label("period"),
            func.count(FollowUp.id).label("count"),
        )
        .where(
            FollowUp.organization_id == organization_uuid,
            FollowUp.status == "pending",
            FollowUp.due_at >= start_datetime,
            FollowUp.due_at < end_datetime,
            FollowUp.due_at < now,
        )
        .group_by(overdue_period)
        .order_by(overdue_period)
    )

    overdue_results = db.execute(
        overdue_statement
    ).all()

    overdue_counts = zero_filled_counts()

    for row in overdue_results:
        overdue_counts[period_key(row.period)] = row.count or 0

    # --------------------------------------------------
    # 4. ASSIGNEE COMPLETION COMPARISON PER PERIOD
    # --------------------------------------------------

    assignee_period = period_expression(
        FollowUp.completed_at
    )

    assignee_statement = (
        select(
            User.id.label("user_id"),
            User.name.label("name"),
            assignee_period.label("period"),
            func.count(FollowUp.id).label("completed"),
        )
        .outerjoin(
            User,
            (FollowUp.assigned_to == User.id)
            & (User.organization_id == organization_uuid),
        )
        .where(
            FollowUp.organization_id == organization_uuid,
            FollowUp.status == "completed",
            FollowUp.completed_at >= start_datetime,
            FollowUp.completed_at < end_datetime,
        )
        .group_by(
            User.id,
            User.name,
            assignee_period,
        )
        .order_by(
            User.name.asc(),
            User.id.asc(),
            assignee_period.asc(),
        )
    )

    assignee_results = db.execute(
        assignee_statement
    ).all()

    assignee_data = {}

    for row in assignee_results:
        user_id = (
            str(row.user_id)
            if row.user_id
            else None
        )

        key = user_id

        if key not in assignee_data:
            assignee_data[key] = {
                "user_id": user_id,
                "name": row.name or "Unassigned",
                "total_completed": 0,
                "completed": zero_filled_counts(),
            }

        count = row.completed or 0
        period = period_key(row.period)

        assignee_data[key]["completed"][period] = count
        assignee_data[key]["total_completed"] += count

    assignee_completions = sorted(
        assignee_data.values(),
        key=lambda item: (
            item["name"].casefold(),
            item["user_id"] or "",
        ),
    )

    return {
        "organization_id": str(organization_uuid),
        "range": {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "granularity": granularity,
        },
        "periods": periods,
        "series": {
            "created": [
                {
                    "period": period,
                    "count": created_counts[period],
                }
                for period in periods
            ],
            "completed": [
                {
                    "period": period,
                    "count": completed_counts[period],
                }
                for period in periods
            ],
            "current_overdue_backlog": [
                {
                    "period": period,
                    "count": overdue_counts[period],
                }
                for period in periods
            ],
        },
        "assignee_completions": assignee_completions,
        "overdue_backlog_note": (
            "Overdue backlog represents currently pending "
            "follow-ups grouped by due date. It is not a "
            "historical snapshot of overdue counts."
        ),
    }


@router.get("/{follow_up_id}")
def retrieve_follow_up(
    organization_id: str,
    follow_up_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Retrieve one follow-up."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    follow_up_uuid = validate_follow_up_id(follow_up_id)

    follow_up = get_follow_up(
        db,
        organization_uuid,
        follow_up_uuid,
    )

    return {"follow_up": serialize_follow_up(follow_up)}


@router.patch("/{follow_up_id}")
def update_follow_up(
    organization_id: str,
    follow_up_id: str,
    request: FollowUpUpdateRequest,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Update a pending follow-up."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    follow_up_uuid = validate_follow_up_id(follow_up_id)

    follow_up = get_follow_up(
        db,
        organization_uuid,
        follow_up_uuid,
    )

    ensure_pending(follow_up)

    updates = request.model_dump(exclude_unset=True)

    if not updates:
        return {"follow_up": serialize_follow_up(follow_up)}

    if "title" in updates:
        if updates["title"] is None or not updates["title"].strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Title cannot be empty",
            )

        updates["title"] = updates["title"].strip()

    if "description" in updates:
        updates["description"] = (
            updates["description"].strip() or None
            if updates["description"] else None
        )

    if "assigned_to" in updates:
        updates["assigned_to"] = validate_assigned_user(
            db,
            organization_uuid,
            updates["assigned_to"],
        )

    if "due_at" in updates:
        if updates["due_at"] is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Due date cannot be empty",
            )

        validate_due_at(updates["due_at"])

    if "follow_up_type" in updates:
        if updates["follow_up_type"] is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Follow-up type cannot be empty",
            )

    try:
        for field, value in updates.items():
            setattr(follow_up, field, value)

        db.commit()
        db.refresh(follow_up)

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update follow-up",
        )

    return {"follow_up": serialize_follow_up(follow_up)}


@router.patch("/{follow_up_id}/complete")
def complete_follow_up(
    organization_id: str,
    follow_up_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Mark a pending follow-up as completed."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    follow_up_uuid = validate_follow_up_id(follow_up_id)

    follow_up = get_follow_up(
        db,
        organization_uuid,
        follow_up_uuid,
    )

    ensure_pending(follow_up)

    try:
        follow_up.status = "completed"
        follow_up.completed_at = datetime.now(timezone.utc)

        db.commit()
        db.refresh(follow_up)

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to complete follow-up",
        )

    return {"follow_up": serialize_follow_up(follow_up)}


@router.patch("/{follow_up_id}/cancel")
def cancel_follow_up(
    organization_id: str,
    follow_up_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Cancel a pending follow-up."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    follow_up_uuid = validate_follow_up_id(follow_up_id)

    follow_up = get_follow_up(
        db,
        organization_uuid,
        follow_up_uuid,
    )

    ensure_pending(follow_up)

    try:
        follow_up.status = "cancelled"
        follow_up.completed_at = None

        db.commit()
        db.refresh(follow_up)

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to cancel follow-up",
        )

    return {"follow_up": serialize_follow_up(follow_up)}
