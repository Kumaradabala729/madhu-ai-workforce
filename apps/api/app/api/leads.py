
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session
from app.models.lead_activity import LeadActivity
from app.core.security import require_admin
from app.db.session import get_db
from app.models.lead import Lead
from app.models.user import User
from app.schemas.lead import LeadCreateRequest, LeadUpdateRequest
from datetime import datetime, timezone

from app.services.lead_scoring import calculate_lead_score

router = APIRouter(
    prefix="/api/organizations/{organization_id}/leads",
    tags=["Leads"],
)


LEAD_STATUS_TRANSITIONS = {
    "new": {"contacted", "lost"},
    "contacted": {"qualified", "converted", "lost"},
    "qualified": {"contacted", "converted", "lost"},
    "converted": set(),
    "lost": {"new", "contacted"},
}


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


def validate_lead_status_transition(
    current_status: str,
    new_status: str,
) -> None:
    """Validate whether a lead can move to another status."""
    if current_status == new_status:
        return

    allowed_statuses = LEAD_STATUS_TRANSITIONS.get(current_status, set())

    if new_status not in allowed_statuses:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Cannot change lead status from '{current_status}' "
                f"to '{new_status}'"
            ),
        )


def serialize_lead(lead: Lead) -> dict:
    """Serialize a lead for API responses."""
    return {
        "id": str(lead.id),
        "organization_id": str(lead.organization_id),
        "assigned_to": (
            str(lead.assigned_to) if lead.assigned_to else None
        ),
        "name": lead.name,
        "email": lead.email,
        "phone": lead.phone,
        "contact_permission": lead.contact_permission,
        "company": lead.company,
        "status": lead.status,
        "source": lead.source,
        "notes": lead.notes,
        "score": lead.score,
        "score_category": lead.score_category,
        "score_reasons": lead.score_reasons,
        "score_calculated_at": lead.score_calculated_at,
        "created_at": lead.created_at,
        "updated_at": lead.updated_at,
    }

def serialize_lead_activity(activity: LeadActivity) -> dict:
    """Serialize a lead activity for API responses."""
    return {
        "id": str(activity.id),
        "organization_id": str(activity.organization_id),
        "lead_id": str(activity.lead_id),
        "user_id": (
            str(activity.user_id) if activity.user_id else None
        ),
        "activity_type": activity.activity_type,
        "description": activity.description,
        "metadata": activity.activity_metadata,
        "created_at": activity.created_at,
    }


def get_lead(
    db: Session,
    organization_uuid: uuid.UUID,
    lead_uuid: uuid.UUID,
    lock: bool = False,
) -> Lead:
    """Retrieve a lead belonging to the specified organization."""
    statement = select(Lead).where(
        Lead.id == lead_uuid,
        Lead.organization_id == organization_uuid,
    )

    if lock:
        statement = statement.with_for_update()
    lead = db.execute(statement).scalar_one_or_none()

    if lead is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Lead not found",
        )

    return lead


def clean_optional_text(value: Optional[str]) -> Optional[str]:
    """Trim optional text and convert empty strings to None."""
    if value is None:
        return None

    value = value.strip()
    return value or None
def refresh_lead_score(lead: Lead) -> None:
    """Recalculate and store a lead's score."""
    result = calculate_lead_score(
        email=lead.email,
        phone=lead.phone,
        company=lead.company,
        status=lead.status,
    )

    lead.score = result["score"]
    lead.score_category = result["category"]
    lead.score_reasons = result["reasons"]
    lead.score_calculated_at = datetime.now(timezone.utc)
def record_lead_activity(
    db: Session,
    organization_uuid: uuid.UUID,
    lead_uuid: uuid.UUID,
    current_user,
    activity_type: str,
    description: str,
    activity_metadata: Optional[dict] = None,
) -> None:
    """Add an activity record for a lead operation."""
    activity = LeadActivity(
        organization_id=organization_uuid,
        lead_id=lead_uuid,
        user_id=getattr(current_user, "id", None),
        activity_type=activity_type,
        description=description,
        activity_metadata=activity_metadata,
    )

    db.add(activity)

@router.post("", status_code=status.HTTP_201_CREATED)
def create_lead(
    organization_id: str,
    request: LeadCreateRequest,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Create a lead and record its creation activity."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )

    name = request.name.strip()
    lead_status = request.status
    source = request.source.strip()

    if not name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Name cannot be empty",
        )

    if not source:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Source cannot be empty",
        )

    assigned_to = validate_assigned_user(
        db,
        organization_uuid,
        request.assigned_to,
    )

    lead = Lead(
        organization_id=organization_uuid,
        assigned_to=assigned_to,
        name=name,
        email=clean_optional_text(request.email),
        phone=clean_optional_text(request.phone),
        company=clean_optional_text(request.company),
        status=lead_status,
        source=source,
        notes=clean_optional_text(request.notes),
    )
    refresh_lead_score(lead)
    try:
        db.add(lead)
        db.flush()

        record_lead_activity(
            db=db,
            organization_uuid=organization_uuid,
            lead_uuid=lead.id,
            current_user=current_user,
            activity_type="created",
            description=f"Lead '{lead.name}' was created",
            activity_metadata={
                "status": lead.status,
                "assigned_to": (
                    str(lead.assigned_to)
                    if lead.assigned_to else None
                ),
            },
        )

        db.commit()
        db.refresh(lead)

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create lead",
        )

    return {"lead": serialize_lead(lead)}


@router.get("")
def list_leads(
    organization_id: str,
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    search: Optional[str] = Query(default=None, max_length=200),
    lead_status: Optional[str] = Query(default=None, alias="status"),
    assigned_to: Optional[str] = Query(default=None),
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """List organization leads with pagination and filters."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )

    filters = [Lead.organization_id == organization_uuid]

    if lead_status is not None:
        lead_status = lead_status.strip()

        if lead_status not in LEAD_STATUS_TRANSITIONS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Invalid lead status",
            )

        filters.append(Lead.status == lead_status)

    if search is not None:
        search = search.strip()

        if search:
            search_pattern = f"%{search}%"
            filters.append(
                or_(
                    Lead.name.ilike(search_pattern),
                    Lead.email.ilike(search_pattern),
                    Lead.phone.ilike(search_pattern),
                    Lead.company.ilike(search_pattern),
                )
            )

    if assigned_to is not None:
        assigned_user_uuid = validate_assigned_user(
            db,
            organization_uuid,
            assigned_to,
        )
        filters.append(Lead.assigned_to == assigned_user_uuid)

    count_statement = (
        select(func.count())
        .select_from(Lead)
        .where(*filters)
    )

    total = db.execute(count_statement).scalar_one()

    statement = (
        select(Lead)
        .where(*filters)
        .order_by(Lead.created_at.desc(), Lead.id.desc())
        .offset((page - 1) * limit)
        .limit(limit)
    )

    leads = db.execute(statement).scalars().all()

    return {
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": (total + limit - 1) // limit,
        "leads": [serialize_lead(lead) for lead in leads],
    }


@router.get("/{lead_id}")
def retrieve_lead(
    organization_id: str,
    lead_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Retrieve one lead."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )
    lead_uuid = validate_lead_id(lead_id)

    lead = get_lead(db, organization_uuid, lead_uuid)

    return {"lead": serialize_lead(lead)}

@router.get("/{lead_id}/activities")
def list_lead_activities(
    organization_id: str,
    lead_id: str,
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """List a lead's activity history with pagination."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )
    lead_uuid = validate_lead_id(lead_id)

    # Ensure the lead belongs to this organization.
    get_lead(db, organization_uuid, lead_uuid)

    filters = [
        LeadActivity.organization_id == organization_uuid,
        LeadActivity.lead_id == lead_uuid,
    ]

    count_statement = (
        select(func.count())
        .select_from(LeadActivity)
        .where(*filters)
    )

    total = db.execute(count_statement).scalar_one()

    statement = (
        select(LeadActivity)
        .where(*filters)
        .order_by(
            LeadActivity.created_at.desc(),
            LeadActivity.id.desc(),
        )
        .offset((page - 1) * limit)
        .limit(limit)
    )

    activities = db.execute(statement).scalars().all()

    return {
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": (total + limit - 1) // limit,
        "activities": [
            serialize_lead_activity(activity)
            for activity in activities
        ],
    }


@router.patch("/{lead_id}")
def update_lead(
    organization_id: str,
    lead_id: str,
    request: LeadUpdateRequest,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Update a lead and record its activity history."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )
    lead_uuid = validate_lead_id(lead_id)

    lead = get_lead(db, organization_uuid, lead_uuid, lock=True)

    updates = request.model_dump(exclude_unset=True)

    if not updates:
        return {"lead": serialize_lead(lead)}

    for field in ("name", "source"):
        if field in updates:
            value = updates[field]

            if value is None or not value.strip():
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"{field.capitalize()} cannot be empty",
                )

            updates[field] = value.strip()

    if "status" in updates and updates["status"] is not None:
        validate_lead_status_transition(
            lead.status,
            updates["status"],
        )

    if "assigned_to" in updates:
        updates["assigned_to"] = validate_assigned_user(
            db,
            organization_uuid,
            updates["assigned_to"],
        )

    for field in ("email", "phone", "company", "notes"):
        if field in updates:
            updates[field] = clean_optional_text(updates[field])

    old_status = lead.status
    old_assigned_to = lead.assigned_to

    original_values = {
        field: getattr(lead, field)
        for field in updates
    }

    changed_fields = {
        field: value
        for field, value in updates.items()
        if original_values[field] != value
    }

    try:
        for field, value in changed_fields.items():
            setattr(lead, field, value)
        if {"email", "phone"} & changed_fields.keys() and lead.contact_permission != "blocked":
            lead.contact_permission = "unknown"
            lead.permission_reference = None

        scoring_fields = {
            "email",
            "phone",
            "company",
            "status",
        }

        if scoring_fields.intersection(changed_fields):
            refresh_lead_score(lead)

        if "status" in changed_fields:
            record_lead_activity(
                db=db,
                organization_uuid=organization_uuid,
                lead_uuid=lead_uuid,
                current_user=current_user,
                activity_type="status_changed",
                description=(
                    f"Lead status changed from '{old_status}' "
                    f"to '{lead.status}'"
                ),
                activity_metadata={
                    "old_status": old_status,
                    "new_status": lead.status,
                },
            )

        if "assigned_to" in changed_fields:
            new_assigned_to = lead.assigned_to

            if new_assigned_to is None:
                activity_type = "unassigned"
                description = f"Lead '{lead.name}' was unassigned"
            else:
                activity_type = "assigned"
                description = f"Lead '{lead.name}' was assigned"

            record_lead_activity(
                db=db,
                organization_uuid=organization_uuid,
                lead_uuid=lead_uuid,
                current_user=current_user,
                activity_type=activity_type,
                description=description,
                activity_metadata={
                    "old_assigned_to": (
                        str(old_assigned_to)
                        if old_assigned_to else None
                    ),
                    "new_assigned_to": (
                        str(new_assigned_to)
                        if new_assigned_to else None
                    ),
                },
            )

        other_changes = {
            field: value
            for field, value in changed_fields.items()
            if field not in ("status", "assigned_to")
        }

        if other_changes:
            record_lead_activity(
                db=db,
                organization_uuid=organization_uuid,
                lead_uuid=lead_uuid,
                current_user=current_user,
                activity_type="updated",
                description=f"Lead '{lead.name}' was updated",
                activity_metadata={
                    "updated_fields": list(other_changes.keys()),
                },
            )

        db.commit()
        db.refresh(lead)

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update lead",
        )

    return {"lead": serialize_lead(lead)}


@router.delete("/{lead_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_lead(
    organization_id: str,
    lead_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Delete a lead while preserving its activity history."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )
    lead_uuid = validate_lead_id(lead_id)

    lead = get_lead(db, organization_uuid, lead_uuid)

    try:
        record_lead_activity(
            db=db,
            organization_uuid=organization_uuid,
            lead_uuid=lead_uuid,
            current_user=current_user,
            activity_type="deleted",
            description=f"Lead '{lead.name}' was deleted",
            activity_metadata={
                "name": lead.name,
                "status": lead.status,
                "assigned_to": (
                    str(lead.assigned_to)
                    if lead.assigned_to else None
                ),
            },
        )

        db.delete(lead)
        db.commit()

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete lead",
        )

    return None
