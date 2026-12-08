import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.core.security import require_admin
from app.db.session import get_db
from app.models.knowledge_entry import KnowledgeEntry
from app.schemas.knowledge_entry import (
    KnowledgeCategory,
    KnowledgeStatus,
    KnowledgeEntryCreateRequest,
    KnowledgeEntryUpdateRequest,
)


router = APIRouter(
    prefix="/api/organizations/{organization_id}/knowledge-base",
    tags=["Knowledge Base"],
)


def validate_organization_id(
    organization_id: str,
    current_user,
) -> uuid.UUID:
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


def validate_entry_id(entry_id: str) -> uuid.UUID:
    """Validate a knowledge entry UUID."""
    try:
        return uuid.UUID(entry_id)
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid knowledge entry ID",
        )


def serialize_entry(entry: KnowledgeEntry) -> dict:
    """Serialize a knowledge entry for API responses."""
    return {
        "id": str(entry.id),
        "organization_id": str(entry.organization_id),
        "title": entry.title,
        "category": entry.category,
        "content": entry.content,
        "language": entry.language,
        "source": entry.source,
        "status": entry.status,
        "created_at": entry.created_at,
        "updated_at": entry.updated_at,
    }


def get_entry(
    db: Session,
    organization_uuid: uuid.UUID,
    entry_uuid: uuid.UUID,
) -> KnowledgeEntry:
    """Retrieve a knowledge entry within its organization."""
    statement = select(KnowledgeEntry).where(
        KnowledgeEntry.id == entry_uuid,
        KnowledgeEntry.organization_id == organization_uuid,
    )

    entry = db.execute(statement).scalar_one_or_none()

    if entry is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge entry not found",
        )

    return entry


def validate_required_text(
    value: Optional[str],
    field_name: str,
    min_length: int = 1,
) -> str:
    """Reject null, blank and excessively short required values."""
    if value is None or len(value.strip()) < min_length:
        raise HTTPException(
            status_code=422,
            detail=(
                f"{field_name} must contain at least "
                f"{min_length} non-padding character(s)"
            ),
        )

    return value.strip()


def normalize_source(value: Optional[str]) -> Optional[str]:
    """Normalize optional source information."""
    if value is None:
        return None

    return value.strip() or None


def save_entry(
    db: Session,
    entry: KnowledgeEntry,
) -> None:
    """Commit a knowledge entry and handle database failures."""
    try:
        db.commit()
        db.refresh(entry)
    except Exception:
        db.rollback()

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save knowledge entry",
        )
@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
)
def create_knowledge_entry(
    organization_id: str,
    request: KnowledgeEntryCreateRequest,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Create a draft knowledge entry."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    title = validate_required_text(
        request.title,
        "Title",
    )

    content = validate_required_text(
        request.content,
        "Content",
    )

    language = validate_required_text(
        request.language,
        "Language",
        min_length=2,
    )

    entry = KnowledgeEntry(
        organization_id=organization_uuid,
        title=title,
        category=request.category,
        content=content,
        language=language,
        source=normalize_source(request.source),
        status="draft",
    )

    db.add(entry)
    save_entry(db, entry)

    return {
        "entry": serialize_entry(entry),
    }
@router.get("")
def list_knowledge_entries(
    organization_id: str,
    category: Optional[KnowledgeCategory] = Query(default=None),
    entry_status: Optional[KnowledgeStatus] = Query(
        default=None,
        alias="status",
    ),
    language: Optional[str] = Query(
        default=None,
        min_length=2,
        max_length=20,
    ),
    search: Optional[str] = Query(
        default=None,
        max_length=200,
    ),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """List knowledge entries with filtering and pagination."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    filters = [
        KnowledgeEntry.organization_id == organization_uuid,
    ]

    if category is not None:
        filters.append(
            KnowledgeEntry.category == category
        )

    if entry_status is not None:
        filters.append(
            KnowledgeEntry.status == entry_status
        )

    if language is not None:
        normalized_language = validate_required_text(
            language,
            "Language",
            min_length=2,
        )

        filters.append(
            func.lower(KnowledgeEntry.language)
            == normalized_language.lower()
        )

    if search is not None and search.strip():
        search_term = search.strip()

        filters.append(
            or_(
                KnowledgeEntry.title.icontains(
                    search_term,
                    autoescape=True,
                ),
                KnowledgeEntry.content.icontains(
                    search_term,
                    autoescape=True,
                ),
            )
        )

    count_statement = (
        select(func.count(KnowledgeEntry.id))
        .where(*filters)
    )

    total = db.execute(
        count_statement
    ).scalar_one()

    statement = (
        select(KnowledgeEntry)
        .where(*filters)
        .order_by(
            KnowledgeEntry.created_at.desc(),
            KnowledgeEntry.id.desc(),
        )
        .offset((page - 1) * limit)
        .limit(limit)
    )

    entries = db.execute(
        statement
    ).scalars().all()

    total_pages = (total + limit - 1) // limit

    return {
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": total_pages,
        "has_next": page < total_pages,
        "has_previous": page > 1,
        "entries": [
            serialize_entry(entry)
            for entry in entries
        ],
    }
@router.get("/{entry_id}")
def retrieve_knowledge_entry(
    organization_id: str,
    entry_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Retrieve a single organization-scoped knowledge entry."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    entry_uuid = validate_entry_id(entry_id)

    entry = get_entry(
        db,
        organization_uuid,
        entry_uuid,
    )

    return {
        "entry": serialize_entry(entry),
    }
@router.patch("/{entry_id}")
def update_knowledge_entry(
    organization_id: str,
    entry_id: str,
    request: KnowledgeEntryUpdateRequest,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Update an existing knowledge entry."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    entry_uuid = validate_entry_id(entry_id)

    entry = get_entry(
        db,
        organization_uuid,
        entry_uuid,
    )

    updates = request.model_dump(exclude_unset=True)

    if not updates:
        return {
            "entry": serialize_entry(entry),
        }

    if entry.status == "archived":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Restore the archived knowledge entry before updating",
        )

    if "title" in updates:
        updates["title"] = validate_required_text(
            updates["title"],
            "Title",
        )

    if "content" in updates:
        updates["content"] = validate_required_text(
            updates["content"],
            "Content",
        )

    if "language" in updates:
        updates["language"] = validate_required_text(
            updates["language"],
            "Language",
            min_length=2,
        )

    if "category" in updates:
        if updates["category"] is None:
            raise HTTPException(
                status_code=422,
                detail="Category cannot be null",
            )

    if "source" in updates:
        updates["source"] = normalize_source(
            updates["source"]
        )

    for field, value in updates.items():
        setattr(entry, field, value)

    save_entry(db, entry)

    return {
        "entry": serialize_entry(entry),
    }
@router.delete("/{entry_id}")
def delete_knowledge_entry(
    organization_id: str,
    entry_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Delete a draft or archived knowledge entry."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    entry_uuid = validate_entry_id(entry_id)

    entry = get_entry(
        db,
        organization_uuid,
        entry_uuid,
    )

    if entry.status == "active":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Archive the active knowledge entry before deleting",
        )

    try:
        db.delete(entry)
        db.commit()

    except Exception:
        db.rollback()

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete knowledge entry",
        )

    return {
        "message": "Knowledge entry deleted successfully",
    }
def change_entry_status(
    db: Session,
    entry: KnowledgeEntry,
    expected_status: str,
    new_status: str,
) -> dict:
    """Validate and execute a knowledge entry status transition."""
    if entry.status != expected_status:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Cannot change knowledge entry status "
                f"from {entry.status} to {new_status}"
            ),
        )

    if new_status == "active":
        validate_required_text(entry.title, "Title")
        validate_required_text(entry.content, "Content")
        validate_required_text(
            entry.language,
            "Language",
            min_length=2,
        )

    entry.status = new_status

    save_entry(db, entry)

    return {
        "entry": serialize_entry(entry),
    }
@router.post("/{entry_id}/activate")
def activate_knowledge_entry(
    organization_id: str,
    entry_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Publish a draft knowledge entry."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    entry_uuid = validate_entry_id(entry_id)

    entry = get_entry(
        db,
        organization_uuid,
        entry_uuid,
    )

    return change_entry_status(
        db,
        entry,
        expected_status="draft",
        new_status="active",
    )
@router.post("/{entry_id}/archive")
def archive_knowledge_entry(
    organization_id: str,
    entry_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Archive an active knowledge entry."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    entry_uuid = validate_entry_id(entry_id)

    entry = get_entry(
        db,
        organization_uuid,
        entry_uuid,
    )

    return change_entry_status(
        db,
        entry,
        expected_status="active",
        new_status="archived",
    )
@router.post("/{entry_id}/restore")
def restore_knowledge_entry(
    organization_id: str,
    entry_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Restore an archived knowledge entry."""
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    entry_uuid = validate_entry_id(entry_id)

    entry = get_entry(
        db,
        organization_uuid,
        entry_uuid,
    )

    return change_entry_status(
        db,
        entry,
        expected_status="archived",
        new_status="active",
    )