
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import require_admin
from app.db.session import get_db
from app.models.ai_employee import AIEmployee
from app.schemas.ai_employee import (
    AIEmployeeCreateRequest,
    AIEmployeeUpdateRequest,
)
from app.services.ai_employee_config import (
    validate_language_configuration,
)
router = APIRouter(
    prefix="/api/organizations/{organization_id}/ai-employees",
    tags=["AI Employees"],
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


def validate_employee_id(employee_id: str) -> uuid.UUID:
    """Validate an AI employee UUID."""
    try:
        return uuid.UUID(employee_id)
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid AI employee ID",
        )


def serialize_employee(employee: AIEmployee) -> dict:
    """Serialize an AI employee for API responses."""
    return {
        "id": str(employee.id),
        "organization_id": str(employee.organization_id),
        "name": employee.name,
        "role": employee.role,
        "description": employee.description,
        "language": employee.language,
        "voice_preference": employee.voice_preference,
        "status": employee.status,
        "personality": employee.personality,
        "system_prompt": employee.system_prompt,
        "responsibilities": employee.responsibilities,
        "communication_tone": employee.communication_tone,
        "secondary_language": employee.secondary_language,
        "behavioral_rules": employee.behavioral_rules,
    }


def get_employee(
    db: Session,
    organization_uuid: uuid.UUID,
    employee_uuid: uuid.UUID,
) -> AIEmployee:
    """Retrieve an employee within the specified organization."""
    statement = select(AIEmployee).where(
        AIEmployee.id == employee_uuid,
        AIEmployee.organization_id == organization_uuid,
    )

    employee = db.execute(statement).scalar_one_or_none()

    if employee is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="AI employee not found",
        )

    return employee

def validate_activation_requirements(
    employee: AIEmployee,
    updates: dict = None,
):
    """Validate the effective configuration required for activation."""
    updates = updates if updates is not None else {}

    required_fields = {
        "name": employee.name,
        "role": employee.role,
        "language": employee.language,
        "personality": employee.personality,
        "system_prompt": employee.system_prompt,
        "responsibilities": employee.responsibilities,
    }

    effective_fields = {
        field: updates.get(field, value)
        for field, value in required_fields.items()
    }

    missing_fields = [
        field
        for field, value in effective_fields.items()
        if value is None or not value.strip()
    ]

    if missing_fields:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "message": (
                    "Complete the employee configuration "
                    "before activation"
                ),
                "missing_fields": missing_fields,
            },
        )


def change_employee_status(
    db: Session,
    employee: AIEmployee,
    expected_status: str,
    new_status: str,
):
    """Validate and update an AI employee's lifecycle status."""
    if employee.status != expected_status:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Cannot change status from '{employee.status}' "
                f"to '{new_status}'"
            ),
        )

    if new_status == "active":
        validate_activation_requirements(employee)

    try:
        employee.status = new_status
        db.commit()
        db.refresh(employee)
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to change AI employee status",
        )

    return {"employee": serialize_employee(employee)}
@router.post("", status_code=status.HTTP_201_CREATED)
def create_ai_employee(
    organization_id: str,
    request: AIEmployeeCreateRequest,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Create a draft AI employee."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )

    name = request.name.strip()
    role = request.role.strip()
    language = request.language.strip()

    if not name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Name cannot be empty",
        )

    if not role:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Role cannot be empty",
        )

    if not language:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Language cannot be empty",
        )

    description = (
        request.description.strip()
        if request.description is not None
        else None
    )

    personality = (
        request.personality.strip()
        if request.personality is not None
        else None
    )

    system_prompt = (
        request.system_prompt.strip()
        if request.system_prompt is not None
        else None
    )

    responsibilities = (
        request.responsibilities.strip()
        if request.responsibilities is not None
        else None
    )
    communication_tone = (
        request.communication_tone.strip() or None
        if request.communication_tone is not None
        else None
    )

    secondary_language = (
        request.secondary_language.strip() or None
        if request.secondary_language is not None
        else None
    )

    behavioral_rules = (
        request.behavioral_rules.strip() or None
        if request.behavioral_rules is not None
        else None
    )

    try:
        validate_language_configuration(
            primary_language=language,
            secondary_language=secondary_language,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    employee = AIEmployee(
        voice_preference=request.voice_preference,
        organization_id=organization_uuid,
        name=name,
        role=role,
        description=description,
        language=language,
        status="draft",
        personality=personality,
        system_prompt=system_prompt,
        responsibilities=responsibilities,
        communication_tone=communication_tone,
        secondary_language=secondary_language,
        behavioral_rules=behavioral_rules,
    )

    try:
        db.add(employee)
        db.commit()
        db.refresh(employee)
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create AI employee",
        )

    return {"employee": serialize_employee(employee)}


@router.get("")
def list_ai_employees(
    organization_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """List AI employees belonging to the current organization."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )

    statement = (
        select(AIEmployee)
        .where(AIEmployee.organization_id == organization_uuid)
        .order_by(AIEmployee.name, AIEmployee.id)
    )

    employees = db.execute(statement).scalars().all()
    serialized_employees = [
        serialize_employee(employee) for employee in employees
    ]

    return {
        "total": len(serialized_employees),
        "employees": serialized_employees,
    }


@router.get("/{employee_id}")
def retrieve_ai_employee(
    organization_id: str,
    employee_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Retrieve one AI employee."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )
    employee_uuid = validate_employee_id(employee_id)

    employee = get_employee(
        db, organization_uuid, employee_uuid
    )

    return {"employee": serialize_employee(employee)}

@router.post("/{employee_id}/activate")
def activate_ai_employee(
    organization_id: str,
    employee_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Activate a fully configured draft AI employee."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )
    employee_uuid = validate_employee_id(employee_id)

    employee = get_employee(
        db, organization_uuid, employee_uuid
    )

    return change_employee_status(
        db, employee, "draft", "active"
    )


@router.post("/{employee_id}/pause")
def pause_ai_employee(
    organization_id: str,
    employee_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Pause an active AI employee."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )
    employee_uuid = validate_employee_id(employee_id)

    employee = get_employee(
        db, organization_uuid, employee_uuid
    )

    return change_employee_status(
        db, employee, "active", "paused"
    )


@router.post("/{employee_id}/reactivate")
def reactivate_ai_employee(
    organization_id: str,
    employee_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Reactivate a paused AI employee."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )
    employee_uuid = validate_employee_id(employee_id)

    employee = get_employee(
        db, organization_uuid, employee_uuid
    )

    return change_employee_status(
        db, employee, "paused", "active"
    )


@router.patch("/{employee_id}")
def update_ai_employee(
    organization_id: str,
    employee_id: str,
    request: AIEmployeeUpdateRequest,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    """Update an AI employee's configuration."""
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )
    employee_uuid = validate_employee_id(employee_id)

    employee = get_employee(
        db, organization_uuid, employee_uuid
    )

    updates = request.model_dump(exclude_unset=True)

    if not updates:
        return {"employee": serialize_employee(employee)}

    if "status" in updates:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Use lifecycle endpoints to change employee status",
        )

    for field in ("name", "role", "language"):
        if field in updates:
            value = updates[field]

            if value is None or not value.strip():
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=f"{field.capitalize()} cannot be empty",
                )

            updates[field] = value.strip()

    text_fields = (
        "description",
        "personality",
        "system_prompt",
        "responsibilities",
    )

    for field in text_fields:
        if field in updates and updates[field] is not None:
            updates[field] = updates[field].strip()

    optional_configuration_fields = (
        "communication_tone",
        "secondary_language",
        "behavioral_rules",
    )

    for field in optional_configuration_fields:
        if field in updates and updates[field] is not None:
            updates[field] = updates[field].strip() or None
    if "language" in updates or "secondary_language" in updates:
        try:
            validate_language_configuration(
                primary_language=updates.get(
                    "language",
                    employee.language,
                ),
                secondary_language=updates.get(
                    "secondary_language",
                    employee.secondary_language,
                ),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
    if employee.status == "active":
        validate_activation_requirements(
            employee,
            updates=updates,
        )
    try:
        for field, value in updates.items():
            setattr(employee, field, value)

        db.commit()
        db.refresh(employee)
    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update AI employee",
        )

    return {"employee": serialize_employee(employee)}
