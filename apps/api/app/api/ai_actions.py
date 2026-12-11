
import logging

from typing import Optional
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)

from sqlalchemy.orm import Session

from app.core.security import require_admin

from app.db.session import get_db

from app.schemas.ai_action import (
    ActionStatus,
    ActionType,
    ActionPriority,
    AIActionResponse,
    AIActionListResponse,
    DEFAULT_ACTION_PAGE_SIZE,
    MAX_ACTION_PAGE_SIZE,
)

from app.services.action_retrieval import (
    ActionRetrievalError,
    ActionSortOrder,
    MAX_ACTION_PAGE,
    list_ai_actions,
    get_ai_action,
)

from app.services.action_persistence import (
    ActionResourceNotFoundError,
    ActionDataIntegrityError,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix=(
        "/api/organizations/{organization_id}"
        "/ai-employees/{employee_id}/actions"
    ),
    tags=["AI Actions"],
)


# --------------------------------------------------
# IDENTIFIER VALIDATION
# --------------------------------------------------


def validate_action_api_uuid(
    value: str,
    field_name: str,
) -> UUID:

    try:

        identifier = UUID(value)

    except (
        ValueError,
        TypeError,
        AttributeError,
    ):

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {field_name}",
        ) from None

    if identifier.int == 0:

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {field_name}",
        )

    return identifier


# --------------------------------------------------
# ORGANIZATION AUTHORIZATION
# --------------------------------------------------


def authorize_action_organization(
    organization_id: str,
    current_user,
) -> UUID:

    organization_uuid = validate_action_api_uuid(
        organization_id,
        "organization ID",
    )

    try:

        user_organization_id = UUID(
            str(current_user.organization_id)
        )

    except (
        ValueError,
        TypeError,
        AttributeError,
    ):

        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied for this organization",
        ) from None

    if user_organization_id != organization_uuid:

        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied for this organization",
        )

    return organization_uuid


# --------------------------------------------------
# SAFE SERVICE ERROR HANDLING
# --------------------------------------------------


def handle_action_retrieval_error(
    error: Exception,
) -> None:

    if isinstance(
        error,
        ActionResourceNotFoundError,
    ):

        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from None

    if isinstance(
        error,
        ActionRetrievalError,
    ):

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        ) from None

    if isinstance(
        error,
        ActionDataIntegrityError,
    ):

        logger.error(
            "Stored AI action validation failed"
        )

        raise HTTPException(
            status_code=(
                status.HTTP_500_INTERNAL_SERVER_ERROR
            ),
            detail="Unable to retrieve AI actions",
        ) from None

    logger.error(
        "AI action retrieval failed: error_type=%s",
        type(error).__name__,
    )

    raise HTTPException(
        status_code=(
            status.HTTP_500_INTERNAL_SERVER_ERROR
        ),
        detail="Unable to retrieve AI actions",
    ) from None


# --------------------------------------------------
# LIST AI ACTIONS
# --------------------------------------------------


@router.get(
    "",
    response_model=AIActionListResponse,
    status_code=status.HTTP_200_OK,
)
def list_actions(
    organization_id: str,
    employee_id: str,
    page: int = Query(
        default=1,
        ge=1,
        le=MAX_ACTION_PAGE,
    ),
    limit: int = Query(
        default=DEFAULT_ACTION_PAGE_SIZE,
        ge=1,
        le=MAX_ACTION_PAGE_SIZE,
    ),
    action_status: Optional[ActionStatus] = Query(
        default=None,
        alias="status",
    ),
    action_type: Optional[ActionType] = Query(
        default=None,
    ),
    priority: Optional[ActionPriority] = Query(
        default=None,
    ),
    conversation_id: Optional[str] = Query(
        default=None,
    ),
    sort_order: ActionSortOrder = Query(
        default="newest",
    ),
    db: Session = Depends(get_db),
    current_user=Depends(require_admin),
) -> AIActionListResponse:
    """
    Retrieve paginated AI actions for an employee.

    Requires administrator access within the
    requested organization.

    Historical actions remain accessible when
    employees are paused or conversations are closed.
    """

    organization_uuid = authorize_action_organization(
        organization_id,
        current_user,
    )

    employee_uuid = validate_action_api_uuid(
        employee_id,
        "AI employee ID",
    )

    conversation_uuid = None

    if conversation_id is not None:

        conversation_uuid = validate_action_api_uuid(
            conversation_id,
            "conversation ID",
        )

    try:

        return list_ai_actions(
            db,
            organization_id=organization_uuid,
            employee_id=employee_uuid,
            page=page,
            limit=limit,
            status=action_status,
            action_type=action_type,
            priority=priority,
            conversation_id=conversation_uuid,
            sort_order=sort_order,
        )

    except HTTPException:

        raise

    except Exception as error:

        handle_action_retrieval_error(error)


# --------------------------------------------------
# RETRIEVE SINGLE AI ACTION
# --------------------------------------------------


@router.get(
    "/{action_id}",
    response_model=AIActionResponse,
    status_code=status.HTTP_200_OK,
)
def retrieve_action(
    organization_id: str,
    employee_id: str,
    action_id: str,
    db: Session = Depends(get_db),
    current_user=Depends(require_admin),
) -> AIActionResponse:
    """
    Retrieve one tenant-scoped AI action.

    Actions belonging to another organization
    or employee are not exposed.
    """

    organization_uuid = authorize_action_organization(
        organization_id,
        current_user,
    )

    employee_uuid = validate_action_api_uuid(
        employee_id,
        "AI employee ID",
    )

    action_uuid = validate_action_api_uuid(
        action_id,
        "action ID",
    )

    try:

        return get_ai_action(
            db,
            organization_id=organization_uuid,
            employee_id=employee_uuid,
            action_id=action_uuid,
        )

    except HTTPException:

        raise

    except Exception as error:

        handle_action_retrieval_error(error)
