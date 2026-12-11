
from typing import Literal, Optional, get_args
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, aliased
from app.models.ai_action import AIAction
from app.models.ai_employee import AIEmployee
from app.models.conversation import Conversation
from app.models.message import Message

from app.schemas.ai_action import (
    ActionType,
    ActionPriority,
    ActionStatus,
    AIActionResponse,
    AIActionPagination,
    AIActionListResponse,
    DEFAULT_ACTION_PAGE_SIZE,
    MAX_ACTION_PAGE_SIZE,
)

from app.services.action_persistence import (
    ActionResourceNotFoundError,
    ActionDataIntegrityError,
    serialize_ai_action,
)


ActionSortOrder = Literal[
    "newest",
    "oldest",
]

MAX_ACTION_PAGE = 100000


# --------------------------------------------------
# RETRIEVAL ERRORS
# --------------------------------------------------


class ActionRetrievalError(ValueError):
    """Invalid action retrieval request."""


# --------------------------------------------------
# INPUT VALIDATION
# --------------------------------------------------


def validate_retrieval_identifier(
    value: UUID,
    field_name: str,
) -> UUID:

    if (
        not isinstance(value, UUID)
        or value.int == 0
    ):

        raise ActionRetrievalError(
            f"Invalid {field_name}"
        )

    return value


def validate_action_pagination(
    page: int,
    limit: int,
) -> None:

    if (
        type(page) is not int
        or page < 1
        or page > MAX_ACTION_PAGE
    ):

        raise ActionRetrievalError(
            "Invalid action page"
        )

    if (
        type(limit) is not int
        or limit < 1
        or limit > MAX_ACTION_PAGE_SIZE
    ):

        raise ActionRetrievalError(
            "Invalid action page limit"
        )


def validate_action_filters(
    *,
    status: Optional[ActionStatus],
    action_type: Optional[ActionType],
    priority: Optional[ActionPriority],
    sort_order: ActionSortOrder,
) -> None:

    filters = (
        ("status", status, ActionStatus),
        ("action type", action_type, ActionType),
        ("priority", priority, ActionPriority),
    )

    for name, value, allowed_type in filters:

        if value is None:

            continue

        if (
            not isinstance(value, str)
            or value not in get_args(allowed_type)
        ):

            raise ActionRetrievalError(
                f"Invalid action {name}"
            )

    if (
        not isinstance(sort_order, str)
        or sort_order not in get_args(
            ActionSortOrder
        )
    ):

        raise ActionRetrievalError(
            "Invalid action sort order"
        )


# --------------------------------------------------
# TENANT RESOURCE VALIDATION
# --------------------------------------------------


def validate_retrieval_employee(
    db: Session,
    organization_id: UUID,
    employee_id: UUID,
) -> None:

    validate_retrieval_identifier(
        organization_id,
        "organization ID",
    )

    validate_retrieval_identifier(
        employee_id,
        "AI employee ID",
    )

    statement = (
        select(AIEmployee.id)
        .where(
            AIEmployee.id == employee_id,
            AIEmployee.organization_id
            == organization_id,
        )
    )

    employee = db.execute(
        statement
    ).scalar_one_or_none()

    if employee is None:

        raise ActionResourceNotFoundError(
            "AI employee not found"
        )


def validate_retrieval_conversation(
    db: Session,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
) -> None:

    validate_retrieval_identifier(
        conversation_id,
        "conversation ID",
    )

    statement = (
        select(Conversation.id)
        .where(
            Conversation.id == conversation_id,
            Conversation.organization_id
            == organization_id,
            Conversation.ai_employee_id
            == employee_id,
        )
    )

    conversation = db.execute(
        statement
    ).scalar_one_or_none()

    if conversation is None:

        raise ActionResourceNotFoundError(
            "Conversation not found"
        )


# --------------------------------------------------
# TENANT-SCOPED ACTION QUERY
# --------------------------------------------------


def build_scoped_action_query(
    organization_id: UUID,
    employee_id: UUID,
):

    validate_retrieval_identifier(
        organization_id,
        "organization ID",
    )

    validate_retrieval_identifier(
        employee_id,
        "AI employee ID",
    )

    return (
        select(AIAction)
        .join(
            AIEmployee,
            AIEmployee.id
            == AIAction.ai_employee_id,
        )
        .join(
            Conversation,
            Conversation.id
            == AIAction.conversation_id,
        )
        .join(
            Message,
            Message.id
            == AIAction.source_message_id,
        )
        .where(
            AIAction.organization_id
            == organization_id,
            AIAction.ai_employee_id
            == employee_id,
            AIEmployee.organization_id
            == organization_id,
            Conversation.organization_id
            == organization_id,
            Conversation.ai_employee_id
            == employee_id,
            Message.conversation_id
            == Conversation.id,
            Message.role == "user",
        )
        .execution_options(
            populate_existing=True
        )
    )


# --------------------------------------------------
# LIST ACTIONS
# --------------------------------------------------



def list_ai_actions(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    page: int = 1,
    limit: int = DEFAULT_ACTION_PAGE_SIZE,
    status: Optional[ActionStatus] = None,
    action_type: Optional[ActionType] = None,
    priority: Optional[ActionPriority] = None,
    conversation_id: Optional[UUID] = None,
    sort_order: ActionSortOrder = "newest",
) -> AIActionListResponse:

    validate_action_pagination(
        page,
        limit,
    )

    validate_action_filters(
        status=status,
        action_type=action_type,
        priority=priority,
        sort_order=sort_order,
    )

    if conversation_id is not None:

        validate_retrieval_identifier(
            conversation_id,
            "conversation ID",
        )

    validate_retrieval_employee(
        db,
        organization_id,
        employee_id,
    )

    if conversation_id is not None:

        validate_retrieval_conversation(
            db,
            organization_id,
            employee_id,
            conversation_id,
        )

    statement = build_scoped_action_query(
        organization_id,
        employee_id,
    )

    # --------------------------------------------------
    # APPLY FILTERS
    # --------------------------------------------------

    if status is not None:

        statement = statement.where(
            AIAction.status == status
        )

    if action_type is not None:

        statement = statement.where(
            AIAction.action_type == action_type
        )

    if priority is not None:

        statement = statement.where(
            AIAction.priority == priority
        )

    if conversation_id is not None:

        statement = statement.where(
            AIAction.conversation_id
            == conversation_id
        )

    # --------------------------------------------------
    # SINGLE SNAPSHOT PAGINATION
    # --------------------------------------------------

    filtered_actions = (
        statement
        .order_by(None)
        .cte("filtered_actions")
    )

    count_statement = (
        select(
            func.count().label("total")
        )
        .select_from(filtered_actions)
        .subquery("action_count")
    )

    # --------------------------------------------------
    # DETERMINISTIC SORTING
    # --------------------------------------------------

    if sort_order == "newest":

        ordering = (
            filtered_actions.c.created_at.desc(),
            filtered_actions.c.id.desc(),
        )

    else:

        ordering = (
            filtered_actions.c.created_at.asc(),
            filtered_actions.c.id.asc(),
        )

    # --------------------------------------------------
    # PAGE QUERY
    # --------------------------------------------------

    page_statement = (
        select(filtered_actions)
        .order_by(*ordering)
        .offset((page - 1) * limit)
        .limit(limit)
        .subquery("action_page")
    )

    page_action = aliased(
        AIAction,
        page_statement,
    )

    if sort_order == "newest":

        final_ordering = (
            page_action.created_at.desc(),
            page_action.id.desc(),
        )

    else:

        final_ordering = (
            page_action.created_at.asc(),
            page_action.id.asc(),
        )

    # --------------------------------------------------
    # COMBINED COUNT AND PAGE RETRIEVAL
    # --------------------------------------------------

    retrieval_statement = (
        select(
            count_statement.c.total,
            page_action,
        )
        .select_from(count_statement)
        .outerjoin(
            page_statement,
            count_statement.c.total >= 0,
        )
        .order_by(*final_ordering)
        .execution_options(
            populate_existing=True
        )
    )

    rows = db.execute(
        retrieval_statement
    ).all()

    # --------------------------------------------------
    # RESULT VALIDATION
    # --------------------------------------------------

    if not rows:

        raise ActionDataIntegrityError(
            "Missing action pagination result"
        )

    total = rows[0][0]

    if type(total) is not int or total < 0:

        raise ActionDataIntegrityError(
            "Invalid action record count"
        )

    items = [
        serialize_ai_action(record)
        for _, record in rows
        if record is not None
    ]

    # --------------------------------------------------
    # PAGINATION METADATA
    # --------------------------------------------------

    total_pages = (
        total + limit - 1
    ) // limit

    # --------------------------------------------------
    # FINAL RESPONSE
    # --------------------------------------------------

    return AIActionListResponse(
        items=items,
        pagination=AIActionPagination(
            total=total,
            page=page,
            limit=limit,
            total_pages=total_pages,
            has_next=page < total_pages,
            has_previous=page > 1,
        ),
    )



# --------------------------------------------------
# RETRIEVE SINGLE ACTION
# --------------------------------------------------


def get_ai_action(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    action_id: UUID,
) -> AIActionResponse:

    validate_retrieval_identifier(
        action_id,
        "action ID",
    )

    validate_retrieval_employee(
        db,
        organization_id,
        employee_id,
    )

    statement = (
        build_scoped_action_query(
            organization_id,
            employee_id,
        )
        .where(
            AIAction.id == action_id
        )
    )

    record = db.execute(
        statement
    ).scalar_one_or_none()

    if record is None:

        raise ActionResourceNotFoundError(
            "AI action not found"
        )

    return serialize_ai_action(record)
