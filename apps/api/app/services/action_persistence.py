
import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.models.ai_action import AIAction
from app.models.ai_employee import AIEmployee
from app.models.conversation import Conversation
from app.models.message import Message

from app.schemas.ai_action import (
    AIActionResponse,
)

from app.services.action_selection import (
    SelectedAIAction,
    select_qualification_action,
)

from app.services.action_execution import (
    execute_selected_action,
    validate_selected_action,
)

from app.services.action_registry import (
    get_action_definition,
)


# --------------------------------------------------
# PERSISTENCE ERRORS
# --------------------------------------------------


class ActionPersistenceError(ValueError):
    """Base error for AI action persistence."""


class ActionResourceNotFoundError(ActionPersistenceError):
    """Required tenant-scoped resource was not found."""


class ActionResourceStateError(ActionPersistenceError):
    """Resource is not eligible for action processing."""


class ActionConflictError(ActionPersistenceError):
    """An incompatible action already exists."""


class ActionDataIntegrityError(ActionPersistenceError):
    """Stored action data is invalid."""


# --------------------------------------------------
# RESOURCE OWNERSHIP VALIDATION
# --------------------------------------------------


def validate_action_resources(
    db: Session,
    selected: SelectedAIAction,
) -> Message:
    """
    Validate the organization, employee, conversation
    and source message relationship.

    Lock employee and conversation rows in that order.
    The caller owns the surrounding transaction.
    """

    request = selected.request

    employee_statement = (
        select(AIEmployee)
        .where(
            AIEmployee.id == request.ai_employee_id,
            AIEmployee.organization_id
            == request.organization_id,
        )
        .with_for_update()
    )

    employee = db.execute(
        employee_statement
    ).scalar_one_or_none()

    if employee is None:

        raise ActionResourceNotFoundError(
            "AI employee not found"
        )

    conversation_statement = (
        select(Conversation)
        .where(
            Conversation.id == request.conversation_id,
            Conversation.organization_id
            == request.organization_id,
            Conversation.ai_employee_id
            == request.ai_employee_id,
        )
        .with_for_update()
    )

    conversation = db.execute(
        conversation_statement
    ).scalar_one_or_none()

    if conversation is None:

        raise ActionResourceNotFoundError(
            "Conversation not found"
        )

    message_statement = (
        select(Message)
        .where(
            Message.id == request.source_message_id,
            Message.conversation_id
            == request.conversation_id,
        )
        .with_for_update()
    )

    message = db.execute(
        message_statement
    ).scalar_one_or_none()

    if message is None:

        raise ActionResourceNotFoundError(
            "Source message not found"
        )

    if message.role != "user":

        raise ActionResourceStateError(
            "Source message must be a customer message"
        )

    if employee.status != "active":

        raise ActionResourceStateError(
            "AI employee must be active"
        )

    if conversation.status != "active":

        raise ActionResourceStateError(
            "Conversation must be active"
        )

    return message


# --------------------------------------------------
# ACTION RESPONSE SERIALIZATION
# --------------------------------------------------


def serialize_ai_action(
    action: AIAction,
) -> AIActionResponse:
    """
    Convert a stored SQLAlchemy action into a
    validated API response.
    """

    if not isinstance(action, AIAction):

        raise ActionDataIntegrityError(
            "Invalid stored AI action"
        )

    try:

        response = AIActionResponse(
            id=action.id,
            organization_id=action.organization_id,
            ai_employee_id=action.ai_employee_id,
            conversation_id=action.conversation_id,
            source_message_id=action.source_message_id,
            source=action.source,
            action_type=action.action_type,
            priority=action.priority,
            status=action.status,
            qualification_score=(
                action.qualification_score
            ),
            result=action.result,
            engine_version=action.engine_version,
            created_at=action.created_at,
            updated_at=action.updated_at,
            completed_at=action.completed_at,
        )

    except ValueError:

        raise ActionDataIntegrityError(
            "Stored AI action failed validation"
        ) from None

    return response


# --------------------------------------------------
# EXISTING ACTION LOOKUP
# --------------------------------------------------


def find_existing_action(
    db: Session,
    selected: SelectedAIAction,
) -> Optional[AIAction]:
    """
    Retrieve an existing action within the complete
    tenant and resource scope.
    """

    request = selected.request

    statement = (
        select(AIAction)
        .where(
            AIAction.organization_id
            == request.organization_id,
            AIAction.ai_employee_id
            == request.ai_employee_id,
            AIAction.conversation_id
            == request.conversation_id,
            AIAction.source_message_id
            == request.source_message_id,
        )
        .execution_options(
            populate_existing=True
        )
    )

    return db.execute(
        statement
    ).scalar_one_or_none()


# --------------------------------------------------
# EXISTING ACTION CONSISTENCY
# --------------------------------------------------


def validate_existing_action(
    action: AIAction,
    selected: SelectedAIAction,
) -> AIActionResponse:
    """
    Ensure an existing action matches the requested
    internal action classification.

    Existing terminal results are returned without
    executing their handlers again.
    """

    response = serialize_ai_action(
        action
    )

    request = selected.request

    policy = selected.policy

    if (
        response.organization_id
        != request.organization_id
        or response.ai_employee_id
        != request.ai_employee_id
        or response.conversation_id
        != request.conversation_id
        or response.source_message_id
        != request.source_message_id
    ):

        raise ActionConflictError(
            "Existing action resource mismatch"
        )

    if (
        response.action_type != policy.action_type
        or response.priority != policy.priority
        or response.qualification_score
        != request.qualification.score
        or response.source != request.source
        or response.engine_version
        != request.engine_version
    ):

        raise ActionConflictError(
            "Existing action classification mismatch"
        )

    if response.status not in (
        "completed",
        "deferred",
        "blocked",
        "failed",
    ):

        raise ActionConflictError(
            "Existing action is not terminal"
        )

    if response.status != "failed":

        definition = get_action_definition(
            policy.action_type
        )

        if (
            response.status != policy.status
            or response.result.outcome
            != definition.outcome
            or response.result.message
            != definition.result_message
        ):

            raise ActionDataIntegrityError(
                "Existing action outcome mismatch"
            )

    return response


# --------------------------------------------------
# TRUSTED QUALIFICATION VERIFICATION
# --------------------------------------------------


def verify_source_qualification(
    db: Session,
    message: Message,
    selected: SelectedAIAction,
) -> SelectedAIAction:
    """
    Recompute qualification from the stored customer
    message and its chronological conversation context.

    No linked CRM profile is currently supported.
    """

    from sqlalchemy import and_, func, or_

    from app.schemas.lead_qualification import (
        MAX_CUSTOMER_MESSAGES,
    )

    request = selected.request

    if request.qualification.lead_profile_available:

        raise ActionResourceStateError(
            "Linked CRM profiles are not supported"
        )

    count_statement = (
        select(func.count(Message.id))
        .where(
            Message.conversation_id
            == request.conversation_id,
            Message.role == "user",
            or_(
                Message.created_at < message.created_at,
                and_(
                    Message.created_at
                    == message.created_at,
                    Message.id <= message.id,
                ),
            ),
        )
    )

    count = db.execute(
        count_statement
    ).scalar_one()

    if type(count) is not int or count < 1:

        raise ActionDataIntegrityError(
            "Invalid customer message count"
        )

    count = min(
        count,
        MAX_CUSTOMER_MESSAGES,
    )

    try:

        verified = select_qualification_action(
            organization_id=request.organization_id,
            ai_employee_id=request.ai_employee_id,
            conversation_id=request.conversation_id,
            source_message_id=request.source_message_id,
            content=message.content,
            customer_message_count=count,
            expected_qualification=(
                request.qualification
            ),
        )

    except ValueError:

        raise ActionDataIntegrityError(
            "Source message qualification mismatch"
        ) from None

    if verified.policy != selected.policy:

        raise ActionDataIntegrityError(
            "Source message action policy mismatch"
        )

    return verified


# --------------------------------------------------
# ATOMIC ACTION INSERTION
# --------------------------------------------------


def persist_selected_action(
    db: Session,
    selected: SelectedAIAction,
) -> AIActionResponse:
    """
    Persist a validated internal action.

    Important transaction contract:

    - Does not commit.
    - Does not roll back the caller's transaction.
    - Uses PostgreSQL ON CONFLICT DO NOTHING.
    - Returns an existing compatible terminal action.
    - Must only be called from trusted server code.

    The caller must commit or roll back the complete
    conversation and action transaction.
    """

    validated = validate_selected_action(
        selected
    )

    # Ensure newly created source messages are visible
    # to database ownership validation.

    db.flush()

    message = validate_action_resources(
        db,
        validated,
    )

    verified = verify_source_qualification(
        db,
        message,
        validated,
    )

    existing = find_existing_action(
        db,
        verified,
    )

    if existing is not None:

        return validate_existing_action(
            existing,
            verified,
        )

    result = execute_selected_action(
        verified
    )

    request = verified.request

    now = datetime.now(
        timezone.utc
    )

    action_id = uuid.uuid4()

    statement = (
        insert(AIAction)
        .values(
            id=action_id,
            organization_id=request.organization_id,
            ai_employee_id=request.ai_employee_id,
            conversation_id=request.conversation_id,
            source_message_id=request.source_message_id,
            source=request.source,
            action_type=result.action_type,
            priority=result.priority,
            status=result.status,
            qualification_score=(
                request.qualification.score
            ),
            result=result.model_dump(mode="json"),
            engine_version=request.engine_version,
            created_at=now,
            updated_at=now,
            completed_at=now,
        )
        .on_conflict_do_nothing(
            constraint="uq_ai_action_source_message"
        )
        .returning(AIAction.id)
    )

    inserted_id = db.execute(
        statement
    ).scalar_one_or_none()

    stored_action = find_existing_action(
        db,
        verified,
    )

    if stored_action is None:

        raise ActionConflictError(
            "Unable to retrieve persisted action"
        )

    if (
        inserted_id is not None
        and stored_action.id != inserted_id
    ):

        raise ActionDataIntegrityError(
            "Persisted action identifier mismatch"
        )

    return validate_existing_action(
        stored_action,
        verified,
    )
