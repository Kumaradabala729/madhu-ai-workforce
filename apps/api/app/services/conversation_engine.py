
import logging

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session
from app.services.response_safety import SAFETY_PROVIDER
from app.models.ai_employee import AIEmployee
from app.models.conversation import Conversation
from app.models.message import Message

from app.schemas.llm import LLMMessage, LLMResponse
from app.schemas.intent import IntentDetectionResponse
from app.schemas.ai_action import AIActionResponse

from app.schemas.conversation_generation import (
    DEFAULT_HISTORY_LIMIT,
    MAX_HISTORY_LIMIT,
    ConversationGenerationRequest,
    GeneratedMessageResponse,
    ConversationGenerationMetadata,
    ConversationGenerationResponse,
)

from app.schemas.lead_qualification import (
    LeadQualificationRequest,
    LeadQualificationResponse,
    QualificationConversationContext,
    MAX_CUSTOMER_MESSAGES,
)

from app.services.llm_service import (
    LLMService,
    generate_employee_response,
)

from app.services.llm_providers.base import LLMError

from app.services.customer_credentials import (
    CustomerAuthenticationError,
)

from app.services.customer_session_service import (
    CustomerSessionPersistenceError,
)


from app.services.intent_detection import detect_intent
from app.services.lead_qualification import qualify_lead

from app.services.action_selection import (
    SelectedAIAction,
    ActionSelectionError,
    select_qualification_action,
)

from app.services.action_persistence import (
    ActionPersistenceError,
    persist_selected_action,
)
from app.schemas.conversation_context import (
    ConversationContextResolution,
)
from app.schemas.context_metadata import (
    ConversationContextMetadata,
)
logger = logging.getLogger(__name__)


# --------------------------------------------------
# CONVERSATION ENGINE LIMITS
# --------------------------------------------------


MAX_HISTORY_MESSAGE_LENGTH = 10000

MAX_HISTORY_TOTAL_LENGTH = 40000

ALLOWED_HISTORY_ROLES = frozenset(
    {"user", "assistant"}
)


# --------------------------------------------------
# CONVERSATION ENGINE EXCEPTIONS
# --------------------------------------------------


class ConversationEngineError(Exception):
    """Base conversation engine exception."""


class ConversationValidationError(ConversationEngineError):
    """Invalid conversation generation input."""


class ConversationNotFoundError(ConversationEngineError):
    """Conversation or AI employee was not found."""


class ConversationAccessError(ConversationEngineError):
    """Conversation organization or employee mismatch."""


class ConversationStateError(ConversationEngineError):
    """Conversation or AI employee is not active."""


class ConversationHistoryError(ConversationEngineError):
    """Invalid conversation history."""


class ConversationPersistenceError(ConversationEngineError):
    """Conversation messages or AI actions could not be persisted."""


class ConversationConflictError(ConversationEngineError):
    """Conversation changed during response generation."""


# --------------------------------------------------
# UUID VALIDATION
# --------------------------------------------------


def validate_uuid(
    value,
    field_name: str,
) -> UUID:

    if isinstance(value, UUID):
        return value

    if not isinstance(value, str):
        raise ConversationValidationError(
            f"Invalid {field_name}"
        )

    try:
        return UUID(value)

    except (ValueError, TypeError, AttributeError):
        raise ConversationValidationError(
            f"Invalid {field_name}"
        ) from None


# --------------------------------------------------
# HISTORY LIMIT VALIDATION
# --------------------------------------------------


def validate_history_limit(
    history_limit: int,
) -> int:

    if type(history_limit) is not int:
        raise ConversationValidationError(
            "History limit must be an integer"
        )

    if not 0 <= history_limit <= MAX_HISTORY_LIMIT:
        raise ConversationValidationError(
            f"History limit must be between "
            f"0 and {MAX_HISTORY_LIMIT}"
        )

    return history_limit


# --------------------------------------------------
# CONVERSATION CONTEXT VALIDATION
# --------------------------------------------------


def validate_conversation_context(
    conversation: Conversation,
    employee: AIEmployee,
    organization_id: UUID,
) -> None:

    organization_uuid = validate_uuid(
        organization_id,
        "organization ID",
    )

    if conversation is None:
        raise ConversationNotFoundError(
            "Conversation not found"
        )

    if employee is None:
        raise ConversationNotFoundError(
            "AI employee not found"
        )

    if conversation.organization_id != organization_uuid:
        raise ConversationAccessError(
            "Conversation organization mismatch"
        )

    if employee.organization_id != organization_uuid:
        raise ConversationAccessError(
            "AI employee organization mismatch"
        )

    if conversation.ai_employee_id != employee.id:
        raise ConversationAccessError(
            "Conversation AI employee mismatch"
        )

    if conversation.status != "active":
        raise ConversationStateError(
            "Conversation is not active"
        )

    if employee.status != "active":
        raise ConversationStateError(
            "AI employee is not active"
        )


# --------------------------------------------------
# CONVERSATION HISTORY RETRIEVAL
# --------------------------------------------------


def retrieve_conversation_history(
    db: Session,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    *,
    history_limit: int = DEFAULT_HISTORY_LIMIT,
) -> List[LLMMessage]:

    organization_uuid = validate_uuid(
        organization_id,
        "organization ID",
    )

    employee_uuid = validate_uuid(
        employee_id,
        "AI employee ID",
    )

    conversation_uuid = validate_uuid(
        conversation_id,
        "Conversation ID",
    )

    limit = validate_history_limit(history_limit)

    if limit == 0:
        return []

    statement = (
        select(Message)
        .join(
            Conversation,
            Message.conversation_id == Conversation.id,
        )
        .where(
            Conversation.organization_id == organization_uuid,
            Conversation.ai_employee_id == employee_uuid,
            Conversation.id == conversation_uuid,
            Message.conversation_id == conversation_uuid,
            Message.role.in_(("user", "assistant")),
        )
        .order_by(
            Message.created_at.desc(),
            Message.id.desc(),
        )
        .limit(limit)
    )

    messages = db.execute(
        statement
    ).scalars().all()

    history: List[LLMMessage] = []

    total_length = 0

    # Database results are newest first.
    # Prioritize the most recent messages.

    for message in messages:

        if message.conversation_id != conversation_uuid:
            raise ConversationHistoryError(
                "Conversation history mismatch"
            )

        if message.role not in ALLOWED_HISTORY_ROLES:
            continue

        if not isinstance(message.content, str):
            raise ConversationHistoryError(
                "Invalid historical message content"
            )

        content = message.content.strip()

        if not content:
            continue

        if len(content) > MAX_HISTORY_MESSAGE_LENGTH:
            content = content[
                :MAX_HISTORY_MESSAGE_LENGTH
            ].rstrip()

        if (
            total_length + len(content)
            > MAX_HISTORY_TOTAL_LENGTH
        ):
            break

        history.append(
            LLMMessage(
                role=message.role,
                content=content,
            )
        )

        total_length += len(content)

        if len(history) >= limit:
            break

    # Restore chronological order before sending to LLM.

    history.reverse()

    return history


# --------------------------------------------------
# CUSTOMER MESSAGE COUNT
# --------------------------------------------------


def count_customer_messages(
    db: Session,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
) -> int:
    """
    Count persisted customer messages within the
    requested organization, employee and conversation.

    Assistant and system messages are excluded.

    This count is independent of the LLM history limit.
    """

    organization_uuid = validate_uuid(
        organization_id,
        "organization ID",
    )

    employee_uuid = validate_uuid(
        employee_id,
        "AI employee ID",
    )

    conversation_uuid = validate_uuid(
        conversation_id,
        "conversation ID",
    )

    statement = (
        select(func.count(Message.id))
        .select_from(Message)
        .join(
            Conversation,
            Message.conversation_id == Conversation.id,
        )
        .where(
            Conversation.organization_id == organization_uuid,
            Conversation.ai_employee_id == employee_uuid,
            Conversation.id == conversation_uuid,
            Message.conversation_id == conversation_uuid,
            Message.role == "user",
        )
    )

    count = db.execute(
        statement
    ).scalar_one()

    if type(count) is not int or count < 0:
        raise ConversationHistoryError(
            "Invalid customer message count"
        )

    return count


# --------------------------------------------------
# CONVERSATION LEAD QUALIFICATION
# --------------------------------------------------


def qualify_conversation_message(
    db: Session,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    intent_detection: IntentDetectionResponse,
) -> LeadQualificationResponse:
    """
    Qualify the incoming customer message using
    trusted server-side conversation information.

    The incoming message has not yet been persisted,
    so it contributes one additional customer message.

    No CRM lead profile is assumed because conversations
    do not currently have a verified CRM lead association.
    """

    previous_customer_messages = count_customer_messages(
        db,
        organization_id,
        employee_id,
        conversation_id,
    )

    customer_message_count = min(
        previous_customer_messages + 1,
        MAX_CUSTOMER_MESSAGES,
    )

    qualification_request = LeadQualificationRequest(
        intent_detection=intent_detection,
        lead_profile=None,
        conversation_context=QualificationConversationContext(
            customer_message_count=customer_message_count,
        ),
    )

    return qualify_lead(
        qualification_request
    )


# --------------------------------------------------
# CONVERSATION CONTEXT LOOKUP
# --------------------------------------------------


def get_conversation_context(
    db: Session,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    *,
    lock_for_update: bool = False,
) -> Tuple[Conversation, AIEmployee]:
    """
    Retrieve an active conversation and its AI employee.

    All lookups are scoped to the requested organization.

    When lock_for_update is enabled, database row locks
    remain active until the caller commits or rolls back.

    The caller is responsible for authorization and
    transaction management.
    """

    organization_uuid = validate_uuid(
        organization_id,
        "organization ID",
    )

    employee_uuid = validate_uuid(
        employee_id,
        "AI employee ID",
    )

    conversation_uuid = validate_uuid(
        conversation_id,
        "conversation ID",
    )

    if type(lock_for_update) is not bool:
        raise ConversationValidationError(
            "Lock for update must be a boolean"
        )

    # Retrieve the AI employee first.

    employee_statement = (
        select(AIEmployee)
        .where(
            AIEmployee.id == employee_uuid,
            AIEmployee.organization_id == organization_uuid,
        )
        .execution_options(
            populate_existing=True,
        )
    )

    if lock_for_update:
        employee_statement = (
            employee_statement.with_for_update()
        )

    employee = db.execute(
        employee_statement
    ).scalar_one_or_none()

    if employee is None:
        raise ConversationNotFoundError(
            "AI employee not found"
        )

    if employee.id != employee_uuid:
        raise ConversationAccessError(
            "AI employee ID mismatch"
        )

    if employee.organization_id != organization_uuid:
        raise ConversationAccessError(
            "AI employee organization mismatch"
        )

    if employee.status != "active":
        raise ConversationStateError(
            "AI employee is not active"
        )

    # Retrieve the conversation within the same organization.

    conversation_statement = (
        select(Conversation)
        .where(
            Conversation.id == conversation_uuid,
            Conversation.organization_id == organization_uuid,
            Conversation.ai_employee_id == employee_uuid,
        )
        .execution_options(
            populate_existing=True,
        )
    )

    if lock_for_update:
        conversation_statement = (
            conversation_statement.with_for_update()
        )

    conversation = db.execute(
        conversation_statement
    ).scalar_one_or_none()

    if conversation is None:
        raise ConversationNotFoundError(
            "Conversation not found"
        )

    if conversation.id != conversation_uuid:
        raise ConversationAccessError(
            "Conversation ID mismatch"
        )

    validate_conversation_context(
        conversation,
        employee,
        organization_uuid,
    )

    return conversation, employee


# --------------------------------------------------
# PREPARED CONVERSATION GENERATION
# --------------------------------------------------


@dataclass(frozen=True)
class PreparedConversationGeneration:
    """
    Generated response awaiting database persistence.

    This object contains the original conversation
    state required for subsequent conflict detection,
    together with detected customer intentions.
    """

    organization_id: UUID

    employee_id: UUID

    conversation_id: UUID

    conversation_updated_at: datetime

    user_content: str

    response: LLMResponse

    history_messages_used: int

    knowledge_enabled: bool

    intent_detection: Optional[IntentDetectionResponse] = None
    context_resolution: Optional[
        ConversationContextResolution
    ] = None

    expected_language_version: Optional[int] = None

    expected_employee_lifecycle_version: Optional[int] = None

    expected_conversation_lifecycle_version: Optional[int] = None

# --------------------------------------------------
# CONVERSATION RESPONSE GENERATION
# --------------------------------------------------


def validate_generation_language_version(
    conversation,
    expected_language_version: Optional[int],
) -> None:
    """Reject stale voice generation without affecting text requests."""

    if expected_language_version is None:
        return

    if (
        type(expected_language_version) is not int
        or not 1 <= expected_language_version <= 2147483647
    ):

        raise ConversationValidationError(
            "Invalid expected language version"
        )

    actual_version = getattr(
        conversation,
        "language_version",
        None,
    )

    if (
        type(actual_version) is not int
        or actual_version != expected_language_version
    ):

        raise ConversationConflictError(
            "Conversation language changed during generation"
        )


def validate_generation_lifecycle_versions(
    employee,
    conversation,
    expected_employee_version: Optional[int],
    expected_conversation_version: Optional[int],
    *,
    require_versions: bool = False,
) -> None:
    """Reject stale lifecycle state before generation or persistence."""

    if type(require_versions) is not bool:
        raise ConversationValidationError(
            "Invalid lifecycle validation mode"
        )

    if (
        expected_employee_version is None
        and expected_conversation_version is None
        and not require_versions
    ):
        return

    maximum = 9223372036854775807

    for expected in (
        expected_employee_version,
        expected_conversation_version,
    ):

        if (
            type(expected) is not int
            or not 0 <= expected <= maximum
        ):

            raise ConversationValidationError(
                "Invalid expected lifecycle revision"
            )

    for entity, expected in (
        (employee, expected_employee_version),
        (conversation, expected_conversation_version),
    ):

        actual = getattr(
            entity,
            "lifecycle_version",
            None,
        )

        if type(actual) is not int or actual != expected:

            raise ConversationConflictError(
                "Lifecycle changed during voice generation"
            )


def prepare_conversation_generation(
    db: Session,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    request: ConversationGenerationRequest,
    *,
    service: Optional[LLMService] = None,
    enable_context_resolution: bool = False,
    expected_language_version: Optional[int] = None,
    expected_employee_lifecycle_version: Optional[int] = None,
    expected_conversation_lifecycle_version: Optional[int] = None,
) -> PreparedConversationGeneration:
    """
    Generate an AI response without persisting messages.

    Context resolution is explicitly opt-in.

    The caller must authorize organization access.

    Database row locks are not acquired during
    this generation stage.

    The caller owns transaction management.
    """

    # --------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------

    if type(enable_context_resolution) is not bool:

        raise ConversationValidationError(
            "Enable context resolution must be a boolean"
        )

    organization_uuid = validate_uuid(
        organization_id,
        "organization ID",
    )

    employee_uuid = validate_uuid(
        employee_id,
        "AI employee ID",
    )

    conversation_uuid = validate_uuid(
        conversation_id,
        "conversation ID",
    )

    if not isinstance(
        request,
        ConversationGenerationRequest,
    ):

        raise ConversationValidationError(
            "A validated generation request is required"
        )

    # Revalidate the request because Pydantic model
    # instances may have been modified after creation.

    try:

        validated_request = (
            ConversationGenerationRequest.model_validate(
                request.model_dump()
            )
        )

    except ValueError:

        raise ConversationValidationError(
            "Invalid conversation generation request"
        ) from None

    # --------------------------------------------------
    # ORGANIZATION AND CONVERSATION VALIDATION
    # --------------------------------------------------

    conversation, employee = (
        get_conversation_context(
            db,
            organization_uuid,
            employee_uuid,
            conversation_uuid,
            lock_for_update=False,
        )
    )

    validate_generation_language_version(
        conversation,
        expected_language_version,
    )

    validate_generation_lifecycle_versions(
        employee,
        conversation,
        expected_employee_lifecycle_version,
        expected_conversation_lifecycle_version,
        require_versions=(
            expected_language_version is not None
        ),
    )

    original_updated_at = conversation.updated_at

    if (
        not isinstance(
            original_updated_at,
            datetime,
        )
        or original_updated_at.utcoffset() is None
    ):

        raise ConversationStateError(
            "Invalid conversation update timestamp"
        )

    # --------------------------------------------------
    # ORIGINAL CUSTOMER INTENT
    # --------------------------------------------------

    intent_detection = detect_intent(
        validated_request.content
    )

    # --------------------------------------------------
    # CONVERSATION HISTORY
    # --------------------------------------------------

    history = retrieve_conversation_history(
        db,
        organization_uuid,
        employee_uuid,
        conversation_uuid,
        history_limit=validated_request.history_limit,
    )

    # --------------------------------------------------
    # CONTEXT RESOLUTION CONFIGURATION
    # --------------------------------------------------

    context_enabled = (
        enable_context_resolution
        and validated_request.include_knowledge
    )

    resolved_contexts = []

    context_resolution = None

    # --------------------------------------------------
    # CONTEXT-AWARE RESPONSE GENERATION
    # --------------------------------------------------

    if context_enabled:

        response = generate_employee_response(
            db,
            employee,
            validated_request.content,
            history=history,
            include_knowledge=(
                validated_request.include_knowledge
            ),
            knowledge_limit=(
                validated_request.knowledge_limit
            ),
            service=service,
            intent_detection=intent_detection,
            enable_context_resolution=True,
            resolved_contexts=resolved_contexts,
        )

    else:

        # Preserve the original invocation contract
        # when context resolution is disabled.

        response = generate_employee_response(
            db,
            employee,
            validated_request.content,
            history=history,
            include_knowledge=(
                validated_request.include_knowledge
            ),
            knowledge_limit=(
                validated_request.knowledge_limit
            ),
            service=service,
            intent_detection=intent_detection,
        )

    # --------------------------------------------------
    # RESPONSE VALIDATION
    # --------------------------------------------------

    if not isinstance(response, LLMResponse):

        raise ConversationEngineError(
            "Invalid AI generation response"
        )

    # --------------------------------------------------
    # RESOLVED CONTEXT VALIDATION
    # --------------------------------------------------

    if context_enabled:

        if len(resolved_contexts) != 1:

            raise ConversationEngineError(
                "Expected exactly one conversation "
                "context resolution"
            )

        collected_context = resolved_contexts[0]

        if not isinstance(
            collected_context,
            ConversationContextResolution,
        ):

            raise ConversationEngineError(
                "Invalid collected conversation context"
            )

        try:

            context_resolution = (
                ConversationContextResolution.model_validate(
                    collected_context.model_dump()
                )
            )

        except ValueError:

            raise ConversationEngineError(
                "Invalid conversation context data"
            ) from None

        if (
            context_resolution.original_message
            != validated_request.content
        ):

            raise ConversationEngineError(
                "Conversation context does not match "
                "the original customer message"
            )

        if (
            context_resolution.history_messages_used
            > len(history)
        ):

            raise ConversationEngineError(
                "Conversation context history count "
                "exceeds available history"
            )

        if (
            context_resolution.requires_clarification
            and response.provider != SAFETY_PROVIDER
        ):

            raise ConversationEngineError(
                "Clarification requires a deterministic "
                "safety response"
            )

        if (
            context_resolution.requires_clarification
            and response.attempted_generation is not None
        ):

            raise ConversationEngineError(
                "Clarification cannot include an "
                "attempted provider generation"
            )

    # --------------------------------------------------
    # PREPARED GENERATION RESULT
    # --------------------------------------------------

    return PreparedConversationGeneration(
        organization_id=organization_uuid,
        employee_id=employee_uuid,
        conversation_id=conversation_uuid,
        conversation_updated_at=original_updated_at,
        user_content=validated_request.content,
        response=response,
        history_messages_used=len(history),
        knowledge_enabled=(
            validated_request.include_knowledge
        ),
        intent_detection=intent_detection,
        context_resolution=context_resolution,
        expected_language_version=expected_language_version,
        expected_employee_lifecycle_version=(
            expected_employee_lifecycle_version
        ),
        expected_conversation_lifecycle_version=(
            expected_conversation_lifecycle_version
        ),
    )



# --------------------------------------------------
# GENERATED MESSAGE SERIALIZATION
# --------------------------------------------------


def serialize_generated_message(
    message: Message,
) -> GeneratedMessageResponse:

    return GeneratedMessageResponse(
        id=message.id,
        conversation_id=message.conversation_id,
        role=message.role,
        content=message.content,
        metadata=message.metadata_,
        created_at=message.created_at,
    )


# --------------------------------------------------
# CONVERSATION ACTION SELECTION
# --------------------------------------------------


def select_conversation_action(
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    source_message_id: UUID,
    content: str,
    intent_detection: IntentDetectionResponse,
    lead_qualification: LeadQualificationResponse,
) -> SelectedAIAction:
    """
    Select an internal AI action using trusted
    conversation intent and qualification data.

    This helper does not execute actions, write
    database records, or manage transactions.
    """

    if not isinstance(
        intent_detection,
        IntentDetectionResponse,
    ):
        raise ConversationPersistenceError(
            "Invalid conversation intent for action selection"
        )

    if not isinstance(
        lead_qualification,
        LeadQualificationResponse,
    ):
        raise ConversationPersistenceError(
            "Invalid lead qualification for action selection"
        )

    try:
        validated_intent = (
            IntentDetectionResponse.model_validate(
                intent_detection.model_dump()
            )
        )

        validated_qualification = (
            LeadQualificationResponse.model_validate(
                lead_qualification.model_dump()
            )
        )

        selected = select_qualification_action(
            organization_id=organization_id,
            ai_employee_id=employee_id,
            conversation_id=conversation_id,
            source_message_id=source_message_id,
            content=content,
            customer_message_count=(
                validated_qualification.customer_message_count
            ),
            lead_profile=None,
            expected_intent=validated_intent,
            expected_qualification=validated_qualification,
        )

        return selected

    except (ActionSelectionError, ValueError):
        raise ConversationPersistenceError(
            "Failed to select conversation AI action"
        ) from None


# --------------------------------------------------
# CONVERSATION ACTION PERSISTENCE
# --------------------------------------------------


def persist_conversation_action(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    source_message_id: UUID,
    content: str,
    intent_detection: IntentDetectionResponse,
    lead_qualification: LeadQualificationResponse,
) -> AIActionResponse:
    """
    Select and persist an internal conversation action.

    The source customer message must already exist
    in the caller's database transaction.

    This function does not commit or roll back.
    Transaction ownership remains with
    persist_conversation_generation.
    """

    selected = select_conversation_action(
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        source_message_id=source_message_id,
        content=content,
        intent_detection=intent_detection,
        lead_qualification=lead_qualification,
    )

    try:
        action = persist_selected_action(
            db,
            selected,
        )

        if not isinstance(
            action,
            AIActionResponse,
        ):
            raise ValueError(
                "Invalid persisted AI action"
            )

        validated_action = (
            AIActionResponse.model_validate(
                action.model_dump()
            )
        )

        # Validate persisted action ownership.

        if (
            validated_action.organization_id
            != organization_id
            or validated_action.ai_employee_id
            != employee_id
            or validated_action.conversation_id
            != conversation_id
            or validated_action.source_message_id
            != source_message_id
        ):
            raise ValueError(
                "Persisted action ownership mismatch"
            )

        # Validate persisted action classification.

        if (
            validated_action.action_type
            != selected.policy.action_type
            or validated_action.priority
            != selected.policy.priority
            or validated_action.qualification_score
            != lead_qualification.score
            or validated_action.source
            != selected.request.source
            or validated_action.engine_version
            != selected.request.engine_version
        ):
            raise ValueError(
                "Persisted action classification mismatch"
            )

        # Only terminal action records can be returned
        # as part of a completed conversation generation.

        if validated_action.status not in (
            "completed",
            "deferred",
            "blocked",
            "failed",
        ):
            raise ValueError(
                "Persisted action is not terminal"
            )

        # A sanitized execution failure is a valid
        # terminal result. Other statuses must match
        # the selected action policy.

        if (
            validated_action.status != "failed"
            and validated_action.status
            != selected.policy.status
        ):
            raise ValueError(
                "Persisted action policy mismatch"
            )

        return validated_action

    except (ActionPersistenceError, ValueError):
        raise ConversationPersistenceError(
            "Failed to persist conversation AI action"
        ) from None


# --------------------------------------------------
# ATOMIC CONVERSATION PERSISTENCE
# --------------------------------------------------

def validate_prepared_context_metadata(
    prepared: PreparedConversationGeneration,
    *,
    validated_content: str,
    response: LLMResponse,
) -> Optional[ConversationContextMetadata]:
    """
    Validate prepared conversation context before
    constructing persistent generation metadata.

    Context metadata remains advisory and must not
    replace the original customer message or intent.
    """

    if not isinstance(
        prepared,
        PreparedConversationGeneration,
    ):

        raise ValueError(
            "Invalid prepared conversation generation"
        )

    context = prepared.context_resolution

    # Preserve backward compatibility for generation
    # performed without context resolution.

    if context is None:

        return None

    if not isinstance(
        context,
        ConversationContextResolution,
    ):

        raise ValueError(
            "Invalid prepared conversation context"
        )

    # Revalidate the complete context object.

    validated_context = (
        ConversationContextResolution.model_validate(
            context.model_dump()
        )
    )

    # Context resolution requires knowledge retrieval.

    if prepared.knowledge_enabled is not True:

        raise ValueError(
            "Context resolution requires "
            "knowledge retrieval"
        )

    # Validate the original customer message.

    if (
        validated_context.original_message
        != validated_content
    ):

        raise ValueError(
            "Prepared context does not match "
            "the original customer message"
        )

    # Validate the available conversation history.

    if (
        type(prepared.history_messages_used) is not int
        or prepared.history_messages_used < 0
    ):

        raise ValueError(
            "Invalid prepared history count"
        )

    if (
        validated_context.history_messages_used
        > prepared.history_messages_used
    ):

        raise ValueError(
            "Context history count exceeds "
            "available conversation history"
        )

    # Clarification must never originate from
    # an attempted external provider generation.

    if validated_context.requires_clarification:

        if response.provider != SAFETY_PROVIDER:

            raise ValueError(
                "Context clarification requires "
                "a deterministic safety response"
            )

        if response.attempted_generation is not None:

            raise ValueError(
                "Context clarification cannot include "
                "attempted provider generation"
            )

        if response.usage is not None:

            raise ValueError(
                "Context clarification cannot include "
                "provider token usage"
            )

    # Persist only compact, validated metadata.
    # Do not duplicate the original customer message,
    # retrieval query or retrieved knowledge content.

    return ConversationContextMetadata.from_resolution(
        validated_context
    )

def persist_conversation_generation(
    db: Session,
    prepared: PreparedConversationGeneration,
    *,
    authorize=None,
    validate_response=None,
) -> ConversationGenerationResponse:
    """
    Persist customer messages, assistant messages,
    conversation updates and internal AI actions atomically.

    Revalidate conversation state under database row locks.

    Reject generation if the conversation changed after
    the original context was retrieved.

    This function owns the final commit or rollback.
    Use a dedicated request-scoped database session.
    """

    try:

        # Validate the prepared generation object.

        if not isinstance(
            prepared,
            PreparedConversationGeneration,
        ):
            raise ConversationValidationError(
                "A prepared conversation generation is required"
            )

        if not isinstance(
            prepared.response,
            LLMResponse,
        ):
            raise ConversationValidationError(
                "Invalid prepared AI response"
            )

        # Revalidate mutable LLM response data.

        try:
            response = LLMResponse.model_validate(
                prepared.response.model_dump()
            )

            validated_content = (
                ConversationGenerationRequest(
                    content=prepared.user_content
                ).content
            )


            context_metadata = (
                validate_prepared_context_metadata(
                    prepared,
                    validated_content=validated_content,
                    response=response,
                )
            )

            generation = ConversationGenerationMetadata(
                provider=response.provider,
                model=response.model,
                finish_reason=response.finish_reason,
                usage=response.usage,
                attempted_generation=(
                    response.attempted_generation
                ),
                history_messages_used=(
                    prepared.history_messages_used
                ),
                knowledge_enabled=(
                    prepared.knowledge_enabled
                ),
                context_resolution=context_metadata,
            )


            # Revalidate intent detection data before
            # persisting customer message metadata.

            expected_intent = detect_intent(
                validated_content
            )

            if prepared.intent_detection is None:
                intent_detection = expected_intent

            else:
                intent_detection = (
                    IntentDetectionResponse.model_validate(
                        prepared.intent_detection.model_dump()
                    )
                )

                if intent_detection != expected_intent:
                    raise ValueError(
                        "Intent detection does not match message content"
                    )

        except ValueError:
            raise ConversationValidationError(
                "Invalid prepared generation data"
            ) from None

        # Validate the original conversation timestamp.

        if (
            not isinstance(
                prepared.conversation_updated_at,
                datetime,
            )
            or prepared.conversation_updated_at.utcoffset()
            is None
        ):
            raise ConversationValidationError(
                "Invalid prepared conversation timestamp"
            )

        # Acquire row locks and refresh database state.
        # Lock order: employee, conversation, source message.

        conversation, employee = (
            get_conversation_context(
                db,
                prepared.organization_id,
                prepared.employee_id,
                prepared.conversation_id,
                lock_for_update=True,
            )
        )

        validate_generation_language_version(
            conversation,
            prepared.expected_language_version,
        )

        validate_generation_lifecycle_versions(
            employee,
            conversation,
            prepared.expected_employee_lifecycle_version,
            prepared.expected_conversation_lifecycle_version,
            require_versions=(
                prepared.expected_language_version is not None
            ),
        )

        # Reject stale generation results.

        if (
            conversation.updated_at
            != prepared.conversation_updated_at
        ):
            raise ConversationConflictError(
                "Conversation changed during AI generation"
            )

        # Trusted internal authorization checkpoint.
        if authorize is not None:

            if not callable(authorize):
                raise ConversationValidationError(
                    "Invalid generation authorization"
                )

            authorize(db)

        # Calculate lead qualification using the locked
        # conversation and trusted server-side data.

        lead_qualification = qualify_conversation_message(
            db=db,
            organization_id=prepared.organization_id,
            employee_id=prepared.employee_id,
            conversation_id=prepared.conversation_id,
            intent_detection=intent_detection,
        )

        # Ensure deterministic ordering of the new
        # user and assistant messages.
        #
        # Action persistence independently verifies the
        # chronological customer message count and rejects
        # inconsistent qualification data.

        user_created_at = max(
            datetime.now(timezone.utc),
            conversation.updated_at
            + timedelta(microseconds=1),
        )

        assistant_created_at = (
            user_created_at
            + timedelta(microseconds=1)
        )

        # Construct the customer message.

        user_message = Message(
            id=uuid4(),
            conversation_id=conversation.id,
            role="user",
            content=validated_content,
            metadata_={
                "intent_detection": intent_detection.model_dump(
                    mode="json"
                ),
                "lead_qualification": lead_qualification.model_dump(
                    mode="json"
                ),
            },
            created_at=user_created_at,
        )

        # Construct the generated assistant message.


        # Construct generation metadata without changing
        # the legacy metadata structure when context
        # resolution is disabled.

        generation_payload = generation.model_dump(
            mode="json"
        )

        if generation.context_resolution is None:

            generation_payload.pop(
                "context_resolution",
                None,
            )

        # Construct the generated assistant message.

        assistant_message = Message(
            id=uuid4(),
            conversation_id=conversation.id,
            role="assistant",
            content=response.content,
            metadata_={
                "generated_by_ai": (
                    response.provider != SAFETY_PROVIDER
                ),
                **generation_payload,
            },
            created_at=assistant_created_at,
        )


        # Update the conversation timestamp.

        conversation.updated_at = assistant_created_at

        # Invalidate the previous summary because
        # new messages have been added.

        conversation.summary = None
        conversation.summary_updated_at = None

        # Add both messages to the same transaction.

        db.add_all(
            [
                user_message,
                assistant_message,
            ]
        )

        # Flush both messages before action persistence.
        # The source customer message must exist in
        # the current database transaction.

        db.flush()

        # Select and persist the internal AI action.
        #
        # The action shares the same database transaction
        # as both messages and conversation updates.

        ai_action = persist_conversation_action(
            db=db,
            organization_id=prepared.organization_id,
            employee_id=prepared.employee_id,
            conversation_id=conversation.id,
            source_message_id=user_message.id,
            content=validated_content,
            intent_detection=intent_detection,
            lead_qualification=lead_qualification,
        )

        # Build compact action metadata.
        # The full execution result remains in ai_actions.

        action_metadata = {
            "id": str(ai_action.id),
            "action_type": ai_action.action_type,
            "priority": ai_action.priority,
            "status": ai_action.status,
            "qualification_score": (
                ai_action.qualification_score
            ),
            "engine_version": ai_action.engine_version,
        }

        # Assign a new dictionary so SQLAlchemy detects
        # the JSONB metadata modification.

        user_message.metadata_ = {
            **(user_message.metadata_ or {}),
            "ai_action": action_metadata,
        }

        # Flush the metadata update before constructing
        # the final response.

        db.flush()

        # Build and validate the response before committing.
        # This avoids a post-commit refresh failure.

        result = ConversationGenerationResponse(
            conversation_id=conversation.id,
            user_message=serialize_generated_message(
                user_message
            ),
            assistant_message=serialize_generated_message(
                assistant_message
            ),
            generation=generation,
            intent_detection=intent_detection,
            lead_qualification=lead_qualification,
            ai_action=ai_action,
        )

        # Validate the consistency of the complete response.
        #
        # The persisted action must belong to the same
        # conversation and source customer message.
        #
        # Intent, qualification and action metadata must
        # remain consistent with the returned response.

        if (
            result.ai_action != ai_action
            or result.conversation_id != conversation.id
            or result.user_message.id
            != ai_action.source_message_id
            or result.user_message.conversation_id
            != conversation.id
            or result.assistant_message.conversation_id
            != conversation.id
            or result.user_message.role != "user"
            or result.assistant_message.role != "assistant"
            or result.lead_qualification != lead_qualification
            or result.intent_detection != intent_detection
            or (result.user_message.metadata or {}).get(
                "ai_action"
            ) != action_metadata
        ):
            raise ConversationPersistenceError(
                "Inconsistent conversation action response"
            )

        # Verify context metadata consistency before
        # committing the complete transaction.

        if result.generation != generation:

            raise ConversationPersistenceError(
                "Inconsistent generation metadata"
            )

        if result.user_message.content != validated_content:

            raise ConversationPersistenceError(
                "Inconsistent original customer message"
            )

        if result.assistant_message.content != response.content:

            raise ConversationPersistenceError(
                "Inconsistent assistant response"
            )

        persisted_metadata = (
            result.assistant_message.metadata or {}
        )

        if generation.context_resolution is None:

            if "context_resolution" in persisted_metadata:

                raise ConversationPersistenceError(
                    "Unexpected persisted context metadata"
                )

        else:

            expected_context_metadata = (
                generation.context_resolution.model_dump(
                    mode="json"
                )
            )

            if (
                persisted_metadata.get(
                    "context_resolution"
                )
                != expected_context_metadata
            ):

                raise ConversationPersistenceError(
                    "Inconsistent persisted context metadata"
                )

        # Commit both messages, conversation changes,
        # action metadata and the internal AI action
        # atomically.

        # Validate the customer-facing response inside
        # the same transaction before committing.

        if validate_response is not None:

            if not callable(validate_response):
                raise ConversationValidationError(
                    "Invalid response validation callback"
                )

            validate_response(result)

        # Recheck authorization immediately before commit.
        if authorize is not None:
            authorize(db)

        db.commit()

        return result

    except (
        ConversationEngineError,
        CustomerAuthenticationError,
        CustomerSessionPersistenceError,
    ):

        # Roll back all changes when a known conversation
        # engine exception occurs.

        db.rollback()

        raise

    except Exception as exc:

        # Roll back all changes when an unexpected
        # database or execution exception occurs.

        db.rollback()

        # Log only the exception type.
        # Do not expose customer messages, credentials,
        # SQL parameters or provider response contents.

        logger.error(
            "Conversation persistence failed: error_type=%s",
            type(exc).__name__,
        )

        raise ConversationPersistenceError(
            "Failed to persist conversation generation"
        ) from None


# --------------------------------------------------
# MAIN CONVERSATION ENGINE
# --------------------------------------------------



def generate_conversation_response(
    db: Session,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    request: ConversationGenerationRequest,
    *,
    service: Optional[LLMService] = None,
    enable_context_resolution: bool = False,
) -> ConversationGenerationResponse:
    """
    Generate and persist an AI conversation response.

    Workflow:
        1. Validate conversation context.
        2. Detect customer intent.
        3. Retrieve conversation history.
        4. Resolve conversation context when enabled.
        5. Generate the AI response.
        6. Revalidate conversation state under row locks.
        7. Calculate lead qualification.
        8. Persist customer and assistant messages.
        9. Select and persist the internal AI action.
        10. Associate action metadata with the customer message.
        11. Validate and commit the complete transaction.

    Context resolution is explicitly opt-in.

    The caller must authorize organization access.

    This function requires a dedicated request-scoped
    database session and owns transaction management.
    """

    try:

        if type(enable_context_resolution) is not bool:

            raise ConversationValidationError(
                "Enable context resolution must be a boolean"
            )

        if enable_context_resolution:

            prepared = prepare_conversation_generation(
                db,
                organization_id,
                employee_id,
                conversation_id,
                request,
                service=service,
                enable_context_resolution=True,
            )

        else:

            # Preserve the original invocation contract
            # when context resolution is disabled.

            prepared = prepare_conversation_generation(
                db,
                organization_id,
                employee_id,
                conversation_id,
                request,
                service=service,
            )

        # End the read transaction before acquiring
        # persistence locks in a new transaction.
        #
        # Preparation performs no database writes.

        db.rollback()

    except (ConversationEngineError, LLMError):

        db.rollback()

        raise

    except Exception:

        db.rollback()

        logger.error(
            "Unexpected conversation preparation failure"
        )

        raise ConversationEngineError(
            "Failed to generate conversation response"
        ) from None

    # Persistence owns its commit and rollback.
    # Do not duplicate its transaction handling.

    result = persist_conversation_generation(
        db,
        prepared,
    )

    logger.info(
        "Conversation generation completed: "
        "organization_id=%s employee_id=%s "
        "conversation_id=%s",
        prepared.organization_id,
        prepared.employee_id,
        prepared.conversation_id,
    )

    return result
