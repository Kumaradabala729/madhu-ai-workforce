
import uuid
from uuid import UUID
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import exists, or_
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from app.services.conversation_summary import generate_conversation_summary
from app.core.security import require_admin
from app.db.session import get_db
from app.models.ai_employee import AIEmployee
from app.models.conversation import Conversation
from app.models.message import Message
from app.schemas.conversation import (
    ConversationCreateRequest,
    ConversationUpdateRequest,
    MessageCreateRequest,
)
from app.schemas.conversation_generation import (
    ConversationGenerationRequest,
    ConversationGenerationResponse,
)

from app.services.conversation_engine import (
    generate_conversation_response,
    ConversationEngineError,
    ConversationValidationError,
    ConversationNotFoundError,
    ConversationAccessError,
    ConversationStateError,
    ConversationHistoryError,
    ConversationPersistenceError,
    ConversationConflictError,
)

from app.services.llm_providers.base import (
    LLMError,
    LLMDisabledError,
    LLMConfigurationError,
    LLMAuthenticationError,
    LLMRequestError,
    LLMResponseError,
    LLMTimeoutError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMProviderError,
)


from app.schemas.conversation import (
    ConversationLanguageUpdateRequest,
    ConversationLanguageResponse,
)

from app.services.conversation_language_service import (
    ConversationLanguageValidationError,
    ConversationLanguageNotFoundError,
    ConversationLanguageStateError,
    ConversationLanguageConflictError,
    ConversationLanguagePersistenceError,
    get_conversation_language,
    set_explicit_conversation_language,
)

router = APIRouter(
    prefix="/api/organizations/{organization_id}/ai-employees/{employee_id}/conversations",
    tags=["Conversations"],
)


# --------------------------------------------------
# VALIDATION HELPERS
# --------------------------------------------------

def validate_organization_id(organization_id: str, current_user):
    try:
        organization_uuid = uuid.UUID(organization_id)
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=400,
            detail="Invalid organization ID",
        )

    if organization_uuid != current_user.organization_id:
        raise HTTPException(
            status_code=403,
            detail="Access denied to this organization",
        )

    return organization_uuid


def validate_employee_id(employee_id: str) -> uuid.UUID:
    try:
        return uuid.UUID(employee_id)
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=400,
            detail="Invalid AI employee ID",
        )


def validate_conversation_id(conversation_id: str) -> uuid.UUID:
    try:
        return uuid.UUID(conversation_id)
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(
            status_code=400,
            detail="Invalid conversation ID",
        )


# --------------------------------------------------
# DATABASE LOOKUP HELPERS
# --------------------------------------------------

def get_employee(
    db: Session,
    organization_uuid: uuid.UUID,
    employee_uuid: uuid.UUID,
) -> AIEmployee:

    statement = select(AIEmployee).where(
        AIEmployee.id == employee_uuid,
        AIEmployee.organization_id == organization_uuid,
    )

    employee = db.execute(statement).scalar_one_or_none()

    if employee is None:
        raise HTTPException(
            status_code=404,
            detail="AI employee not found",
        )

    return employee


def get_conversation(
    db: Session,
    organization_uuid: uuid.UUID,
    employee_uuid: uuid.UUID,
    conversation_uuid: uuid.UUID,
) -> Conversation:

    statement = select(Conversation).where(
        Conversation.id == conversation_uuid,
        Conversation.organization_id == organization_uuid,
        Conversation.ai_employee_id == employee_uuid,
    )

    conversation = db.execute(statement).scalar_one_or_none()

    if conversation is None:
        raise HTTPException(
            status_code=404,
            detail="Conversation not found",
        )

    return conversation


# --------------------------------------------------
# SERIALIZATION HELPERS
# --------------------------------------------------


def serialize_conversation(conversation: Conversation) -> dict:
    return {
        "id": str(conversation.id),
        "organization_id": str(conversation.organization_id),
        "ai_employee_id": str(conversation.ai_employee_id),
        "status": conversation.status,
        "channel": conversation.channel,
        "summary": conversation.summary,
        "summary_updated_at": (
            conversation.summary_updated_at.isoformat()
            if conversation.summary_updated_at else None
        ),
        "created_at": (
            conversation.created_at.isoformat()
            if conversation.created_at else None
        ),
        "updated_at": (
            conversation.updated_at.isoformat()
            if conversation.updated_at else None
        ),
    }



def serialize_message(message: Message) -> dict:
    return {
        "id": str(message.id),
        "conversation_id": str(message.conversation_id),
        "role": message.role,
        "content": message.content,
        "metadata": message.metadata_,
        "created_at": (
            message.created_at.isoformat()
            if message.created_at else None
        ),
    }


# --------------------------------------------------
# 1. CREATE CONVERSATION
# --------------------------------------------------

@router.post("", status_code=status.HTTP_201_CREATED)
def create_conversation(
    organization_id: str,
    employee_id: str,
    request: ConversationCreateRequest,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):

    organization_uuid = validate_organization_id(
        organization_id, current_user
    )

    employee_uuid = validate_employee_id(employee_id)

    employee = get_employee(
        db,
        organization_uuid,
        employee_uuid,
    )

    channel = request.channel.strip()

    if not channel:
        raise HTTPException(
            status_code=422,
            detail="Channel cannot be empty",
        )

    conversation = Conversation(
        organization_id=organization_uuid,
        ai_employee_id=employee.id,
        status="active",
        channel=channel,
    )

    try:
        db.add(conversation)
        db.commit()
        db.refresh(conversation)

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to create conversation",
        )

    return {
        "conversation": serialize_conversation(conversation)
    }


# --------------------------------------------------
# 2. LIST CONVERSATIONS
# --------------------------------------------------

@router.get("")
def list_conversations(
    organization_id: str,
    employee_id: str,
    conversation_status: Optional[str] = Query(
        default=None,
        alias="status",
    ),
    channel: Optional[str] = Query(
        default=None,
        max_length=30,
    ),
    search: Optional[str] = Query(
        default=None,
        min_length=1,
        max_length=200,
    ),
    limit: int = Query(default=20, ge=1, le=100),
    cursor_created_at: Optional[datetime] = Query(default=None),
    cursor_id: Optional[str] = Query(default=None),
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )
    employee_uuid = validate_employee_id(employee_id)

    employee = get_employee(
        db,
        organization_uuid,
        employee_uuid,
    )

    allowed_statuses = {"active", "closed"}

    if (
        conversation_status is not None
        and conversation_status not in allowed_statuses
    ):
        raise HTTPException(
            status_code=422,
            detail="Invalid conversation status",
        )

    if (cursor_created_at is None) != (cursor_id is None):
        raise HTTPException(
            status_code=422,
            detail="Both cursor_created_at and cursor_id are required",
        )

    cursor_uuid = None

    if cursor_id is not None:
        try:
            cursor_uuid = UUID(cursor_id)
        except ValueError:
            raise HTTPException(
                status_code=422,
                detail="Invalid cursor_id",
            )

    filters = [
        Conversation.organization_id == organization_uuid,
        Conversation.ai_employee_id == employee.id,
    ]

    if conversation_status is not None:
        filters.append(
            Conversation.status == conversation_status
        )

    if channel is not None:
        filters.append(
            Conversation.channel == channel
        )

    if search is not None:
        search_term = f"%{search.strip()}%"

        filters.append(
            exists(
                select(Message.id).where(
                    Message.conversation_id == Conversation.id,
                    Message.content.ilike(search_term),
                )
            )
        )

    if cursor_created_at is not None:
        filters.append(
            or_(
                Conversation.created_at < cursor_created_at,
                (
                    (Conversation.created_at == cursor_created_at)
                    & (Conversation.id < cursor_uuid)
                ),
            )
        )

    query = (
        select(Conversation)
        .where(*filters)
        .order_by(
            Conversation.created_at.desc(),
            Conversation.id.desc(),
        )
        .limit(limit + 1)
    )

    results = db.execute(query).scalars().all()

    has_next = len(results) > limit
    conversations = results[:limit]

    next_cursor = None

    if has_next and conversations:
        last_conversation = conversations[-1]

        next_cursor = {
            "created_at": last_conversation.created_at.isoformat(),
            "id": str(last_conversation.id),
        }

    return {
        "limit": limit,
        "has_next": has_next,
        "next_cursor": next_cursor,
        "conversations": [
            serialize_conversation(conversation)
            for conversation in conversations
        ],
    }


# --------------------------------------------------
# 3. RETRIEVE CONVERSATION
# --------------------------------------------------

@router.get("/{conversation_id}")
def retrieve_conversation(
    organization_id: str,
    employee_id: str,
    conversation_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):

    organization_uuid = validate_organization_id(
        organization_id, current_user
    )

    employee_uuid = validate_employee_id(employee_id)

    conversation_uuid = validate_conversation_id(
        conversation_id
    )

    conversation = get_conversation(
        db,
        organization_uuid,
        employee_uuid,
        conversation_uuid,
    )

    return {
        "conversation": serialize_conversation(conversation)
    }


# --------------------------------------------------
# 4. UPDATE CONVERSATION STATUS
# --------------------------------------------------

@router.patch("/{conversation_id}")
def update_conversation(
    organization_id: str,
    employee_id: str,
    conversation_id: str,
    request: ConversationUpdateRequest,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):

    organization_uuid = validate_organization_id(
        organization_id, current_user
    )

    employee_uuid = validate_employee_id(employee_id)

    conversation_uuid = validate_conversation_id(
        conversation_id
    )

    conversation = get_conversation(
        db,
        organization_uuid,
        employee_uuid,
        conversation_uuid,
    )

    conversation.status = request.status

    try:
        db.commit()
        db.refresh(conversation)

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to update conversation",
        )

    return {
        "conversation": serialize_conversation(conversation)
    }


# --------------------------------------------------
# 5. CREATE MESSAGE
# --------------------------------------------------

@router.post(
    "/{conversation_id}/messages",
    status_code=status.HTTP_201_CREATED,
)
def create_message(
    organization_id: str,
    employee_id: str,
    conversation_id: str,
    request: MessageCreateRequest,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):

    organization_uuid = validate_organization_id(
        organization_id, current_user
    )

    employee_uuid = validate_employee_id(employee_id)

    conversation_uuid = validate_conversation_id(
        conversation_id
    )

    conversation = get_conversation(
        db,
        organization_uuid,
        employee_uuid,
        conversation_uuid,
    )

    if conversation.status != "active":
        raise HTTPException(
            status_code=409,
            detail="Cannot add messages to a closed conversation",
        )

    content = request.content.strip()

    if not content:
        raise HTTPException(
            status_code=422,
            detail="Message content cannot be empty",
        )

    message = Message(
        conversation_id=conversation.id,
        role=request.role,
        content=content,
        metadata_=request.metadata,
    )

    conversation.updated_at = datetime.now(timezone.utc)

    try:
        db.add(message)
        db.commit()
        db.refresh(message)

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to create message",
        )

    return {
        "message": serialize_message(message)
    }


# --------------------------------------------------
# 6. LIST MESSAGES
# --------------------------------------------------

@router.get("/{conversation_id}/messages")
def list_messages(
    organization_id: str,
    employee_id: str,
    conversation_id: str,
    limit: int = Query(default=50, ge=1, le=100),
    cursor_created_at: Optional[datetime] = Query(default=None),
    cursor_id: Optional[str] = Query(default=None),
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    organization_uuid = validate_organization_id(
        organization_id, current_user
    )

    employee_uuid = validate_employee_id(employee_id)

    conversation_uuid = validate_conversation_id(
        conversation_id
    )

    conversation = get_conversation(
        db,
        organization_uuid,
        employee_uuid,
        conversation_uuid,
    )

    if (cursor_created_at is None) != (cursor_id is None):
        raise HTTPException(
            status_code=422,
            detail="Both cursor_created_at and cursor_id are required",
        )

    cursor_uuid = None

    if cursor_id is not None:
        try:
            cursor_uuid = UUID(cursor_id)
        except ValueError:
            raise HTTPException(
                status_code=422,
                detail="Invalid cursor_id",
            )

    filters = [
        Message.conversation_id == conversation.id,
    ]

    if cursor_created_at is not None:
        filters.append(
            or_(
                Message.created_at < cursor_created_at,
                (
                    (Message.created_at == cursor_created_at)
                    & (Message.id < cursor_uuid)
                ),
            )
        )

    query = (
        select(Message)
        .where(*filters)
        .order_by(
            Message.created_at.desc(),
            Message.id.desc(),
        )
        .limit(limit + 1)
    )

    results = db.execute(query).scalars().all()

    has_next = len(results) > limit
    messages = results[:limit]

    next_cursor = None

    if has_next and messages:
        oldest_message = messages[-1]

        next_cursor = {
            "created_at": oldest_message.created_at.isoformat(),
            "id": str(oldest_message.id),
        }

    # Return messages chronologically for chat display.
    messages.reverse()

    return {
        "limit": limit,
        "has_next": has_next,
        "next_cursor": next_cursor,
        "messages": [
            serialize_message(message)
            for message in messages
        ],
    }

# --------------------------------------------------
# 7. GENERATE CONVERSATION SUMMARY
# --------------------------------------------------

@router.post("/{conversation_id}/summary")
def create_conversation_summary(
    organization_id: str,
    employee_id: str,
    conversation_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    employee_uuid = validate_employee_id(employee_id)
    conversation_uuid = validate_conversation_id(conversation_id)

    conversation = get_conversation(
        db,
        organization_uuid,
        employee_uuid,
        conversation_uuid,
    )

    # Retrieve the latest 12 messages.
    statement = (
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(
            Message.created_at.desc(),
            Message.id.desc(),
        )
        .limit(12)
    )

    messages = db.execute(statement).scalars().all()

    if not messages:
        raise HTTPException(
            status_code=422,
            detail="Cannot generate summary for an empty conversation",
        )

    # Restore chronological order before summarization.
    messages.reverse()

    summary = generate_conversation_summary(messages)

    if not summary:
        raise HTTPException(
            status_code=422,
            detail="Unable to generate summary from conversation messages",
        )

    conversation.summary = summary
    conversation.summary_updated_at = datetime.now(timezone.utc)

    try:
        db.commit()
        db.refresh(conversation)

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Failed to save conversation summary",
        )

    return {
        "conversation_id": str(conversation.id),
        "summary": conversation.summary,
        "summary_updated_at": (
            conversation.summary_updated_at.isoformat()
            if conversation.summary_updated_at else None
        ),
        "messages_used": len(messages),
    }


# --------------------------------------------------
# 8. RETRIEVE CONVERSATION SUMMARY
# --------------------------------------------------

@router.get("/{conversation_id}/summary")
def retrieve_conversation_summary(
    organization_id: str,
    employee_id: str,
    conversation_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):
    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    employee_uuid = validate_employee_id(employee_id)
    conversation_uuid = validate_conversation_id(conversation_id)

    conversation = get_conversation(
        db,
        organization_uuid,
        employee_uuid,
        conversation_uuid,
    )

    return {
        "conversation_id": str(conversation.id),
        "summary": conversation.summary,
        "summary_updated_at": (
            conversation.summary_updated_at.isoformat()
            if conversation.summary_updated_at else None
        ),
    }
# --------------------------------------------------
# GENERATE AI CONVERSATION RESPONSE
# --------------------------------------------------


@router.post(
    "/{conversation_id}/generate",
    response_model=ConversationGenerationResponse,
    status_code=status.HTTP_201_CREATED,
)
def generate_conversation_message(
    organization_id: str,
    employee_id: str,
    conversation_id: str,
    request: ConversationGenerationRequest,
    db: Session = Depends(get_db),
    current_user=Depends(require_admin),
):
    """
    Generate and persist an AI conversation response.

    Requires an authorized organization administrator,
    an active AI employee, and an active conversation.
    """

    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    employee_uuid = validate_employee_id(
        employee_id,
    )

    conversation_uuid = validate_conversation_id(
        conversation_id,
    )

    try:

        return generate_conversation_response(
            db,
            organization_uuid,
            employee_uuid,
            conversation_uuid,
            request,
        )

    except ConversationValidationError:

        raise HTTPException(
            status_code=422,
            detail="Invalid conversation generation request",
        ) from None

    except ConversationNotFoundError:

        raise HTTPException(
            status_code=404,
            detail="Conversation or AI employee not found",
        ) from None

    except ConversationAccessError:

        raise HTTPException(
            status_code=403,
            detail="Access denied to conversation",
        ) from None

    except ConversationStateError:

        raise HTTPException(
            status_code=409,
            detail=(
                "Conversation and AI employee "
                "must both be active"
            ),
        ) from None

    except ConversationConflictError:

        raise HTTPException(
            status_code=409,
            detail=(
                "Conversation changed during generation. "
                "Please retry the request."
            ),
        ) from None

    except LLMDisabledError:

        raise HTTPException(
            status_code=503,
            detail="AI generation is currently disabled",
        ) from None

    except (
        LLMConfigurationError,
        LLMAuthenticationError,
    ):

        raise HTTPException(
            status_code=503,
            detail="AI generation is currently unavailable",
        ) from None

    except LLMTimeoutError:

        raise HTTPException(
            status_code=504,
            detail="AI generation request timed out",
        ) from None

    except LLMRateLimitError:

        raise HTTPException(
            status_code=429,
            detail=(
                "AI generation rate limit reached. "
                "Please try again later."
            ),
        ) from None

    except LLMConnectionError:

        raise HTTPException(
            status_code=503,
            detail="Unable to connect to AI provider",
        ) from None

    except (
        LLMRequestError,
        LLMResponseError,
        LLMProviderError,
    ):

        raise HTTPException(
            status_code=502,
            detail="AI provider could not generate a response",
        ) from None

    except ConversationHistoryError:

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve conversation history",
        ) from None

    except ConversationPersistenceError:

        raise HTTPException(
            status_code=500,
            detail="Unable to save generated conversation",
        ) from None

    except (ConversationEngineError, LLMError):

        raise HTTPException(
            status_code=500,
            detail="Unable to generate conversation response",
        ) from None

# --------------------------------------------------
# CONVERSATION LANGUAGE PREFERENCES
# --------------------------------------------------

def _language_http_error(error):

    if isinstance(
        error,
        ConversationLanguageValidationError,
    ):
        return HTTPException(
            status_code=422,
            detail="Invalid language request",
        )

    if isinstance(
        error,
        ConversationLanguageNotFoundError,
    ):
        return HTTPException(
            status_code=404,
            detail="Conversation not found",
        )

    if isinstance(
        error,
        ConversationLanguageConflictError,
    ):
        return HTTPException(
            status_code=409,
            detail="Conversation language has changed",
        )

    if isinstance(
        error,
        ConversationLanguageStateError,
    ):
        return HTTPException(
            status_code=409,
            detail="Conversation language cannot be modified",
        )

    return HTTPException(
        status_code=500,
        detail="Conversation language operation failed",
    )


def _rollback_language_transaction(db):

    try:
        db.rollback()

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Conversation language operation failed",
        ) from None


@router.get(
    "/{conversation_id}/language",
    response_model=ConversationLanguageResponse,
)
def retrieve_conversation_language(
    organization_id: str,
    employee_id: str,
    conversation_id: str,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):

    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    employee_uuid = validate_employee_id(employee_id)

    conversation_uuid = validate_conversation_id(
        conversation_id
    )

    try:

        get_employee(
            db,
            organization_uuid,
            employee_uuid,
        )

        result = get_conversation_language(
            db,
            organization_id=organization_uuid,
            employee_id=employee_uuid,
            conversation_id=conversation_uuid,
        )

        return ConversationLanguageResponse.model_validate(
            result
        )

    except HTTPException:
        raise

    except Exception as error:

        _rollback_language_transaction(db)

        raise _language_http_error(error) from None


@router.patch(
    "/{conversation_id}/language",
    response_model=ConversationLanguageResponse,
)
def update_conversation_language(
    organization_id: str,
    employee_id: str,
    conversation_id: str,
    request: ConversationLanguageUpdateRequest,
    current_user=Depends(require_admin),
    db: Session = Depends(get_db),
):

    organization_uuid = validate_organization_id(
        organization_id,
        current_user,
    )

    employee_uuid = validate_employee_id(employee_id)

    conversation_uuid = validate_conversation_id(
        conversation_id
    )

    try:

        get_employee(
            db,
            organization_uuid,
            employee_uuid,
        )

        result = set_explicit_conversation_language(
            db,
            organization_id=organization_uuid,
            employee_id=employee_uuid,
            conversation_id=conversation_uuid,
            language=request.language,
            expected_version=request.expected_version,
        )

        response = (
            ConversationLanguageResponse.model_validate(
                result
            )
        )

        db.commit()

        return response

    except HTTPException:

        _rollback_language_transaction(db)

        raise

    except Exception as error:

        _rollback_language_transaction(db)

        raise _language_http_error(error) from None
