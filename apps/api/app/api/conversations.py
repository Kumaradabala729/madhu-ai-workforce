
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    status,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session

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
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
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

    filters = [
        Conversation.organization_id == organization_uuid,
        Conversation.ai_employee_id == employee.id,
    ]

    if conversation_status is not None:
        filters.append(
            Conversation.status == conversation_status
        )

    total = db.execute(
        select(func.count(Conversation.id)).where(*filters)
    ).scalar_one()

    query = (
        select(Conversation)
        .where(*filters)
        .order_by(
            Conversation.created_at.desc(),
            Conversation.id.desc(),
        )
        .offset((page - 1) * limit)
        .limit(limit)
    )

    conversations = db.execute(query).scalars().all()

    return {
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": (total + limit - 1) // limit,
        "has_next": page < (total + limit - 1) // limit,
        "has_previous": page > 1,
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
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=50, ge=1, le=100),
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

    filters = [
        Message.conversation_id == conversation.id,
    ]

    total = db.execute(
        select(func.count(Message.id)).where(*filters)
    ).scalar_one()

    query = (
        select(Message)
        .where(*filters)
        .order_by(
            Message.created_at.asc(),
            Message.id.asc(),
        )
        .offset((page - 1) * limit)
        .limit(limit)
    )

    messages = db.execute(query).scalars().all()

    return {
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": (total + limit - 1) // limit,
        "has_next": page < (total + limit - 1) // limit,
        "has_previous": page > 1,
        "messages": [
            serialize_message(message)
            for message in messages
        ],
    }
