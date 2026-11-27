
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


FollowUpType = Literal[
    "call",
    "email",
    "meeting",
    "task",
]

FollowUpStatus = Literal[
    "pending",
    "completed",
    "cancelled",
]


class FollowUpCreateRequest(BaseModel):
    lead_id: str
    assigned_to: Optional[str] = None
    title: str = Field(min_length=1, max_length=150)
    description: Optional[str] = None
    follow_up_type: FollowUpType = "task"
    due_at: datetime


class FollowUpUpdateRequest(BaseModel):
    assigned_to: Optional[str] = None
    title: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=150,
    )
    description: Optional[str] = None
    follow_up_type: Optional[FollowUpType] = None
    due_at: Optional[datetime] = None


class FollowUpResponse(BaseModel):
    id: str
    organization_id: str
    lead_id: str
    assigned_to: Optional[str]
    title: str
    description: Optional[str]
    follow_up_type: str
    status: str
    due_at: datetime
    completed_at: Optional[datetime]
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)
