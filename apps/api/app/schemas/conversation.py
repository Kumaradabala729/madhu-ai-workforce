
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class ConversationCreateRequest(BaseModel):
    channel: str = Field(default="web", min_length=1, max_length=30)


class ConversationUpdateRequest(BaseModel):
    status: Literal["active", "closed"]


class MessageCreateRequest(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=10000)
    metadata: Optional[dict[str, Any]] = None
