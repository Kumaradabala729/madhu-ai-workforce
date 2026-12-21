from datetime import datetime
from uuid import UUID


from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ConversationCreateRequest(BaseModel):
    channel: str = Field(default="web", min_length=1, max_length=30)


class ConversationUpdateRequest(BaseModel):
    status: Literal["active", "closed"]


class MessageCreateRequest(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=10000)
    metadata: Optional[dict[str, Any]] = None


class ConversationLanguageUpdateRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
    )

    language: Literal["en", "te", "hi"]

    expected_version: int = Field(
        ge=0,
        le=2147483646,
    )


class ConversationLanguageResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        from_attributes=True,
    )

    conversation_id: UUID

    preferred_language: Optional[
        Literal["en", "te", "hi"]
    ]

    language_source: Optional[
        Literal["explicit", "automatic"]
    ]

    language_updated_at: Optional[datetime]

    language_version: int = Field(
        ge=0,
        le=2147483647,
    )
