from datetime import datetime
from typing import Any, Dict, Literal, Optional
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
)

from app.schemas.llm import LLMUsage
from app.schemas.intent import IntentDetectionResponse
from app.schemas.lead_qualification import LeadQualificationResponse
from app.schemas.ai_action import AIActionResponse
from app.schemas.llm import LLMAttemptedGeneration
from app.schemas.context_metadata import (
    ConversationContextMetadata,
)
# --------------------------------------------------
# GENERATION LIMITS
# --------------------------------------------------

MAX_GENERATION_MESSAGE_LENGTH = 2000

DEFAULT_HISTORY_LIMIT = 20

MAX_HISTORY_LIMIT = 50

DEFAULT_KNOWLEDGE_LIMIT = 5

MAX_KNOWLEDGE_LIMIT = 20


# --------------------------------------------------
# CONVERSATION GENERATION REQUEST
# --------------------------------------------------


class ConversationGenerationRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    content: str = Field(
        min_length=1,
        max_length=MAX_GENERATION_MESSAGE_LENGTH,
    )

    history_limit: int = Field(
        default=DEFAULT_HISTORY_LIMIT,
        ge=0,
        le=MAX_HISTORY_LIMIT,
        strict=True,
    )

    include_knowledge: bool = Field(
        default=True,
        strict=True,
    )

    knowledge_limit: int = Field(
        default=DEFAULT_KNOWLEDGE_LIMIT,
        ge=1,
        le=MAX_KNOWLEDGE_LIMIT,
        strict=True,
    )

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:

        normalized = value.strip()

        if not normalized:
            raise ValueError(
                "Message content cannot be empty"
            )

        return normalized


# --------------------------------------------------
# GENERATED MESSAGE RESPONSE
# --------------------------------------------------


class GeneratedMessageResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    id: UUID

    conversation_id: UUID

    role: Literal["user", "assistant"]

    content: str = Field(
        min_length=1,
        max_length=100000,
    )

    metadata: Optional[Dict[str, Any]] = None

    created_at: datetime


# --------------------------------------------------
# GENERATION METADATA
# --------------------------------------------------



class ConversationGenerationMetadata(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    provider: str = Field(
        min_length=1,
        max_length=100,
    )

    model: str = Field(
        min_length=1,
        max_length=200,
    )

    finish_reason: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=100,
    )

    usage: Optional[LLMUsage] = None

    attempted_generation: Optional[
        LLMAttemptedGeneration
    ] = None

    history_messages_used: int = Field(
        ge=0,
        le=MAX_HISTORY_LIMIT,
        strict=True,
    )

    knowledge_enabled: bool = Field(
        strict=True,
    )

    context_resolution: Optional[
        ConversationContextMetadata
    ] = None

    @field_validator(
        "provider",
        "model",
        "finish_reason",
    )
    @classmethod
    def validate_generation_text(
        cls,
        value: Optional[str],
    ) -> Optional[str]:

        if value is None:
            return None

        normalized = value.strip()

        if not normalized:

            raise ValueError(
                "Generation metadata cannot be empty"
            )

        return normalized

    @model_serializer(mode="wrap")
    def serialize_generation_metadata(
        self,
        handler,
    ):
        """
        Preserve legacy generation metadata when
        conversation context resolution is disabled.

        Only the new optional context field is omitted
        when unavailable. Existing nullable metadata
        fields retain their original serialization.
        """

        payload = handler(self)

        if self.context_resolution is None:

            payload.pop(
                "context_resolution",
                None,
            )

        return payload



# --------------------------------------------------
# CONVERSATION GENERATION RESPONSE
# --------------------------------------------------



class ConversationGenerationResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    conversation_id: UUID

    user_message: GeneratedMessageResponse

    assistant_message: GeneratedMessageResponse

    generation: ConversationGenerationMetadata

    intent_detection: Optional[
        IntentDetectionResponse
    ] = None

    lead_qualification: Optional[
        LeadQualificationResponse
    ] = None

    ai_action: Optional[
        AIActionResponse
    ] = None
