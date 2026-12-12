from typing import List, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


# --------------------------------------------------
# LLM CONSTANTS
# --------------------------------------------------


MAX_MESSAGE_LENGTH = 100000
MAX_MESSAGES = 100
MAX_TOTAL_MESSAGE_LENGTH = 200000
MAX_MODEL_LENGTH = 200
MAX_PROVIDER_LENGTH = 100
MAX_OUTPUT_TOKENS = 32768
MAX_FINISH_REASON_LENGTH = 100


LLMMessageRole = Literal[
    "system",
    "user",
    "assistant",
]


# --------------------------------------------------
# LLM MESSAGE SCHEMA
# --------------------------------------------------


class LLMMessage(BaseModel):
    """Represent an individual LLM conversation message."""

    model_config = ConfigDict(
        extra="forbid",
    )

    role: LLMMessageRole

    content: str = Field(
        min_length=1,
        max_length=MAX_MESSAGE_LENGTH,
    )

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        """Reject empty or whitespace-only messages."""

        normalized = value.strip()

        if not normalized:
            raise ValueError(
                "Message content cannot be empty"
            )

        return normalized


# --------------------------------------------------
# LLM REQUEST SCHEMA
# --------------------------------------------------


class LLMRequest(BaseModel):
    """Represent a provider-independent generation request."""

    model_config = ConfigDict(
        extra="forbid",
    )

    messages: List[LLMMessage] = Field(
        min_length=1,
        max_length=MAX_MESSAGES,
    )

    model: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=MAX_MODEL_LENGTH,
    )

    temperature: Optional[float] = Field(
        default=None,
        ge=0,
        le=2,
    )

    max_output_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        le=MAX_OUTPUT_TOKENS,
        strict=True,
    )

    @field_validator("model")
    @classmethod
    def validate_model(
        cls,
        value: Optional[str],
    ) -> Optional[str]:
        """Normalize an optional model override."""

        if value is None:
            return None

        normalized = value.strip()

        if not normalized:
            raise ValueError(
                "Model cannot be empty"
            )

        return normalized

    @model_validator(mode="after")
    def validate_messages(self):
        """Validate conversation structure and size."""

        if not any(
            message.role == "user"
            for message in self.messages
        ):
            raise ValueError(
                "At least one user message is required"
            )

        if self.messages[-1].role != "user":
            raise ValueError(
                "The final message must have the user role"
            )

        non_system_seen = False

        for message in self.messages:
            if message.role == "system":
                if non_system_seen:
                    raise ValueError(
                        "System messages must appear before "
                        "conversation messages"
                    )
            else:
                non_system_seen = True

        total_length = sum(
            len(message.content)
            for message in self.messages
        )

        if total_length > MAX_TOTAL_MESSAGE_LENGTH:
            raise ValueError(
                "Total message content exceeds "
                f"{MAX_TOTAL_MESSAGE_LENGTH} characters"
            )

        return self


# --------------------------------------------------
# LLM TOKEN USAGE SCHEMA
# --------------------------------------------------


class LLMUsage(BaseModel):
    """Represent token consumption reported by a provider."""

    model_config = ConfigDict(
        extra="forbid",
    )

    input_tokens: int = Field(
        ge=0,
        strict=True,
    )

    output_tokens: int = Field(
        ge=0,
        strict=True,
    )

    total_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        strict=True,
    )

    @model_validator(mode="after")
    def validate_total_tokens(self):
        """Calculate or validate total token consumption."""

        expected_total = (
            self.input_tokens
            + self.output_tokens
        )

        if self.total_tokens is None:
            self.total_tokens = expected_total

        elif self.total_tokens != expected_total:
            raise ValueError(
                "Total tokens must equal input tokens "
                "plus output tokens"
            )

        return self


# --------------------------------------------------
# LLM RESPONSE SCHEMA
# --------------------------------------------------


class LLMAttemptedGeneration(BaseModel):
    """Preserve metadata from a rejected LLM response."""

    model_config = ConfigDict(
        extra="forbid",
    )

    provider: str = Field(
        min_length=1,
        max_length=MAX_PROVIDER_LENGTH,
    )

    model: str = Field(
        min_length=1,
        max_length=MAX_MODEL_LENGTH,
    )

    finish_reason: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=MAX_FINISH_REASON_LENGTH,
    )

    usage: Optional[LLMUsage] = None

    @field_validator(
        "provider",
        "model",
        "finish_reason",
    )
    @classmethod
    def validate_attempted_generation_text(
        cls,
        value: Optional[str],
    ) -> Optional[str]:

        if value is None:
            return None

        normalized = value.strip()

        if not normalized:
            raise ValueError(
                "Attempted generation metadata cannot be empty"
            )

        return normalized

class LLMResponse(BaseModel):
    """Represent a standardized language model response."""

    model_config = ConfigDict(
        extra="forbid",
    )

    content: str = Field(
        min_length=1,
        max_length=MAX_MESSAGE_LENGTH,
    )

    model: str = Field(
        min_length=1,
        max_length=MAX_MODEL_LENGTH,
    )

    provider: str = Field(
        min_length=1,
        max_length=MAX_PROVIDER_LENGTH,
    )

    finish_reason: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=MAX_FINISH_REASON_LENGTH,
    )

    usage: Optional[LLMUsage] = None
    attempted_generation: Optional[
        LLMAttemptedGeneration
    ] = None
    @field_validator(
        "content",
        "model",
        "provider",
        "finish_reason",
    )
    @classmethod
    def validate_response_text(
        cls,
        value: Optional[str],
    ) -> Optional[str]:
        """Reject whitespace-only response fields."""

        if value is None:
            return None

        normalized = value.strip()

        if not normalized:
            raise ValueError(
                "Response text cannot be empty"
            )

        return normalized