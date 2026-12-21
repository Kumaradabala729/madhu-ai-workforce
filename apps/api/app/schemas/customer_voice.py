"""Customer-facing voice response schemas."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class CustomerVoiceGeneratedResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    status: Literal["generated"] = "generated"

    conversation_id: UUID

    message_id: UUID

    language: Literal["en", "te", "hi"]

    message: str = Field(
        min_length=1,
        max_length=100000,
        repr=False,
    )

    created_at: datetime

    @field_validator("message")
    @classmethod
    def validate_message(cls, value):

        if not value.strip():
            raise ValueError("Invalid customer response")

        return value

    @field_validator("created_at")
    @classmethod
    def validate_created_at(cls, value):

        if (
            value.tzinfo is None
            or value.utcoffset() is None
        ):
            raise ValueError("Invalid response timestamp")

        return value
