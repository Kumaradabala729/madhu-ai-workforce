"""Strict customer language confirmation API contracts."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class CustomerConfirmationIssuedResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    confirmation_id: UUID
    proposed_language: Literal["en", "te", "hi"]

    expected_version: int = Field(
        ge=0,
        le=2147483646,
    )

    message: str = Field(
        min_length=1,
        max_length=500,
    )

    expires_at: datetime

    @field_validator("expires_at")
    @classmethod
    def validate_expiry(cls, value):

        if (
            value.tzinfo is None
            or value.utcoffset() is None
        ):
            raise ValueError("Timezone required")

        return value


class CustomerConfirmationConsumedResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    confirmation_id: UUID
    conversation_id: UUID

    preferred_language: Literal["en", "te", "hi"]

    language_source: Literal["explicit"] = "explicit"

    language_version: int = Field(
        ge=1,
        le=2147483647,
    )

    language_updated_at: datetime

    @field_validator("language_updated_at")
    @classmethod
    def validate_timestamp(cls, value):

        if (
            value.tzinfo is None
            or value.utcoffset() is None
        ):
            raise ValueError("Timezone required")

        return value



class CustomerConfirmationDeclinedResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    status: Literal["declined"] = "declined"

    confirmation_id: UUID
    conversation_id: UUID
    declined_at: datetime

    @field_validator("declined_at")
    @classmethod
    def validate_timestamp(cls, value):

        if (
            value.tzinfo is None
            or value.utcoffset() is None
        ):
            raise ValueError("Timezone required")

        return value
