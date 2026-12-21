"""Strict public customer session response contracts."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    hash_customer_token,
)


class CustomerSessionResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        hide_input_in_errors=True,
    )

    session_id: UUID
    organization_id: UUID
    employee_id: UUID
    conversation_id: UUID
    expires_at: datetime

    @field_validator("expires_at")
    @classmethod
    def validate_expiry(cls, value):

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Timezone-aware expiry required")

        return value


class CustomerSessionIssuedResponse(CustomerSessionResponse):

    access_token: str = Field(
        min_length=48,
        max_length=48,
        repr=False,
    )

    token_type: Literal["bearer"] = "bearer"

    @field_validator("access_token")
    @classmethod
    def validate_token(cls, value):

        try:
            hash_customer_token(value)
        except CustomerAuthenticationError:
            raise ValueError("Invalid issued credential") from None

        return value
