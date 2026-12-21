"""Strict public customer voice response envelopes."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)

from app.schemas.customer_language_confirmation import (
    CustomerConfirmationIssuedResponse,
)


class CustomerVoiceHTTPBase(BaseModel):

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    operation_id: UUID


class CustomerVoiceHTTPGenerated(CustomerVoiceHTTPBase):

    status: Literal["completed"] = "completed"

    replayed: bool

    result_type: Literal["generated"] = "generated"

    result: CustomerVoiceGeneratedResponse = Field(
        repr=False,
    )


class CustomerVoiceHTTPConfirmation(CustomerVoiceHTTPBase):

    status: Literal["completed"] = "completed"

    replayed: bool

    result_type: Literal[
        "confirmation_required"
    ] = "confirmation_required"

    result: CustomerConfirmationIssuedResponse = Field(
        repr=False,
    )


class CustomerVoiceHTTPIncomplete(CustomerVoiceHTTPBase):

    status: Literal[
        "processing",
        "failed",
        "recovery_required",
    ]

    replayed: Literal[False] = False
