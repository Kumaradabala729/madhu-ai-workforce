"""Strict schemas for trusted organization onboarding."""

from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    SecretStr,
    field_validator,
)


class OrganizationOnboardingRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    organization_name: str = Field(
        min_length=2,
        max_length=255,
    )

    organization_slug: str = Field(
        min_length=2,
        max_length=100,
        pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$",
    )

    owner_name: str = Field(
        min_length=2,
        max_length=255,
    )

    owner_email: EmailStr = Field(
        max_length=255,
        repr=False,
    )

    password: SecretStr = Field(
        min_length=12,
        max_length=128,
        repr=False,
        exclude=True,
    )

    @field_validator(
        "organization_name",
        "owner_name",
        mode="before",
    )
    @classmethod
    def normalize_name(cls, value):

        if type(value) is not str:
            raise ValueError("Invalid name")

        if len(value) > 255:
            raise ValueError("Invalid name")

        if any(not character.isprintable() for character in value):
            raise ValueError("Invalid name")

        value = value.strip()

        if not value:
            raise ValueError("Invalid name")

        return value

    @field_validator("owner_email")
    @classmethod
    def normalize_email(cls, value):

        return value.lower()

    @field_validator("password")
    @classmethod
    def validate_password(cls, value):

        password = value.get_secret_value()

        if not password.strip():
            raise ValueError("Invalid password")

        if len(password.encode("utf-8")) > 512:
            raise ValueError("Invalid password")

        return value


class OrganizationOnboardingResult(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )

    organization_id: UUID
    organization_name: str
    organization_slug: str

    owner_id: UUID
    owner_name: str
    owner_email: EmailStr = Field(repr=False)
    owner_role: Literal["admin"]
