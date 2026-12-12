
from typing import Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from app.schemas.conversation_context import (
    CONTEXT_RESOLUTION_VERSION,
    MAX_CONTEXT_HISTORY_MESSAGES,
    MAX_CONTEXT_SUBJECT_LENGTH,
    ContextAttribute,
    ContextResolutionType,
    ContextSubjectSource,
    ConversationContextResolution,
)


CONTEXT_METADATA_VERSION = "1.0.0"


class ConversationContextMetadata(BaseModel):
    """
    Compact conversation context metadata.

    This schema records how the customer message
    was interpreted without duplicating message
    content, retrieval queries or knowledge data.

    Context metadata is advisory and does not
    establish factual business information.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
    )

    version: Literal["1.0.0"] = (
        CONTEXT_METADATA_VERSION
    )

    resolution_type: ContextResolutionType

    resolved_subject: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=MAX_CONTEXT_SUBJECT_LENGTH,
    )

    previous_subject: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=MAX_CONTEXT_SUBJECT_LENGTH,
    )

    requested_attribute: ContextAttribute

    subject_source: ContextSubjectSource

    history_messages_used: int = Field(
        ge=0,
        le=MAX_CONTEXT_HISTORY_MESSAGES,
    )

    requires_clarification: bool

    @model_validator(mode="after")
    def validate_metadata(
        self,
    ) -> "ConversationContextMetadata":

        # Reuse the existing resolution schema
        # to validate context relationships.
        #
        # Placeholder content is used only for
        # structural validation and is not stored.

        resolution = ConversationContextResolution(
            version=CONTEXT_RESOLUTION_VERSION,
            original_message="Metadata validation",
            retrieval_query=(
                None
                if self.requires_clarification
                else "Metadata validation"
            ),
            resolution_type=self.resolution_type,
            resolved_subject=self.resolved_subject,
            previous_subject=self.previous_subject,
            requested_attribute=self.requested_attribute,
            subject_source=self.subject_source,
            history_messages_used=(
                self.history_messages_used
            ),
            requires_clarification=(
                self.requires_clarification
            ),
        )

        # Reject noncanonical subject values rather
        # than silently modifying persisted metadata.

        if (
            resolution.resolved_subject
            != self.resolved_subject
            or resolution.previous_subject
            != self.previous_subject
        ):

            raise ValueError(
                "Context metadata contains "
                "noncanonical subject values"
            )

        return self

    @classmethod
    def from_resolution(
        cls,
        resolution: ConversationContextResolution,
    ) -> "ConversationContextMetadata":
        """
        Build compact metadata from a validated
        conversation context resolution.
        """

        if not isinstance(
            resolution,
            ConversationContextResolution,
        ):

            raise ValueError(
                "Invalid conversation context resolution"
            )

        validated = (
            ConversationContextResolution.model_validate(
                resolution.model_dump()
            )
        )

        return cls(
            resolution_type=validated.resolution_type,
            resolved_subject=validated.resolved_subject,
            previous_subject=validated.previous_subject,
            requested_attribute=(
                validated.requested_attribute
            ),
            subject_source=validated.subject_source,
            history_messages_used=(
                validated.history_messages_used
            ),
            requires_clarification=(
                validated.requires_clarification
            ),
        )
