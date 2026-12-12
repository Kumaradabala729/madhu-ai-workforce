
from typing import Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


# --------------------------------------------------
# CONTEXT RESOLUTION CONFIGURATION
# --------------------------------------------------


CONTEXT_RESOLUTION_VERSION = "1.0.0"

MAX_CONTEXT_MESSAGE_LENGTH = 2000
MAX_CONTEXT_QUERY_LENGTH = 2000
MAX_CONTEXT_SUBJECT_LENGTH = 200
MAX_CONTEXT_HISTORY_MESSAGES = 50


# --------------------------------------------------
# CONTEXT RESOLUTION TYPES
# --------------------------------------------------


ContextResolutionType = Literal[
    "standalone",
    "subject_follow_up",
    "attribute_follow_up",
    "topic_switch",
    "ambiguous",
    "unresolved",
]


ContextSubjectSource = Literal[
    "current_message",
    "conversation_history",
    "none",
]


ContextAttribute = Literal[
    "general",
    "fee",
    "duration",
    "schedule",
    "admission",
    "eligibility",
    "curriculum",
    "placement",
    "discount",
    "demo",
    "learning_mode",
    "contact",
    "unknown",
]


# --------------------------------------------------
# CONTEXT RESOLUTION RESULT
# --------------------------------------------------


class ConversationContextResolution(BaseModel):
    """
    Internal result of deterministic conversation
    context resolution.

    Resolved subjects and retrieval queries are
    advisory context, not verified business facts.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
    )

    version: Literal["1.0.0"] = (
        CONTEXT_RESOLUTION_VERSION
    )

    original_message: str = Field(
        min_length=1,
        max_length=MAX_CONTEXT_MESSAGE_LENGTH,
    )

    retrieval_query: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=MAX_CONTEXT_QUERY_LENGTH,
    )

    resolution_type: ContextResolutionType = (
        "standalone"
    )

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

    requested_attribute: ContextAttribute = (
        "unknown"
    )

    subject_source: ContextSubjectSource = "none"

    history_messages_used: int = Field(
        default=0,
        ge=0,
        le=MAX_CONTEXT_HISTORY_MESSAGES,
    )

    requires_clarification: bool = False

    # --------------------------------------------------
    # FIELD VALIDATION
    # --------------------------------------------------

    @field_validator("original_message")
    @classmethod
    def validate_original_message(
        cls,
        value: str,
    ) -> str:

        if not value.strip():
            raise ValueError(
                "Original message cannot be empty"
            )

        # Preserve the original message exactly.
        return value

    @field_validator(
        "retrieval_query",
        "resolved_subject",
        "previous_subject",
    )
    @classmethod
    def normalize_optional_text(
        cls,
        value: Optional[str],
    ) -> Optional[str]:

        if value is None:
            return None

        normalized = value.strip()

        if not normalized:
            raise ValueError(
                "Context text cannot be empty"
            )

        return normalized

    # --------------------------------------------------
    # CROSS-FIELD VALIDATION
    # --------------------------------------------------

    @model_validator(mode="after")
    def validate_resolution(
        self,
    ) -> "ConversationContextResolution":

        clarification_types = {
            "ambiguous",
            "unresolved",
        }

        follow_up_types = {
            "subject_follow_up",
            "attribute_follow_up",
        }

        # Clarification status must match the
        # resolution classification.

        expected_clarification = (
            self.resolution_type
            in clarification_types
        )

        if (
            self.requires_clarification
            != expected_clarification
        ):
            raise ValueError(
                "Clarification status does not match "
                "resolution type"
            )

        # A subject must have an identified source.

        if self.resolved_subject is None:

            if self.subject_source != "none":
                raise ValueError(
                    "Subject source requires "
                    "a resolved subject"
                )

        elif self.subject_source == "none":

            raise ValueError(
                "Resolved subject requires "
                "a subject source"
            )

        # Historical context requires examined
        # conversation messages.

        if (
            self.subject_source
            == "conversation_history"
            and self.history_messages_used == 0
        ):
            raise ValueError(
                "Historical subject requires "
                "conversation history"
            )

        if (
            self.previous_subject is not None
            and self.history_messages_used == 0
        ):
            raise ValueError(
                "Previous subject requires "
                "conversation history"
            )

        # Ambiguous or unresolved context must
        # not produce a guessed retrieval query.

        if self.requires_clarification:

            if self.resolved_subject is not None:
                raise ValueError(
                    "Clarification cannot contain "
                    "a resolved subject"
                )

            if self.retrieval_query is not None:
                raise ValueError(
                    "Clarification cannot contain "
                    "a retrieval query"
                )

        elif self.retrieval_query is None:

            raise ValueError(
                "Resolved context requires "
                "a retrieval query"
            )

        # Follow-up subjects must originate
        # from conversation history.

        if self.resolution_type in follow_up_types:

            if self.resolved_subject is None:
                raise ValueError(
                    "Follow-up requires "
                    "a resolved subject"
                )

            if (
                self.subject_source
                != "conversation_history"
            ):
                raise ValueError(
                    "Follow-up subject must originate "
                    "from conversation history"
                )

        # Topic switches must explicitly identify
        # both the previous and current subjects.

        if self.resolution_type == "topic_switch":

            if (
                self.previous_subject is None
                or self.resolved_subject is None
            ):
                raise ValueError(
                    "Topic switch requires previous "
                    "and current subjects"
                )

            if self.subject_source != "current_message":
                raise ValueError(
                    "Topic switch subject must originate "
                    "from the current message"
                )

            previous = " ".join(
                self.previous_subject.casefold().split()
            )

            current = " ".join(
                self.resolved_subject.casefold().split()
            )

            if previous == current:
                raise ValueError(
                    "Topic switch requires "
                    "a different subject"
                )

        if (
            self.resolution_type == "standalone"
            and self.subject_source
            == "conversation_history"
        ):
            raise ValueError(
                "Standalone subject cannot originate "
                "from conversation history"
            )

        return self
