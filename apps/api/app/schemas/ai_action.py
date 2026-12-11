
from datetime import datetime
from typing import Literal, Optional
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from app.schemas.lead_qualification import (
    LeadQualificationResponse,
    QualificationAction,
    QualificationPriority,
)


# --------------------------------------------------
# ACTION ENGINE CONSTANTS
# --------------------------------------------------

ACTION_ENGINE_VERSION = "1.0.0"

MAX_ACTION_MESSAGE_LENGTH = 1000

MAX_ACTION_REASON_LENGTH = 500

MAX_ACTION_PAGE_SIZE = 100

DEFAULT_ACTION_PAGE_SIZE = 20


# --------------------------------------------------
# ACTION TYPES
# --------------------------------------------------

ActionType = QualificationAction

ActionPriority = QualificationPriority

ActionStatus = Literal[
    "pending",
    "completed",
    "deferred",
    "blocked",
    "failed",
]

ActionSource = Literal[
    "conversation_qualification",
]

ActionOutcome = Literal[
    "information_recommended",
    "clarification_recommended",
    "nurturing_recommended",
    "follow_up_deferred",
    "admission_prioritized",
    "human_assistance_requested",
    "sales_follow_up_blocked",
    "execution_failed",
]

ActionReasonCode = Literal[
    "information_required",
    "clarification_required",
    "nurturing_required",
    "follow_up_prerequisites_missing",
    "admission_priority",
    "human_assistance_required",
    "sales_follow_up_not_allowed",
    "execution_error",
]


# --------------------------------------------------
# ACTION EXECUTION REQUEST
# --------------------------------------------------


class AIActionExecutionRequest(BaseModel):
    """
    Internal action request constructed using trusted
    conversation and qualification data.

    This schema is not intended to authorize actions
    directly from untrusted customer input.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    organization_id: UUID

    ai_employee_id: UUID

    conversation_id: UUID

    source_message_id: UUID

    qualification: LeadQualificationResponse

    source: ActionSource = "conversation_qualification"

    engine_version: Literal["1.0.0"] = (
        ACTION_ENGINE_VERSION
    )

    @field_validator(
        "organization_id",
        "ai_employee_id",
        "conversation_id",
        "source_message_id",
    )
    @classmethod
    def validate_identifier(
        cls,
        value: UUID,
    ) -> UUID:

        if value.int == 0:

            raise ValueError(
                "Action identifiers cannot be nil UUIDs"
            )

        return value


# --------------------------------------------------
# ACTION POLICY DECISION
# --------------------------------------------------


class AIActionPolicyDecision(BaseModel):
    """
    Result of evaluating an action against the
    supported execution policies.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    action_type: ActionType

    priority: ActionPriority

    allowed: bool = Field(
        strict=True,
    )

    status: Literal[
        "completed",
        "deferred",
        "blocked",
    ]

    reason_code: ActionReasonCode

    reason: str = Field(
        min_length=1,
        max_length=MAX_ACTION_REASON_LENGTH,
        strict=True,
    )

    requires_human: bool = Field(
        default=False,
        strict=True,
    )

    @field_validator("reason")
    @classmethod
    def validate_reason(
        cls,
        value: str,
    ) -> str:

        normalized = value.strip()

        if not normalized:

            raise ValueError(
                "Action policy reason cannot be empty"
            )

        return normalized

    @model_validator(mode="after")
    def validate_policy_decision(self):

        if self.allowed != (
            self.status == "completed"
        ):

            raise ValueError(
                "Action permission does not match "
                "the policy status"
            )

        expected_policies = {
            "provide_information": (
                "completed",
                "information_required",
            ),
            "clarify_requirements": (
                "completed",
                "clarification_required",
            ),
            "nurture_lead": (
                "completed",
                "nurturing_required",
            ),
            "schedule_follow_up": (
                "deferred",
                "follow_up_prerequisites_missing",
            ),
            "prioritize_admission": (
                "completed",
                "admission_priority",
            ),
            "recommend_human_assistance": (
                "completed",
                "human_assistance_required",
            ),
            "no_sales_follow_up": (
                "blocked",
                "sales_follow_up_not_allowed",
            ),
        }

        expected_status, expected_reason = (
            expected_policies[self.action_type]
        )

        if self.status != expected_status:

            raise ValueError(
                "Invalid policy status for action type"
            )

        if self.reason_code != expected_reason:

            raise ValueError(
                "Invalid policy reason for action type"
            )

        if self.requires_human != (
            self.action_type
            == "recommend_human_assistance"
        ):

            raise ValueError(
                "Invalid human assistance requirement"
            )

        if self.requires_human:

            if self.priority != "urgent":

                raise ValueError(
                    "Human assistance requires "
                    "urgent priority"
                )

        elif self.priority == "urgent":

            raise ValueError(
                "Urgent priority requires "
                "human assistance"
            )

        if (
            self.action_type == "no_sales_follow_up"
            and self.priority != "low"
        ):

            raise ValueError(
                "Blocked sales follow-up requires "
                "low priority"
            )

        return self


# --------------------------------------------------
# ACTION EXECUTION RESULT
# --------------------------------------------------


class AIActionExecutionResult(BaseModel):
    """
    Terminal outcome of an internal action.

    Completed means that the internal handler
    produced its supported result.

    It does not mean that an external communication,
    appointment or CRM modification occurred.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    action_type: ActionType

    priority: ActionPriority

    status: Literal[
        "completed",
        "deferred",
        "blocked",
        "failed",
    ]

    outcome: ActionOutcome

    reason_code: ActionReasonCode

    message: str = Field(
        min_length=1,
        max_length=MAX_ACTION_MESSAGE_LENGTH,
        strict=True,
    )

    requires_human: bool = Field(
        default=False,
        strict=True,
    )

    external_action_performed: Literal[False] = False

    crm_updated: Literal[False] = False

    engine_version: Literal["1.0.0"] = (
        ACTION_ENGINE_VERSION
    )

    @field_validator("message")
    @classmethod
    def validate_message(
        cls,
        value: str,
    ) -> str:

        normalized = value.strip()

        if not normalized:

            raise ValueError(
                "Action result message cannot be empty"
            )

        return normalized

    @field_validator(
        "external_action_performed",
        "crm_updated",
        mode="before",
    )
    @classmethod
    def validate_disabled_side_effects(
        cls,
        value,
    ):

        if value is not False:

            raise ValueError(
                "External actions and CRM modifications "
                "are disabled"
            )

        return value

    @model_validator(mode="after")
    def validate_execution_result(self):

        expected_human = (
            self.action_type
            == "recommend_human_assistance"
        )

        if self.requires_human != expected_human:

            raise ValueError(
                "Invalid human assistance requirement"
            )

        if expected_human:

            if self.priority != "urgent":

                raise ValueError(
                    "Human assistance requires "
                    "urgent priority"
                )

        elif self.priority == "urgent":

            raise ValueError(
                "Urgent priority requires "
                "human assistance"
            )

        if (
            self.action_type == "no_sales_follow_up"
            and self.priority != "low"
        ):

            raise ValueError(
                "Blocked sales follow-up requires "
                "low priority"
            )

        if self.status == "failed":

            if self.outcome != "execution_failed":

                raise ValueError(
                    "Failed actions require a failure outcome"
                )

            if self.reason_code != "execution_error":

                raise ValueError(
                    "Failed actions require an error reason"
                )

            return self

        expected_results = {
            "provide_information": (
                "completed",
                "information_recommended",
                "information_required",
            ),
            "clarify_requirements": (
                "completed",
                "clarification_recommended",
                "clarification_required",
            ),
            "nurture_lead": (
                "completed",
                "nurturing_recommended",
                "nurturing_required",
            ),
            "schedule_follow_up": (
                "deferred",
                "follow_up_deferred",
                "follow_up_prerequisites_missing",
            ),
            "prioritize_admission": (
                "completed",
                "admission_prioritized",
                "admission_priority",
            ),
            "recommend_human_assistance": (
                "completed",
                "human_assistance_requested",
                "human_assistance_required",
            ),
            "no_sales_follow_up": (
                "blocked",
                "sales_follow_up_blocked",
                "sales_follow_up_not_allowed",
            ),
        }

        expected_status, expected_outcome, expected_reason = (
            expected_results[self.action_type]
        )

        if self.status != expected_status:

            raise ValueError(
                "Invalid execution status for action type"
            )

        if self.outcome != expected_outcome:

            raise ValueError(
                "Invalid execution outcome for action type"
            )

        if self.reason_code != expected_reason:

            raise ValueError(
                "Invalid execution reason for action type"
            )

        return self


# --------------------------------------------------
# PERSISTED ACTION RESPONSE
# --------------------------------------------------


class AIActionResponse(BaseModel):
    """
    Serialized action record returned by the API.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    id: UUID

    organization_id: UUID

    ai_employee_id: UUID

    conversation_id: UUID

    source_message_id: UUID

    source: ActionSource = "conversation_qualification"

    action_type: ActionType

    priority: ActionPriority

    status: ActionStatus

    qualification_score: int = Field(
        ge=0,
        le=100,
        strict=True,
    )

    result: Optional[AIActionExecutionResult] = None

    created_at: datetime

    updated_at: datetime

    completed_at: Optional[datetime] = None

    engine_version: Literal["1.0.0"] = (
        ACTION_ENGINE_VERSION
    )

    @field_validator(
        "id",
        "organization_id",
        "ai_employee_id",
        "conversation_id",
        "source_message_id",
    )
    @classmethod
    def validate_identifier(
        cls,
        value: UUID,
    ) -> UUID:

        if value.int == 0:

            raise ValueError(
                "Action identifiers cannot be nil UUIDs"
            )

        return value

    @field_validator(
        "created_at",
        "updated_at",
        "completed_at",
    )
    @classmethod
    def validate_timestamp(
        cls,
        value: Optional[datetime],
    ) -> Optional[datetime]:

        if value is None:

            return None

        if value.utcoffset() is None:

            raise ValueError(
                "Action timestamps must include timezone"
            )

        return value

    @model_validator(mode="after")
    def validate_action_record(self):

        if self.updated_at < self.created_at:

            raise ValueError(
                "Action update time cannot precede creation"
            )

        if (
            self.action_type
            == "recommend_human_assistance"
        ) != (
            self.priority == "urgent"
        ):

            raise ValueError(
                "Invalid action priority"
            )

        if (
            self.action_type == "no_sales_follow_up"
            and self.priority != "low"
        ):

            raise ValueError(
                "Blocked sales follow-up requires "
                "low priority"
            )

        terminal_statuses = {
            "completed",
            "deferred",
            "blocked",
            "failed",
        }

        if self.status in terminal_statuses:

            if self.result is None:

                raise ValueError(
                    "Terminal actions require a result"
                )

            if self.completed_at is None:

                raise ValueError(
                    "Terminal actions require "
                    "a completion timestamp"
                )

            if self.result.status != self.status:

                raise ValueError(
                    "Action result status mismatch"
                )

            if self.result.action_type != self.action_type:

                raise ValueError(
                    "Action result type mismatch"
                )

            if self.result.priority != self.priority:

                raise ValueError(
                    "Action result priority mismatch"
                )

            if self.completed_at < self.created_at:

                raise ValueError(
                    "Action completion cannot precede creation"
                )

            if self.completed_at > self.updated_at:

                raise ValueError(
                    "Action completion cannot follow "
                    "the latest update"
                )

        else:

            if self.result is not None:

                raise ValueError(
                    "Non-terminal actions cannot have "
                    "a terminal result"
                )

            if self.completed_at is not None:

                raise ValueError(
                    "Non-terminal actions cannot have "
                    "a completion timestamp"
                )

        return self
# --------------------------------------------------
# ACTION LIST RESPONSE
# --------------------------------------------------


class AIActionPagination(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    total: int = Field(
        ge=0,
        strict=True,
    )

    page: int = Field(
        ge=1,
        strict=True,
    )

    limit: int = Field(
        ge=1,
        le=MAX_ACTION_PAGE_SIZE,
        strict=True,
    )

    total_pages: int = Field(
        ge=0,
        strict=True,
    )

    has_next: bool = Field(
        strict=True,
    )

    has_previous: bool = Field(
        strict=True,
    )

    @model_validator(mode="after")
    def validate_pagination(self):

        expected_pages = (
            self.total + self.limit - 1
        ) // self.limit

        if self.total_pages != expected_pages:

            raise ValueError(
                "Invalid total page count"
            )

        if self.has_next != (
            self.page < self.total_pages
        ):

            raise ValueError(
                "Invalid next page indicator"
            )

        if self.has_previous != (
            self.page > 1
        ):

            raise ValueError(
                "Invalid previous page indicator"
            )

        return self


class AIActionListResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    items: list[AIActionResponse] = Field(
        default_factory=list,
        max_length=MAX_ACTION_PAGE_SIZE,
    )

    pagination: AIActionPagination

    @model_validator(mode="after")
    def validate_items(self):

        if len(self.items) > self.pagination.limit:

            raise ValueError(
                "Action count exceeds page limit"
            )

        if len(self.items) > self.pagination.total:

            raise ValueError(
                "Action count exceeds total records"
            )

        identifiers = {
            item.id
            for item in self.items
        }

        if len(identifiers) != len(self.items):

            raise ValueError(
                "Duplicate action identifiers"
            )

        return self