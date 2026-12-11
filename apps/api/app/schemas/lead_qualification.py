
from typing import List, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from app.schemas.intent import (
    BuyingSignal,
    IntentDetectionResponse,
    IntentType,
    MAX_BUYING_SIGNALS,
)


# --------------------------------------------------
# QUALIFICATION ENGINE CONSTANTS
# --------------------------------------------------

QUALIFICATION_ENGINE_VERSION = "1.0.0"

MAX_QUALIFICATION_SCORE = 100

MAX_BUYING_SIGNAL_SCORE = 70

MAX_INTENT_CONFIDENCE_SCORE = 10

MAX_CONTACT_SCORE = 10

MAX_ENGAGEMENT_SCORE = 10

WARM_LEAD_THRESHOLD = 40

HOT_LEAD_THRESHOLD = 70

MAX_QUALIFICATION_REASONS = 30

MAX_CUSTOMER_MESSAGES = 10000


# --------------------------------------------------
# QUALIFICATION TYPES
# --------------------------------------------------

QualificationCategory = Literal[
    "cold",
    "warm",
    "hot",
]


QualificationPriority = Literal[
    "low",
    "medium",
    "high",
    "urgent",
]


QualificationAction = Literal[
    "provide_information",
    "clarify_requirements",
    "nurture_lead",
    "schedule_follow_up",
    "prioritize_admission",
    "recommend_human_assistance",
    "no_sales_follow_up",
]


QualificationLeadStatus = Literal[
    "new",
    "contacted",
    "qualified",
    "converted",
    "lost",
]


# --------------------------------------------------
# OPTIONAL LEAD PROFILE
# --------------------------------------------------


class QualificationLeadProfile(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    email_available: bool = Field(
        default=False,
        strict=True,
    )

    phone_available: bool = Field(
        default=False,
        strict=True,
    )

    status: QualificationLeadStatus = "new"


# --------------------------------------------------
# CONVERSATION ENGAGEMENT CONTEXT
# --------------------------------------------------


class QualificationConversationContext(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    customer_message_count: int = Field(
        default=1,
        ge=1,
        le=MAX_CUSTOMER_MESSAGES,
        strict=True,
    )


# --------------------------------------------------
# LEAD QUALIFICATION REQUEST
# --------------------------------------------------


class LeadQualificationRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    intent_detection: IntentDetectionResponse

    lead_profile: Optional[
        QualificationLeadProfile
    ] = None

    conversation_context: QualificationConversationContext = Field(
        default_factory=QualificationConversationContext
    )


# --------------------------------------------------
# QUALIFICATION SCORE BREAKDOWN
# --------------------------------------------------


class QualificationScoreBreakdown(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    buying_signal_score: int = Field(
        default=0,
        ge=0,
        le=MAX_BUYING_SIGNAL_SCORE,
        strict=True,
    )

    intent_confidence_score: int = Field(
        default=0,
        ge=0,
        le=MAX_INTENT_CONFIDENCE_SCORE,
        strict=True,
    )

    contact_score: int = Field(
        default=0,
        ge=0,
        le=MAX_CONTACT_SCORE,
        strict=True,
    )

    engagement_score: int = Field(
        default=0,
        ge=0,
        le=MAX_ENGAGEMENT_SCORE,
        strict=True,
    )

    @property
    def total_score(self) -> int:

        return (
            self.buying_signal_score
            + self.intent_confidence_score
            + self.contact_score
            + self.engagement_score
        )


# --------------------------------------------------
# QUALIFICATION REASON
# --------------------------------------------------


class QualificationReason(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    code: str = Field(
        min_length=1,
        max_length=100,
        strict=True,
    )

    description: str = Field(
        min_length=1,
        max_length=500,
        strict=True,
    )

    component: Literal[
        "buying_signal",
        "intent_confidence",
        "contact",
        "engagement",
        "advisory",
    ]

    points: int = Field(
        default=0,
        ge=0,
        le=MAX_QUALIFICATION_SCORE,
        strict=True,
    )

    @field_validator(
        "code",
        "description",
    )
    @classmethod
    def validate_reason_text(
        cls,
        value: str,
    ) -> str:

        normalized = value.strip()

        if not normalized:
            raise ValueError(
                "Qualification reason cannot be empty"
            )

        return normalized

    @model_validator(mode="after")
    def validate_reason_points(self):

        if (
            self.component == "advisory"
            and self.points != 0
        ):
            raise ValueError(
                "Advisory reasons cannot award points"
            )

        return self


# --------------------------------------------------
# LEAD QUALIFICATION RESPONSE
# --------------------------------------------------


class LeadQualificationResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    score: int = Field(
        ge=0,
        le=MAX_QUALIFICATION_SCORE,
        strict=True,
    )

    category: QualificationCategory

    priority: QualificationPriority

    recommended_action: QualificationAction

    primary_intent: IntentType

    buying_signals: List[BuyingSignal] = Field(
        default_factory=list,
        max_length=MAX_BUYING_SIGNALS,
    )

    score_breakdown: QualificationScoreBreakdown

    reasons: List[QualificationReason] = Field(
        default_factory=list,
        max_length=MAX_QUALIFICATION_REASONS,
    )

    requires_human: bool = Field(
        default=False,
        strict=True,
    )

    lead_profile_available: bool = Field(
        default=False,
        strict=True,
    )

    lead_status: Optional[
        QualificationLeadStatus
    ] = None

    customer_message_count: int = Field(
        default=1,
        ge=1,
        le=MAX_CUSTOMER_MESSAGES,
        strict=True,
    )

    engine_version: Literal["1.0.0"] = (
        QUALIFICATION_ENGINE_VERSION
    )

    @model_validator(mode="after")
    def validate_qualification_result(self):

        # Validate score consistency.

        if (
            self.score
            != self.score_breakdown.total_score
        ):
            raise ValueError(
                "Qualification score does not match breakdown"
            )

        # Validate category consistency.

        if self.score >= HOT_LEAD_THRESHOLD:

            expected_category = "hot"

        elif self.score >= WARM_LEAD_THRESHOLD:

            expected_category = "warm"

        else:

            expected_category = "cold"

        if self.category != expected_category:
            raise ValueError(
                "Qualification category does not match score"
            )

        # Reject duplicate buying signals.

        if len(self.buying_signals) != len(
            set(self.buying_signals)
        ):
            raise ValueError(
                "Duplicate qualification buying signals"
            )

        # Unknown intent cannot contain buying signals.

        if (
            self.primary_intent == "unknown"
            and self.buying_signals
        ):
            raise ValueError(
                "Unknown intent cannot contain buying signals"
            )

        # Buying signal and confidence points require
        # evidence of buying interest.

        if not self.buying_signals:

            if (
                self.score_breakdown.buying_signal_score != 0
                or self.score_breakdown.intent_confidence_score != 0
            ):
                raise ValueError(
                    "Buying interest scores require buying signals"
                )

        # Reject duplicate reason codes.

        reason_codes = [
            reason.code
            for reason in self.reasons
        ]

        if len(reason_codes) != len(
            set(reason_codes)
        ):
            raise ValueError(
                "Duplicate qualification reason codes"
            )

        # Validate points for every scoring component.

        expected_points = {
            "buying_signal": (
                self.score_breakdown.buying_signal_score
            ),
            "intent_confidence": (
                self.score_breakdown.intent_confidence_score
            ),
            "contact": (
                self.score_breakdown.contact_score
            ),
            "engagement": (
                self.score_breakdown.engagement_score
            ),
            "advisory": 0,
        }

        for component, expected in expected_points.items():

            actual = sum(
                reason.points
                for reason in self.reasons
                if reason.component == component
            )

            if actual != expected:
                raise ValueError(
                    f"Invalid reason points for {component}"
                )

        # Validate optional lead profile consistency.

        if not self.lead_profile_available:

            if self.lead_status is not None:
                raise ValueError(
                    "Lead status requires a lead profile"
                )

            if self.score_breakdown.contact_score != 0:
                raise ValueError(
                    "Contact score requires a lead profile"
                )

        elif self.lead_status is None:

            raise ValueError(
                "Available lead profile requires lead status"
            )

        # Validate conversation engagement limits.

        maximum_engagement = min(
            MAX_ENGAGEMENT_SCORE,
            max(
                0,
                self.customer_message_count - 1,
            ) * 2,
        )

        if (
            self.score_breakdown.engagement_score
            > maximum_engagement
        ):
            raise ValueError(
                "Engagement score exceeds message count limit"
            )

        # Human assistance overrides sales actions.

        if (
            self.primary_intent
            in ("complaint", "human_escalation")
            and not self.requires_human
        ):
            raise ValueError(
                "Escalation intent requires human assistance"
            )

        if self.requires_human:

            if self.priority != "urgent":
                raise ValueError(
                    "Human assistance requires urgent priority"
                )

            if (
                self.recommended_action
                != "recommend_human_assistance"
            ):
                raise ValueError(
                    "Human assistance must override sales actions"
                )

        else:

            if (
                self.recommended_action
                == "recommend_human_assistance"
            ):
                raise ValueError(
                    "Human assistance action requires escalation"
                )

            # Converted and lost leads should not
            # automatically receive sales follow-ups.

            if self.lead_status in (
                "converted",
                "lost",
            ):

                if (
                    self.recommended_action
                    != "no_sales_follow_up"
                ):
                    raise ValueError(
                        "Inactive sales leads cannot receive "
                        "automatic sales recommendations"
                    )

                if self.priority != "low":
                    raise ValueError(
                        "Inactive sales leads require low priority"
                    )

            else:

                expected_priority = {
                    "cold": "low",
                    "warm": "medium",
                    "hot": "high",
                }[self.category]

                if self.priority != expected_priority:
                    raise ValueError(
                        "Qualification priority does not match category"
                    )

                allowed_actions = {
                    "cold": {
                        "provide_information",
                        "clarify_requirements",
                    },
                    "warm": {
                        "nurture_lead",
                        "schedule_follow_up",
                    },
                    "hot": {
                        "prioritize_admission",
                        "schedule_follow_up",
                    },
                }

                if (
                    self.recommended_action
                    not in allowed_actions[self.category]
                ):
                    raise ValueError(
                        "Recommended action does not match category"
                    )

        return self
