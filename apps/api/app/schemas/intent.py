
from typing import List, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


# --------------------------------------------------
# INTENT DETECTION LIMITS
# --------------------------------------------------

MAX_INTENT_MESSAGE_LENGTH = 2000

MAX_SECONDARY_INTENTS = 5

MAX_MATCHED_KEYWORDS = 30

MAX_BUYING_SIGNALS = 10

INTENT_ENGINE_VERSION = "1.0.0"


# --------------------------------------------------
# SUPPORTED INTENT TYPES
# --------------------------------------------------

IntentType = Literal[
    "course_enquiry",
    "fee_enquiry",
    "admission_enquiry",
    "schedule_enquiry",
    "demo_request",
    "appointment_request",
    "follow_up_request",
    "placement_enquiry",
    "discount_enquiry",
    "complaint",
    "human_escalation",
    "greeting",
    "general_enquiry",
    "unknown",
]


IntentLanguage = Literal[
    "en",
    "te",
    "hi",
    "mixed",
    "unknown",
]


BuyingSignal = Literal[
    "pricing_interest",
    "course_interest",
    "admission_interest",
    "demo_interest",
    "appointment_interest",
    "callback_interest",
    "batch_interest",
    "placement_interest",
    "discount_interest",
    "immediate_joining",
]


# --------------------------------------------------
# INTENT DETECTION REQUEST
# --------------------------------------------------


class IntentDetectionRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    content: str = Field(
        min_length=1,
        max_length=MAX_INTENT_MESSAGE_LENGTH,
        strict=True,
    )

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:

        normalized = value.strip()

        if not normalized:
            raise ValueError(
                "Intent message cannot be empty"
            )

        return normalized


# --------------------------------------------------
# INDIVIDUAL INTENT MATCH
# --------------------------------------------------


class IntentMatch(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    intent: IntentType

    confidence: float = Field(
        ge=0.0,
        le=1.0,
        strict=True,
        allow_inf_nan=False,
    )

    matched_keywords: List[str] = Field(
        default_factory=list,
        max_length=MAX_MATCHED_KEYWORDS,
    )

    @field_validator("matched_keywords")
    @classmethod
    def validate_keywords(
        cls,
        values: List[str],
    ) -> List[str]:

        normalized = []

        for value in values:

            keyword = value.strip()

            if not keyword:
                raise ValueError(
                    "Matched keyword cannot be empty"
                )

            if len(keyword) > 200:
                raise ValueError(
                    "Matched keyword is too long"
                )

            if keyword not in normalized:
                normalized.append(keyword)

        return normalized

    @model_validator(mode="after")
    def validate_intent_match(self):

        if self.intent == "unknown":

            if self.confidence != 0.0:
                raise ValueError(
                    "Unknown intent must have zero confidence"
                )

            if self.matched_keywords:
                raise ValueError(
                    "Unknown intent cannot have matched keywords"
                )

        else:

            if self.confidence <= 0.0:
                raise ValueError(
                    "Detected intent must have positive confidence"
                )

            if not self.matched_keywords:
                raise ValueError(
                    "Detected intent requires matched keywords"
                )

        return self


# --------------------------------------------------
# INTENT DETECTION RESPONSE
# --------------------------------------------------


class IntentDetectionResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    primary_intent: IntentMatch

    secondary_intents: List[IntentMatch] = Field(
        default_factory=list,
        max_length=MAX_SECONDARY_INTENTS,
    )

    language: IntentLanguage = "unknown"

    buying_signals: List[BuyingSignal] = Field(
        default_factory=list,
        max_length=MAX_BUYING_SIGNALS,
    )

    requires_human: bool = Field(
        default=False,
        strict=True,
    )

    engine_version: Literal["1.0.0"] = (
        INTENT_ENGINE_VERSION
    )

    @model_validator(mode="after")
    def validate_detection_result(self):

        primary = self.primary_intent.intent

        secondary = [
            item.intent
            for item in self.secondary_intents
        ]

        if primary in secondary:
            raise ValueError(
                "Primary intent cannot appear as a secondary intent"
            )

        if len(secondary) != len(set(secondary)):
            raise ValueError(
                "Duplicate secondary intents are not allowed"
            )

        if "unknown" in secondary:
            raise ValueError(
                "Unknown cannot be a secondary intent"
            )

        if primary == "unknown":

            if self.secondary_intents:
                raise ValueError(
                    "Unknown primary intent cannot have secondary intents"
                )

            if self.buying_signals:
                raise ValueError(
                    "Unknown intent cannot have buying signals"
                )

        if len(self.buying_signals) != len(
            set(self.buying_signals)
        ):
            raise ValueError(
                "Duplicate buying signals are not allowed"
            )

        detected_intents = {primary, *secondary}

        if (
            "human_escalation" in detected_intents
            and not self.requires_human
        ):
            raise ValueError(
                "Human escalation requires human assistance"
            )

        return self
