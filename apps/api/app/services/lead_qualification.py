
from decimal import Decimal, ROUND_HALF_UP
from typing import Dict, List, Tuple

from app.schemas.intent import (
    BuyingSignal,
    IntentDetectionResponse,
    IntentType,
)

from app.schemas.lead_qualification import (
    QualificationReason,
    MAX_BUYING_SIGNAL_SCORE,
    MAX_INTENT_CONFIDENCE_SCORE,
)
from typing import Optional

from app.schemas.lead_qualification import (
    QualificationLeadProfile,
    QualificationConversationContext,
    LeadQualificationRequest,
    QualificationScoreBreakdown,
    MAX_CONTACT_SCORE,
    MAX_ENGAGEMENT_SCORE,
)
from app.schemas.lead_qualification import (
    QualificationCategory,
    MAX_QUALIFICATION_SCORE,
    MAX_QUALIFICATION_REASONS,
    WARM_LEAD_THRESHOLD,
    HOT_LEAD_THRESHOLD,
)
from app.schemas.lead_qualification import (
    QualificationPriority,
    QualificationAction,
    LeadQualificationResponse,
)
# --------------------------------------------------
# BUYING SIGNAL SCORING CONFIGURATION
# --------------------------------------------------


BUYING_SIGNAL_WEIGHTS: Dict[BuyingSignal, int] = {
    "immediate_joining": 25,
    "admission_interest": 20,
    "appointment_interest": 15,
    "demo_interest": 15,
    "callback_interest": 10,
    "pricing_interest": 10,
    "course_interest": 8,
    "batch_interest": 8,
    "placement_interest": 5,
    "discount_interest": 5,
}


BUYING_SIGNAL_DESCRIPTIONS: Dict[BuyingSignal, str] = {
    "immediate_joining": (
        "Customer expressed interest in joining soon"
    ),
    "admission_interest": (
        "Customer expressed admission interest"
    ),
    "appointment_interest": (
        "Customer requested an appointment"
    ),
    "demo_interest": (
        "Customer expressed interest in a demo"
    ),
    "callback_interest": (
        "Customer requested a callback or follow-up"
    ),
    "pricing_interest": (
        "Customer asked about pricing or fees"
    ),
    "course_interest": (
        "Customer expressed interest in a course"
    ),
    "batch_interest": (
        "Customer asked about batches or schedules"
    ),
    "placement_interest": (
        "Customer asked about placement opportunities"
    ),
    "discount_interest": (
        "Customer asked about discounts or offers"
    ),
}


# --------------------------------------------------
# INTENT TO BUYING SIGNAL MAPPING
# --------------------------------------------------


BUYING_INTENT_SIGNALS: Dict[IntentType, BuyingSignal] = {
    "admission_enquiry": "admission_interest",
    "appointment_request": "appointment_interest",
    "demo_request": "demo_interest",
    "follow_up_request": "callback_interest",
    "fee_enquiry": "pricing_interest",
    "course_enquiry": "course_interest",
    "schedule_enquiry": "batch_interest",
    "placement_enquiry": "placement_interest",
    "discount_enquiry": "discount_interest",
}


# --------------------------------------------------
# INTENT VALIDATION
# --------------------------------------------------


def validate_qualification_intent(
    intent_detection: IntentDetectionResponse,
) -> IntentDetectionResponse:
    """
    Revalidate intent detection data before scoring.

    Reject invalid or modified schema instances.
    """

    if not isinstance(
        intent_detection,
        IntentDetectionResponse,
    ):
        raise ValueError(
            "A validated intent detection response is required"
        )

    return IntentDetectionResponse.model_validate(
        intent_detection.model_dump()
    )


# --------------------------------------------------
# BUYING SIGNAL NORMALIZATION
# --------------------------------------------------


def normalize_buying_signals(
    buying_signals: List[BuyingSignal],
) -> List[BuyingSignal]:
    """
    Validate, deduplicate and deterministically
    order buying signals.

    Higher-value signals receive priority when
    the buying signal score reaches its limit.
    """

    if not isinstance(buying_signals, list):
        raise ValueError(
            "Buying signals must be provided as a list"
        )

    unique_signals = set()

    for signal in buying_signals:

        if (
            not isinstance(signal, str)
            or signal not in BUYING_SIGNAL_WEIGHTS
        ):
            raise ValueError(
                "Unsupported buying signal"
            )

        unique_signals.add(signal)

    return sorted(
        unique_signals,
        key=lambda signal: (
            -BUYING_SIGNAL_WEIGHTS[signal],
            signal,
        ),
    )


# --------------------------------------------------
# BUYING SIGNAL SCORE CALCULATION
# --------------------------------------------------


def calculate_buying_signal_score(
    buying_signals: List[BuyingSignal],
) -> Tuple[int, List[QualificationReason]]:
    """
    Calculate buying interest points.

    The total cannot exceed 70 points.

    Every reason records the actual awarded points,
    including partial points when the cap is reached.
    """

    normalized_signals = normalize_buying_signals(
        buying_signals
    )

    score = 0

    reasons: List[QualificationReason] = []

    for signal in normalized_signals:

        remaining_points = (
            MAX_BUYING_SIGNAL_SCORE - score
        )

        if remaining_points <= 0:
            break

        configured_points = (
            BUYING_SIGNAL_WEIGHTS[signal]
        )

        awarded_points = min(
            configured_points,
            remaining_points,
        )

        score += awarded_points

        description = (
            BUYING_SIGNAL_DESCRIPTIONS[signal]
        )

        if awarded_points < configured_points:

            description += (
                " (limited by buying signal score cap)"
            )

        reasons.append(
            QualificationReason(
                code=signal,
                description=description,
                component="buying_signal",
                points=awarded_points,
            )
        )

    return score, reasons


# --------------------------------------------------
# BUYING INTENT CONFIDENCE
# --------------------------------------------------


def get_buying_intent_confidence(
    intent_detection: IntentDetectionResponse,
) -> float:
    """
    Return the strongest detected buying intent
    confidence.

    Non-buying intents such as greetings and
    complaints cannot award confidence points.
    """

    validated = validate_qualification_intent(
        intent_detection
    )

    if not validated.buying_signals:
        return 0.0

    available_signals = set(
        validated.buying_signals
    )

    matches = [
        validated.primary_intent,
        *validated.secondary_intents,
    ]

    confidence_values = []

    for match in matches:

        signal = BUYING_INTENT_SIGNALS.get(
            match.intent
        )

        if signal is None:
            continue

        if signal not in available_signals:
            continue

        confidence_values.append(
            match.confidence
        )

    return max(
        confidence_values,
        default=0.0,
    )


# --------------------------------------------------
# INTENT CONFIDENCE SCORE CALCULATION
# --------------------------------------------------


def calculate_intent_confidence_score(
    intent_detection: IntentDetectionResponse,
) -> Tuple[int, List[QualificationReason]]:
    """
    Convert buying intent confidence into
    a maximum of 10 qualification points.

    Use explicit half-up rounding to ensure
    predictable results.
    """

    confidence = get_buying_intent_confidence(
        intent_detection
    )

    if confidence <= 0.0:
        return 0, []

    raw_score = (
        Decimal(str(confidence))
        * Decimal(MAX_INTENT_CONFIDENCE_SCORE)
    )

    rounded_score = int(
        raw_score.quantize(
            Decimal("1"),
            rounding=ROUND_HALF_UP,
        )
    )

    score = min(
        rounded_score,
        MAX_INTENT_CONFIDENCE_SCORE,
    )

    if score <= 0:
        return 0, []

    reason = QualificationReason(
        code="intent_confidence",
        description=(
            "Strongest detected buying intent "
            f"confidence: {confidence:.2f}"
        ),
        component="intent_confidence",
        points=score,
    )

    return score, [reason]


# --------------------------------------------------
# COMBINED INTENT QUALIFICATION SCORING
# --------------------------------------------------


def calculate_intent_qualification_score(
    intent_detection: IntentDetectionResponse,
) -> Tuple[int, int, List[QualificationReason]]:
    """
    Calculate buying signal and intent confidence
    contributions.

    Returns:
        buying_signal_score,
        intent_confidence_score,
        qualification_reasons
    """

    validated = validate_qualification_intent(
        intent_detection
    )

    buying_score, buying_reasons = (
        calculate_buying_signal_score(
            validated.buying_signals
        )
    )

    confidence_score, confidence_reasons = (
        calculate_intent_confidence_score(
            validated
        )
    )

    return (
        buying_score,
        confidence_score,
        [
            *buying_reasons,
            *confidence_reasons,
        ],
    )

# --------------------------------------------------
# LEAD PROFILE SCORING CONFIGURATION
# --------------------------------------------------


EMAIL_AVAILABILITY_POINTS = 5

PHONE_AVAILABILITY_POINTS = 5

ADDITIONAL_CUSTOMER_MESSAGE_POINTS = 2


# --------------------------------------------------
# LEAD PROFILE VALIDATION
# --------------------------------------------------


def validate_qualification_profile(
    lead_profile: Optional[QualificationLeadProfile],
) -> Optional[QualificationLeadProfile]:
    """
    Validate optional lead profile information.

    A missing lead profile is supported because
    conversations may not yet be linked to CRM leads.
    """

    if lead_profile is None:
        return None

    if not isinstance(
        lead_profile,
        QualificationLeadProfile,
    ):
        raise ValueError(
            "A validated qualification lead profile is required"
        )

    return QualificationLeadProfile.model_validate(
        lead_profile.model_dump()
    )


# --------------------------------------------------
# LEAD PROFILE SCORE CALCULATION
# --------------------------------------------------


def calculate_lead_profile_score(
    lead_profile: Optional[QualificationLeadProfile],
) -> Tuple[int, List[QualificationReason]]:
    """
    Calculate contact availability points.

    Email availability contributes five points.
    Phone availability contributes five points.

    The maximum contact score is ten.
    """

    validated = validate_qualification_profile(
        lead_profile
    )

    if validated is None:
        return 0, []

    score = 0

    reasons: List[QualificationReason] = []

    if validated.email_available:

        score += EMAIL_AVAILABILITY_POINTS

        reasons.append(
            QualificationReason(
                code="email_available",
                description=(
                    "Customer email information is available"
                ),
                component="contact",
                points=EMAIL_AVAILABILITY_POINTS,
            )
        )

    if validated.phone_available:

        score += PHONE_AVAILABILITY_POINTS

        reasons.append(
            QualificationReason(
                code="phone_available",
                description=(
                    "Customer phone information is available"
                ),
                component="contact",
                points=PHONE_AVAILABILITY_POINTS,
            )
        )

    if score > MAX_CONTACT_SCORE:

        raise ValueError(
            "Contact score exceeds configured maximum"
        )

    return score, reasons


# --------------------------------------------------
# CONVERSATION CONTEXT VALIDATION
# --------------------------------------------------


def validate_qualification_conversation_context(
    conversation_context: QualificationConversationContext,
) -> QualificationConversationContext:
    """
    Revalidate customer engagement information.
    """

    if not isinstance(
        conversation_context,
        QualificationConversationContext,
    ):
        raise ValueError(
            "A validated conversation context is required"
        )

    return QualificationConversationContext.model_validate(
        conversation_context.model_dump()
    )


# --------------------------------------------------
# CONVERSATION ENGAGEMENT SCORE
# --------------------------------------------------


def calculate_conversation_engagement_score(
    conversation_context: QualificationConversationContext,
) -> Tuple[int, List[QualificationReason]]:
    """
    Calculate customer conversation engagement.

    The first customer message awards zero points.

    Every additional customer message contributes
    two points, up to a maximum of ten.
    """

    validated = (
        validate_qualification_conversation_context(
            conversation_context
        )
    )

    additional_messages = max(
        0,
        validated.customer_message_count - 1,
    )

    raw_score = (
        additional_messages
        * ADDITIONAL_CUSTOMER_MESSAGE_POINTS
    )

    score = min(
        raw_score,
        MAX_ENGAGEMENT_SCORE,
    )

    if score == 0:
        return 0, []

    description = (
        f"Customer has sent "
        f"{validated.customer_message_count} messages "
        "within the evaluated conversation context"
    )

    if raw_score > MAX_ENGAGEMENT_SCORE:

        description += (
            " (limited by engagement score cap)"
        )

    reason = QualificationReason(
        code="conversation_engagement",
        description=description,
        component="engagement",
        points=score,
    )

    return score, [reason]


# --------------------------------------------------
# COMPLETE QUALIFICATION REQUEST VALIDATION
# --------------------------------------------------


def validate_lead_qualification_request(
    request: LeadQualificationRequest,
) -> LeadQualificationRequest:
    """
    Revalidate all qualification inputs before scoring.
    """

    if not isinstance(
        request,
        LeadQualificationRequest,
    ):
        raise ValueError(
            "A validated lead qualification request is required"
        )

    return LeadQualificationRequest.model_validate(
        request.model_dump()
    )


# --------------------------------------------------
# COMPLETE QUALIFICATION SCORE CALCULATION
# --------------------------------------------------


def calculate_qualification_score(
    request: LeadQualificationRequest,
) -> Tuple[
    QualificationScoreBreakdown,
    List[QualificationReason],
]:
    """
    Calculate all four qualification score components.

    Returns:
        Validated score breakdown.
        Explainable qualification reasons.

    This function does not modify CRM leads,
    conversation records or database state.
    """

    validated = validate_lead_qualification_request(
        request
    )

    (
        buying_score,
        confidence_score,
        intent_reasons,
    ) = calculate_intent_qualification_score(
        validated.intent_detection
    )

    contact_score, contact_reasons = (
        calculate_lead_profile_score(
            validated.lead_profile
        )
    )

    engagement_score, engagement_reasons = (
        calculate_conversation_engagement_score(
            validated.conversation_context
        )
    )

    breakdown = QualificationScoreBreakdown(
        buying_signal_score=buying_score,
        intent_confidence_score=confidence_score,
        contact_score=contact_score,
        engagement_score=engagement_score,
    )

    reasons = [
        *intent_reasons,
        *contact_reasons,
        *engagement_reasons,
    ]

    total_reason_points = sum(
        reason.points
        for reason in reasons
    )

    if total_reason_points != breakdown.total_score:

        raise ValueError(
            "Qualification reasons do not match total score"
        )

    reason_codes = [
        reason.code
        for reason in reasons
    ]

    if len(reason_codes) != len(set(reason_codes)):

        raise ValueError(
            "Duplicate qualification reason codes"
        )

    return breakdown, reasons

# --------------------------------------------------
# QUALIFICATION SCORE VALIDATION
# --------------------------------------------------


def validate_qualification_score(
    score: int,
) -> int:
    """
    Validate a qualification score.

    Only integer values between zero and
    one hundred are accepted.
    """

    if (
        isinstance(score, bool)
        or not isinstance(score, int)
    ):
        raise ValueError(
            "Qualification score must be an integer"
        )

    if not 0 <= score <= MAX_QUALIFICATION_SCORE:

        raise ValueError(
            "Qualification score must be between 0 and 100"
        )

    return score


# --------------------------------------------------
# QUALIFICATION CATEGORY CLASSIFICATION
# --------------------------------------------------


def classify_qualification_score(
    score: int,
) -> QualificationCategory:
    """
    Classify a validated qualification score.

    Cold: 0-39
    Warm: 40-69
    Hot: 70-100
    """

    validated_score = validate_qualification_score(
        score
    )

    if validated_score >= HOT_LEAD_THRESHOLD:
        return "hot"

    if validated_score >= WARM_LEAD_THRESHOLD:
        return "warm"

    return "cold"


# --------------------------------------------------
# HUMAN ASSISTANCE DETECTION
# --------------------------------------------------


def qualification_requires_human(
    intent_detection: IntentDetectionResponse,
) -> bool:
    """
    Determine whether human assistance is required.

    Respect the intent engine escalation flag.

    Complaint and human escalation intents
    also require human assistance.
    """

    validated = validate_qualification_intent(
        intent_detection
    )

    if validated.requires_human:
        return True

    matches = [
        validated.primary_intent,
        *validated.secondary_intents,
    ]

    return any(
        match.intent in (
            "complaint",
            "human_escalation",
        )
        for match in matches
    )


# --------------------------------------------------
# QUALIFICATION ADVISORY REASONS
# --------------------------------------------------


def build_qualification_advisory_reasons(
    request: LeadQualificationRequest,
    score: int,
) -> List[QualificationReason]:
    """
    Generate explainable qualification advisories.

    Advisory reasons provide context but do not
    contribute numerical qualification points.
    """

    validated = validate_lead_qualification_request(
        request
    )

    category = classify_qualification_score(
        score
    )

    intent = validated.intent_detection

    profile = validated.lead_profile

    reasons: List[QualificationReason] = []

    category_descriptions = {
        "cold": (
            "Qualification score indicates limited "
            "observed buying interest"
        ),
        "warm": (
            "Qualification score indicates moderate "
            "observed buying interest"
        ),
        "hot": (
            "Qualification score indicates strong "
            "observed buying interest"
        ),
    }

    reasons.append(
        QualificationReason(
            code="qualification_category",
            description=(
                category_descriptions[category]
                + f" ({score}/100)"
            ),
            component="advisory",
            points=0,
        )
    )

    # No buying signals were detected.

    if not intent.buying_signals:

        reasons.append(
            QualificationReason(
                code="no_buying_signals",
                description=(
                    "No supported buying signals were "
                    "detected in the customer message"
                ),
                component="advisory",
                points=0,
            )
        )

    # Unknown customer intent.

    if intent.primary_intent.intent == "unknown":

        reasons.append(
            QualificationReason(
                code="unknown_customer_intent",
                description=(
                    "Customer intent could not be "
                    "determined reliably"
                ),
                component="advisory",
                points=0,
            )
        )

    # Optional CRM lead information.

    if profile is None:

        reasons.append(
            QualificationReason(
                code="lead_profile_unavailable",
                description=(
                    "No associated CRM lead profile "
                    "was supplied for qualification"
                ),
                component="advisory",
                points=0,
            )
        )

    elif (
        not profile.email_available
        and not profile.phone_available
    ):

        reasons.append(
            QualificationReason(
                code="contact_information_unavailable",
                description=(
                    "No email or phone information "
                    "is available in the supplied profile"
                ),
                component="advisory",
                points=0,
            )
        )

    # Existing CRM status restrictions.

    if profile is not None:

        if profile.status == "converted":

            reasons.append(
                QualificationReason(
                    code="lead_already_converted",
                    description=(
                        "The supplied CRM lead is already "
                        "converted; additional sales "
                        "follow-up is not recommended"
                    ),
                    component="advisory",
                    points=0,
                )
            )

        elif profile.status == "lost":

            reasons.append(
                QualificationReason(
                    code="lead_marked_lost",
                    description=(
                        "The supplied CRM lead is marked "
                        "lost; sales follow-up requires "
                        "an appropriate reopening decision"
                    ),
                    component="advisory",
                    points=0,
                )
            )

    # Human assistance takes priority.

    if qualification_requires_human(intent):

        reasons.append(
            QualificationReason(
                code="human_assistance_required",
                description=(
                    "Customer intent indicates that "
                    "human assistance should take "
                    "priority over sales recommendations"
                ),
                component="advisory",
                points=0,
            )
        )

    # Buying interest does not establish commitment.

    if intent.buying_signals:

        reasons.append(
            QualificationReason(
                code="buying_interest_not_commitment",
                description=(
                    "Detected buying interest does not "
                    "confirm enrollment, payment, consent "
                    "or a purchase commitment"
                ),
                component="advisory",
                points=0,
            )
        )

    return reasons


# --------------------------------------------------
# COMPLETE QUALIFICATION REASON VALIDATION
# --------------------------------------------------


def validate_qualification_reasons(
    breakdown: QualificationScoreBreakdown,
    reasons: List[QualificationReason],
) -> List[QualificationReason]:
    """
    Validate qualification reasons against
    their corresponding score components.
    """

    if not isinstance(
        breakdown,
        QualificationScoreBreakdown,
    ):
        raise ValueError(
            "A validated score breakdown is required"
        )

    validated_breakdown = (
        QualificationScoreBreakdown.model_validate(
            breakdown.model_dump()
        )
    )

    if not isinstance(reasons, list):

        raise ValueError(
            "Qualification reasons must be a list"
        )

    if len(reasons) > MAX_QUALIFICATION_REASONS:

        raise ValueError(
            "Too many qualification reasons"
        )

    validated_reasons = []

    for reason in reasons:

        if not isinstance(
            reason,
            QualificationReason,
        ):
            raise ValueError(
                "Invalid qualification reason"
            )

        validated_reasons.append(
            QualificationReason.model_validate(
                reason.model_dump()
            )
        )

    reason_codes = [
        reason.code
        for reason in validated_reasons
    ]

    if len(reason_codes) != len(set(reason_codes)):

        raise ValueError(
            "Duplicate qualification reason codes"
        )

    expected_points = {
        "buying_signal": (
            validated_breakdown.buying_signal_score
        ),
        "intent_confidence": (
            validated_breakdown.intent_confidence_score
        ),
        "contact": (
            validated_breakdown.contact_score
        ),
        "engagement": (
            validated_breakdown.engagement_score
        ),
        "advisory": 0,
    }

    for component, expected in expected_points.items():

        actual = sum(
            reason.points
            for reason in validated_reasons
            if reason.component == component
        )

        if actual != expected:

            raise ValueError(
                f"Qualification reason points "
                f"do not match {component} score"
            )

    return validated_reasons


# --------------------------------------------------
# COMPLETE QUALIFICATION ASSESSMENT
# --------------------------------------------------


def assess_lead_qualification(
    request: LeadQualificationRequest,
) -> Tuple[
    QualificationScoreBreakdown,
    QualificationCategory,
    List[QualificationReason],
]:
    """
    Calculate qualification scores, classify
    the result and generate explainable reasons.

    This assessment does not modify database
    records or execute recommended actions.
    """

    validated = validate_lead_qualification_request(
        request
    )

    breakdown, scoring_reasons = (
        calculate_qualification_score(
            validated
        )
    )

    category = classify_qualification_score(
        breakdown.total_score
    )

    advisory_reasons = (
        build_qualification_advisory_reasons(
            validated,
            breakdown.total_score,
        )
    )

    reasons = validate_qualification_reasons(
        breakdown,
        [
            *scoring_reasons,
            *advisory_reasons,
        ],
    )

    return (
        breakdown,
        category,
        reasons,
    )

# --------------------------------------------------
# QUALIFICATION PRIORITY CALCULATION
# --------------------------------------------------


def determine_qualification_priority(
    request: LeadQualificationRequest,
    score: int,
) -> QualificationPriority:
    """
    Determine operational priority from qualification
    score, human assistance and CRM lead status.
    """

    validated = validate_lead_qualification_request(
        request
    )

    category = classify_qualification_score(
        score
    )

    # Human assistance overrides all sales priorities.

    if qualification_requires_human(
        validated.intent_detection
    ):
        return "urgent"

    profile = validated.lead_profile

    # Converted and lost leads should not receive
    # automatic sales prioritization.

    if (
        profile is not None
        and profile.status in (
            "converted",
            "lost",
        )
    ):
        return "low"

    priorities = {
        "cold": "low",
        "warm": "medium",
        "hot": "high",
    }

    return priorities[category]


# --------------------------------------------------
# QUALIFICATION ACTION RECOMMENDATION
# --------------------------------------------------


def determine_qualification_action(
    request: LeadQualificationRequest,
    score: int,
) -> QualificationAction:
    """
    Recommend the next appropriate customer action.

    Recommendations are advisory only.

    This function does not schedule appointments,
    contact customers or modify CRM lead records.
    """

    validated = validate_lead_qualification_request(
        request
    )

    category = classify_qualification_score(
        score
    )

    intent = validated.intent_detection

    profile = validated.lead_profile

    signals = set(intent.buying_signals)

    # Human assistance has the highest priority.

    if qualification_requires_human(intent):

        return "recommend_human_assistance"

    # Prevent inappropriate sales follow-up.

    if (
        profile is not None
        and profile.status in (
            "converted",
            "lost",
        )
    ):

        return "no_sales_follow_up"

    # Explicit callback or appointment interest
    # can justify a follow-up recommendation.

    follow_up_requested = bool(
        signals.intersection(
            {
                "appointment_interest",
                "callback_interest",
            }
        )
    )

    if category == "hot":

        if follow_up_requested:
            return "schedule_follow_up"

        return "prioritize_admission"

    if category == "warm":

        if follow_up_requested:
            return "schedule_follow_up"

        return "nurture_lead"

    # Cold leads require information or clarification.

    if intent.primary_intent.intent == "unknown":

        return "clarify_requirements"

    if follow_up_requested:

        return "clarify_requirements"

    return "provide_information"


# --------------------------------------------------
# ACTION RECOMMENDATION REASON
# --------------------------------------------------


def build_qualification_action_reason(
    action: QualificationAction,
) -> QualificationReason:
    """
    Explain the recommended next action.

    Action reasons do not contribute score points.
    """

    descriptions = {
        "provide_information": (
            "Provide relevant information and "
            "continue assessing customer requirements"
        ),
        "clarify_requirements": (
            "Clarify customer requirements or "
            "confirm the requested next step"
        ),
        "nurture_lead": (
            "Continue nurturing customer interest "
            "through relevant information and "
            "appropriate follow-up"
        ),
        "schedule_follow_up": (
            "Recommend arranging a follow-up after "
            "confirming customer preferences, "
            "availability and consent"
        ),
        "prioritize_admission": (
            "Prioritize admission-related assistance "
            "and confirm the customer's next steps"
        ),
        "recommend_human_assistance": (
            "Recommend human assistance before "
            "continuing sales-related activities"
        ),
        "no_sales_follow_up": (
            "Do not recommend automatic sales "
            "follow-up for the current CRM lead status"
        ),
    }

    if (
        not isinstance(action, str)
        or action not in descriptions
    ):

        raise ValueError(
            "Unsupported qualification action"
        )

    return QualificationReason(
        code="recommended_action",
        description=descriptions[action],
        component="advisory",
        points=0,
    )


# --------------------------------------------------
# COMPLETE LEAD QUALIFICATION ENGINE
# --------------------------------------------------


def qualify_lead(
    request: LeadQualificationRequest,
) -> LeadQualificationResponse:
    """
    Generate a complete, explainable and validated
    lead qualification response.

    The engine evaluates:

    1. Customer buying signals.
    2. Relevant intent confidence.
    3. Optional contact availability.
    4. Conversation engagement.
    5. Qualification category.
    6. Operational priority.
    7. Recommended next action.
    8. Human assistance requirements.

    This is a deterministic, database-independent
    qualification engine.

    It does not execute actions or modify records.
    """

    validated = validate_lead_qualification_request(
        request
    )

    breakdown, category, reasons = (
        assess_lead_qualification(
            validated
        )
    )

    score = breakdown.total_score

    priority = determine_qualification_priority(
        validated,
        score,
    )

    recommended_action = (
        determine_qualification_action(
            validated,
            score,
        )
    )

    action_reason = (
        build_qualification_action_reason(
            recommended_action
        )
    )

    final_reasons = validate_qualification_reasons(
        breakdown,
        [
            *reasons,
            action_reason,
        ],
    )

    intent = validated.intent_detection

    profile = validated.lead_profile

    return LeadQualificationResponse(
        score=score,
        category=category,
        priority=priority,
        recommended_action=recommended_action,
        primary_intent=intent.primary_intent.intent,
        buying_signals=normalize_buying_signals(
            intent.buying_signals
        ),
        score_breakdown=breakdown,
        reasons=final_reasons,
        requires_human=qualification_requires_human(
            intent
        ),
        lead_profile_available=(
            profile is not None
        ),
        lead_status=(
            profile.status
            if profile is not None
            else None
        ),
        customer_message_count=(
            validated.conversation_context
            .customer_message_count
        ),
    )
