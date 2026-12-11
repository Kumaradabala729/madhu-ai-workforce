
from dataclasses import dataclass
from typing import Optional
from uuid import UUID

from app.schemas.ai_action import (
    AIActionExecutionRequest,
    AIActionPolicyDecision,
)

from app.schemas.intent import (
    IntentDetectionResponse,
)

from app.schemas.lead_qualification import (
    LeadQualificationRequest,
    LeadQualificationResponse,
    QualificationConversationContext,
    QualificationLeadProfile,
)

from app.services.intent_detection import (
    detect_intent,
)

from app.services.lead_qualification import (
    qualify_lead,
)

from app.services.action_policy import (
    ActionPolicyError,
    evaluate_action_policy,
    validate_action_qualification,
)


# --------------------------------------------------
# ACTION SELECTION ERRORS
# --------------------------------------------------


class ActionSelectionError(ValueError):
    """
    Raised when an action cannot be selected from
    validated qualification data.
    """


# --------------------------------------------------
# ACTION SELECTION RESULT
# --------------------------------------------------


@dataclass(frozen=True)
class SelectedAIAction:
    """
    Internal action selection result.

    Selection does not execute an action or persist
    any database records.
    """

    request: AIActionExecutionRequest

    policy: AIActionPolicyDecision


# --------------------------------------------------
# IDENTIFIER VALIDATION
# --------------------------------------------------


def validate_action_identifier(
    value: UUID,
    field_name: str,
) -> UUID:
    """
    Require a valid, non-nil UUID for internal
    action identifiers.
    """

    if not isinstance(value, UUID):

        raise ActionSelectionError(
            f"Invalid {field_name}"
        )

    if value.int == 0:

        raise ActionSelectionError(
            f"Invalid {field_name}"
        )

    return value


# --------------------------------------------------
# QUALIFICATION RECOMPUTATION
# --------------------------------------------------


def recompute_action_qualification(
    *,
    content: str,
    customer_message_count: int,
    lead_profile: Optional[
        QualificationLeadProfile
    ] = None,
    expected_intent: Optional[
        IntentDetectionResponse
    ] = None,
    expected_qualification: Optional[
        LeadQualificationResponse
    ] = None,
) -> LeadQualificationResponse:
    """
    Recompute qualification using the original customer
    message and trusted server-side conversation context.

    Optional expected results must match the recomputed
    results exactly.

    Customer message counts and lead profiles must be
    obtained from trusted server-side sources by callers.
    """

    if not isinstance(content, str):

        raise ActionSelectionError(
            "Customer message must be a string"
        )

    if not content.strip():

        raise ActionSelectionError(
            "Customer message cannot be empty"
        )

    if (
        lead_profile is not None
        and not isinstance(
            lead_profile,
            QualificationLeadProfile,
        )
    ):

        raise ActionSelectionError(
            "Invalid qualification lead profile"
        )

    try:

        detected_intent = detect_intent(
            content
        )

        if expected_intent is not None:

            if not isinstance(
                expected_intent,
                IntentDetectionResponse,
            ):

                raise ActionSelectionError(
                    "Invalid expected intent detection"
                )

            validated_intent = (
                IntentDetectionResponse.model_validate(
                    expected_intent.model_dump()
                )
            )

            if validated_intent != detected_intent:

                raise ActionSelectionError(
                    "Intent detection does not match "
                    "customer message"
                )

        conversation_context = (
            QualificationConversationContext(
                customer_message_count=(
                    customer_message_count
                )
            )
        )

        validated_profile = None

        if lead_profile is not None:

            validated_profile = (
                QualificationLeadProfile.model_validate(
                    lead_profile.model_dump()
                )
            )

        qualification_request = (
            LeadQualificationRequest(
                intent_detection=detected_intent,
                lead_profile=validated_profile,
                conversation_context=(
                    conversation_context
                ),
            )
        )

        qualification = qualify_lead(
            qualification_request
        )

        if expected_qualification is not None:

            validated_qualification = (
                validate_action_qualification(
                    expected_qualification
                )
            )

            if (
                validated_qualification
                != qualification
            ):

                raise ActionSelectionError(
                    "Lead qualification does not match "
                    "trusted conversation context"
                )

        return qualification

    except ActionSelectionError:

        raise

    except ValueError:

        raise ActionSelectionError(
            "Invalid action qualification context"
        ) from None


# --------------------------------------------------
# ACTION REQUEST CONSTRUCTION
# --------------------------------------------------


def build_action_execution_request(
    *,
    organization_id: UUID,
    ai_employee_id: UUID,
    conversation_id: UUID,
    source_message_id: UUID,
    qualification: LeadQualificationResponse,
) -> AIActionExecutionRequest:
    """
    Construct a validated internal action request.

    This function validates identifier format and
    qualification integrity, not database ownership.
    """

    organization_uuid = (
        validate_action_identifier(
            organization_id,
            "organization ID",
        )
    )

    employee_uuid = (
        validate_action_identifier(
            ai_employee_id,
            "AI employee ID",
        )
    )

    conversation_uuid = (
        validate_action_identifier(
            conversation_id,
            "conversation ID",
        )
    )

    message_uuid = (
        validate_action_identifier(
            source_message_id,
            "source message ID",
        )
    )

    try:

        validated_qualification = (
            validate_action_qualification(
                qualification
            )
        )

        return AIActionExecutionRequest(
            organization_id=organization_uuid,
            ai_employee_id=employee_uuid,
            conversation_id=conversation_uuid,
            source_message_id=message_uuid,
            qualification=validated_qualification,
        )

    except ValueError:

        raise ActionSelectionError(
            "Invalid action execution request"
        ) from None


# --------------------------------------------------
# QUALIFICATION-BASED ACTION SELECTION
# --------------------------------------------------


def select_qualification_action(
    *,
    organization_id: UUID,
    ai_employee_id: UUID,
    conversation_id: UUID,
    source_message_id: UUID,
    content: str,
    customer_message_count: int,
    lead_profile: Optional[
        QualificationLeadProfile
    ] = None,
    expected_intent: Optional[
        IntentDetectionResponse
    ] = None,
    expected_qualification: Optional[
        LeadQualificationResponse
    ] = None,
) -> SelectedAIAction:
    """
    Select a supported action from recomputed
    lead qualification data.

    Workflow:

    1. Recompute customer intent.
    2. Recompute lead qualification.
    3. Validate expected results when supplied.
    4. Construct an internal action request.
    5. Evaluate execution policies.
    6. Return the selected action and policy.

    No external communication, database writes,
    appointments or CRM modifications occur here.
    """

    qualification = recompute_action_qualification(
        content=content,
        customer_message_count=customer_message_count,
        lead_profile=lead_profile,
        expected_intent=expected_intent,
        expected_qualification=expected_qualification,
    )

    request = build_action_execution_request(
        organization_id=organization_id,
        ai_employee_id=ai_employee_id,
        conversation_id=conversation_id,
        source_message_id=source_message_id,
        qualification=qualification,
    )

    try:

        policy = evaluate_action_policy(
            request
        )

    except ActionPolicyError:

        raise ActionSelectionError(
            "Selected action violates execution policy"
        ) from None

    return SelectedAIAction(
        request=request,
        policy=policy,
    )
