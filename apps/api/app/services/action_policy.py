
from app.schemas.ai_action import (
    AIActionExecutionRequest,
    AIActionPolicyDecision,
)

from app.schemas.lead_qualification import (
    LeadQualificationResponse,
)

from app.services.action_registry import (
    ActionDefinition,
    get_action_definition,
)


# --------------------------------------------------
# ACTION POLICY ERRORS
# --------------------------------------------------


class ActionPolicyError(ValueError):
    """
    Raised when an action violates execution policies.
    """


# --------------------------------------------------
# REQUEST VALIDATION
# --------------------------------------------------


def validate_action_execution_request(
    request: AIActionExecutionRequest,
) -> AIActionExecutionRequest:
    """
    Revalidate an internal action request.

    Frozen Pydantic models can still contain mutable
    nested data, so validation is repeated before use.

    This function validates schema integrity only.
    Database ownership and authorization must be
    verified by the execution service.
    """

    if not isinstance(
        request,
        AIActionExecutionRequest,
    ):

        raise ActionPolicyError(
            "A validated action execution request is required"
        )

    try:

        return AIActionExecutionRequest.model_validate(
            request.model_dump()
        )

    except ValueError:

        raise ActionPolicyError(
            "Invalid action execution request"
        ) from None


# --------------------------------------------------
# QUALIFICATION VALIDATION
# --------------------------------------------------


def validate_action_qualification(
    qualification: LeadQualificationResponse,
) -> LeadQualificationResponse:
    """
    Validate qualification data before selecting an action.
    """

    if not isinstance(
        qualification,
        LeadQualificationResponse,
    ):

        raise ActionPolicyError(
            "A validated lead qualification result is required"
        )

    try:

        return LeadQualificationResponse.model_validate(
            qualification.model_dump()
        )

    except ValueError:

        raise ActionPolicyError(
            "Invalid lead qualification result"
        ) from None


# --------------------------------------------------
# ACTION COMPATIBILITY
# --------------------------------------------------


def validate_action_compatibility(
    qualification: LeadQualificationResponse,
    definition: ActionDefinition,
) -> None:
    """
    Ensure the recommended action is compatible with
    the qualification result and registry definition.
    """

    validated = validate_action_qualification(
        qualification
    )

    if not isinstance(
        definition,
        ActionDefinition,
    ):

        raise ActionPolicyError(
            "A valid action definition is required"
        )

    registered_definition = get_action_definition(
        validated.recommended_action
    )

    if definition != registered_definition:

        raise ActionPolicyError(
            "Action definition does not match the registry"
        )

    if definition.action_type != (
        validated.recommended_action
    ):

        raise ActionPolicyError(
            "Action does not match qualification recommendation"
        )

    if validated.priority not in (
        definition.allowed_priorities
    ):

        raise ActionPolicyError(
            "Qualification priority is not permitted "
            "for this action"
        )

    if validated.requires_human != (
        definition.requires_human
    ):

        raise ActionPolicyError(
            "Human assistance policy mismatch"
        )

    # Human assistance takes precedence over
    # all sales-related actions.

    if validated.requires_human:

        if definition.action_type != (
            "recommend_human_assistance"
        ):

            raise ActionPolicyError(
                "Human assistance must take precedence"
            )

        if validated.priority != "urgent":

            raise ActionPolicyError(
                "Human assistance requires urgent priority"
            )

    # Terminal CRM statuses must not trigger
    # automatic sales follow-up.

    if (
        not validated.requires_human
        and validated.lead_status in (
            "converted",
            "lost",
        )
        and definition.action_type != (
            "no_sales_follow_up"
        )
    ):

        raise ActionPolicyError(
            "Automatic sales follow-up is not permitted "
            "for the current lead status"
        )

    # Follow-up scheduling requires explicit detected
    # callback or appointment interest.
    # Detected interest is not customer consent.

    if definition.action_type == "schedule_follow_up":

        buying_signals = set(
            validated.buying_signals
        )

        if not buying_signals.intersection(
            {
                "appointment_interest",
                "callback_interest",
            }
        ):

            raise ActionPolicyError(
                "Follow-up recommendation requires "
                "callback or appointment interest"
            )

        if definition.allowed:

            raise ActionPolicyError(
                "Automatic follow-up scheduling is disabled"
            )

    if definition.external_action_enabled:

        raise ActionPolicyError(
            "External actions are disabled"
        )

    if definition.crm_update_enabled:

        raise ActionPolicyError(
            "Automatic CRM modifications are disabled"
        )


# --------------------------------------------------
# ACTION POLICY EVALUATION
# --------------------------------------------------


def evaluate_action_policy(
    request: AIActionExecutionRequest,
) -> AIActionPolicyDecision:
    """
    Evaluate the recommended action using the
    immutable action registry.

    No database writes, customer communication,
    appointments or CRM modifications occur here.
    """

    validated_request = (
        validate_action_execution_request(
            request
        )
    )

    qualification = validate_action_qualification(
        validated_request.qualification
    )

    definition = get_action_definition(
        qualification.recommended_action
    )

    validate_action_compatibility(
        qualification=qualification,
        definition=definition,
    )

    return AIActionPolicyDecision(
        action_type=definition.action_type,
        priority=qualification.priority,
        allowed=definition.allowed,
        status=definition.status,
        reason_code=definition.reason_code,
        reason=definition.reason,
        requires_human=definition.requires_human,
    )
