
from types import MappingProxyType
from typing import Callable, Mapping

from app.schemas.ai_action import (
    ActionType,
    AIActionExecutionRequest,
    AIActionPolicyDecision,
    AIActionExecutionResult,
)

from app.services.action_registry import (
    get_action_definition,
    list_supported_actions,
)

from app.services.action_policy import (
    evaluate_action_policy,
    validate_action_execution_request,
)


# --------------------------------------------------
# ACTION HANDLER ERRORS
# --------------------------------------------------


class ActionHandlerError(ValueError):
    """Raised when an internal action handler is invalid."""


# --------------------------------------------------
# HANDLER CONTEXT VALIDATION
# --------------------------------------------------


def validate_handler_context(
    request: AIActionExecutionRequest,
    policy: AIActionPolicyDecision,
    expected_action: ActionType,
) -> AIActionPolicyDecision:
    """
    Validate the request and recompute its policy.

    Handler execution cannot rely on a caller-supplied
    policy decision without verifying its integrity.
    """

    validated_request = validate_action_execution_request(
        request
    )

    if not isinstance(
        policy,
        AIActionPolicyDecision,
    ):

        raise ActionHandlerError(
            "A validated action policy is required"
        )

    try:

        validated_policy = (
            AIActionPolicyDecision.model_validate(
                policy.model_dump()
            )
        )

    except ValueError:

        raise ActionHandlerError(
            "Invalid action policy"
        ) from None

    expected_policy = evaluate_action_policy(
        validated_request
    )

    if validated_policy != expected_policy:

        raise ActionHandlerError(
            "Action policy does not match execution request"
        )

    if validated_policy.action_type != expected_action:

        raise ActionHandlerError(
            "Action handler does not match selected action"
        )

    return validated_policy


# --------------------------------------------------
# INTERNAL ACTION RESULT CONSTRUCTION
# --------------------------------------------------


def build_internal_action_result(
    request: AIActionExecutionRequest,
    policy: AIActionPolicyDecision,
    expected_action: ActionType,
) -> AIActionExecutionResult:
    """
    Build a deterministic internal action result.

    This function performs no external communication,
    database writes, scheduling or CRM modifications.
    """

    validated_policy = validate_handler_context(
        request=request,
        policy=policy,
        expected_action=expected_action,
    )

    definition = get_action_definition(
        expected_action
    )

    if definition.external_action_enabled:

        raise ActionHandlerError(
            "External action execution is disabled"
        )

    if definition.crm_update_enabled:

        raise ActionHandlerError(
            "Automatic CRM modifications are disabled"
        )

    return AIActionExecutionResult(
        action_type=definition.action_type,
        priority=validated_policy.priority,
        status=validated_policy.status,
        outcome=definition.outcome,
        reason_code=validated_policy.reason_code,
        message=definition.result_message,
        requires_human=validated_policy.requires_human,
        external_action_performed=False,
        crm_updated=False,
    )


# --------------------------------------------------
# INFORMATION HANDLER
# --------------------------------------------------


def handle_provide_information(
    request: AIActionExecutionRequest,
    policy: AIActionPolicyDecision,
) -> AIActionExecutionResult:

    return build_internal_action_result(
        request=request,
        policy=policy,
        expected_action="provide_information",
    )


# --------------------------------------------------
# CLARIFICATION HANDLER
# --------------------------------------------------


def handle_clarify_requirements(
    request: AIActionExecutionRequest,
    policy: AIActionPolicyDecision,
) -> AIActionExecutionResult:

    return build_internal_action_result(
        request=request,
        policy=policy,
        expected_action="clarify_requirements",
    )


# --------------------------------------------------
# LEAD NURTURING HANDLER
# --------------------------------------------------


def handle_nurture_lead(
    request: AIActionExecutionRequest,
    policy: AIActionPolicyDecision,
) -> AIActionExecutionResult:

    return build_internal_action_result(
        request=request,
        policy=policy,
        expected_action="nurture_lead",
    )


# --------------------------------------------------
# FOLLOW-UP HANDLER
# --------------------------------------------------


def handle_schedule_follow_up(
    request: AIActionExecutionRequest,
    policy: AIActionPolicyDecision,
) -> AIActionExecutionResult:
    """
    Return a deferred follow-up result.

    No appointment or CRM follow-up is created.
    """

    return build_internal_action_result(
        request=request,
        policy=policy,
        expected_action="schedule_follow_up",
    )


# --------------------------------------------------
# ADMISSION PRIORITY HANDLER
# --------------------------------------------------


def handle_prioritize_admission(
    request: AIActionExecutionRequest,
    policy: AIActionPolicyDecision,
) -> AIActionExecutionResult:

    return build_internal_action_result(
        request=request,
        policy=policy,
        expected_action="prioritize_admission",
    )


# --------------------------------------------------
# HUMAN ASSISTANCE HANDLER
# --------------------------------------------------


def handle_recommend_human_assistance(
    request: AIActionExecutionRequest,
    policy: AIActionPolicyDecision,
) -> AIActionExecutionResult:
    """
    Produce an internal human assistance recommendation.

    No human agent is notified or connected.
    """

    return build_internal_action_result(
        request=request,
        policy=policy,
        expected_action="recommend_human_assistance",
    )


# --------------------------------------------------
# RESTRICTED SALES HANDLER
# --------------------------------------------------


def handle_no_sales_follow_up(
    request: AIActionExecutionRequest,
    policy: AIActionPolicyDecision,
) -> AIActionExecutionResult:

    return build_internal_action_result(
        request=request,
        policy=policy,
        expected_action="no_sales_follow_up",
    )


# --------------------------------------------------
# HANDLER REGISTRY
# --------------------------------------------------

ActionHandler = Callable[
    [
        AIActionExecutionRequest,
        AIActionPolicyDecision,
    ],
    AIActionExecutionResult,
]


ACTION_HANDLERS: Mapping[
    ActionType,
    ActionHandler,
] = MappingProxyType(
    {
        "provide_information": (
            handle_provide_information
        ),
        "clarify_requirements": (
            handle_clarify_requirements
        ),
        "nurture_lead": (
            handle_nurture_lead
        ),
        "schedule_follow_up": (
            handle_schedule_follow_up
        ),
        "prioritize_admission": (
            handle_prioritize_admission
        ),
        "recommend_human_assistance": (
            handle_recommend_human_assistance
        ),
        "no_sales_follow_up": (
            handle_no_sales_follow_up
        ),
    }
)


# --------------------------------------------------
# HANDLER REGISTRY VALIDATION
# --------------------------------------------------


def validate_action_handlers() -> None:

    expected_actions = set(
        list_supported_actions()
    )

    registered_handlers = set(
        ACTION_HANDLERS.keys()
    )

    if registered_handlers != expected_actions:

        raise ActionHandlerError(
            "Action handlers do not match supported actions"
        )

    for handler in ACTION_HANDLERS.values():

        if not callable(handler):

            raise ActionHandlerError(
                "Invalid action handler"
            )


# --------------------------------------------------
# HANDLER LOOKUP
# --------------------------------------------------


def get_action_handler(
    action_type: ActionType,
) -> ActionHandler:

    if not isinstance(action_type, str):

        raise ActionHandlerError(
            "Action type must be a string"
        )

    if action_type not in ACTION_HANDLERS:

        raise ActionHandlerError(
            "Unsupported action handler"
        )

    return ACTION_HANDLERS[action_type]


validate_action_handlers()
