
import logging

from app.schemas.ai_action import (
    AIActionExecutionRequest,
    AIActionPolicyDecision,
    AIActionExecutionResult,
)

from app.services.action_registry import (
    get_action_definition,
)

from app.services.action_policy import (
    evaluate_action_policy,
    validate_action_execution_request,
)

from app.services.action_selection import (
    SelectedAIAction,
)

from app.services.action_handlers import (
    get_action_handler,
)


logger = logging.getLogger(__name__)


# --------------------------------------------------
# ACTION EXECUTION ERRORS
# --------------------------------------------------


class ActionExecutionError(ValueError):
    """Raised when action execution validation fails."""


# --------------------------------------------------
# SELECTED ACTION VALIDATION
# --------------------------------------------------


def validate_selected_action(
    selected: SelectedAIAction,
) -> SelectedAIAction:
    """
    Revalidate selected action data before dispatch.

    Database authorization and ownership checks
    must be performed by the persistence layer.
    """

    if not isinstance(
        selected,
        SelectedAIAction,
    ):

        raise ActionExecutionError(
            "A selected AI action is required"
        )

    try:

        request = validate_action_execution_request(
            selected.request
        )

        if not isinstance(
            selected.policy,
            AIActionPolicyDecision,
        ):

            raise ActionExecutionError(
                "Invalid selected action policy"
            )

        policy = AIActionPolicyDecision.model_validate(
            selected.policy.model_dump()
        )

        expected_policy = evaluate_action_policy(
            request
        )

        if policy != expected_policy:

            raise ActionExecutionError(
                "Selected action policy does not match "
                "the execution request"
            )

        return SelectedAIAction(
            request=request,
            policy=expected_policy,
        )

    except ActionExecutionError:

        raise

    except ValueError:

        raise ActionExecutionError(
            "Invalid selected action"
        ) from None


# --------------------------------------------------
# EXECUTION RESULT VALIDATION
# --------------------------------------------------


def validate_action_execution_result(
    result: AIActionExecutionResult,
    policy: AIActionPolicyDecision,
) -> AIActionExecutionResult:
    """
    Ensure a handler result matches the expected
    action policy and registered outcome.
    """

    if not isinstance(
        result,
        AIActionExecutionResult,
    ):

        raise ActionExecutionError(
            "Invalid action execution result"
        )

    if not isinstance(
        policy,
        AIActionPolicyDecision,
    ):

        raise ActionExecutionError(
            "Invalid action execution policy"
        )

    try:

        validated_result = (
            AIActionExecutionResult.model_validate(
                result.model_dump()
            )
        )

        validated_policy = (
            AIActionPolicyDecision.model_validate(
                policy.model_dump()
            )
        )

    except ValueError:

        raise ActionExecutionError(
            "Invalid action result or policy data"
        ) from None

    definition = get_action_definition(
        validated_policy.action_type
    )

    if validated_result.action_type != (
        validated_policy.action_type
    ):

        raise ActionExecutionError(
            "Action execution type mismatch"
        )

    if validated_result.priority != (
        validated_policy.priority
    ):

        raise ActionExecutionError(
            "Action execution priority mismatch"
        )

    if validated_result.status != (
        validated_policy.status
    ):

        raise ActionExecutionError(
            "Action execution status mismatch"
        )

    if validated_result.outcome != (
        definition.outcome
    ):

        raise ActionExecutionError(
            "Action execution outcome mismatch"
        )

    if validated_result.reason_code != (
        validated_policy.reason_code
    ):

        raise ActionExecutionError(
            "Action execution reason mismatch"
        )

    if validated_result.requires_human != (
        validated_policy.requires_human
    ):

        raise ActionExecutionError(
            "Action human assistance requirement mismatch"
        )

    if validated_result.message != (
        definition.result_message
    ):

        raise ActionExecutionError(
            "Action execution message mismatch"
        )

    if validated_result.external_action_performed:

        raise ActionExecutionError(
            "External actions are disabled"
        )

    if validated_result.crm_updated:

        raise ActionExecutionError(
            "Automatic CRM modifications are disabled"
        )

    return validated_result


# --------------------------------------------------
# FAILURE RESULT CONSTRUCTION
# --------------------------------------------------


def build_failed_action_result(
    policy: AIActionPolicyDecision,
) -> AIActionExecutionResult:
    """
    Return a sanitized failure result.

    Internal exception details are not exposed
    through the customer-facing result.
    """

    if not isinstance(
        policy,
        AIActionPolicyDecision,
    ):

        raise ActionExecutionError(
            "A valid action policy is required"
        )

    try:

        validated_policy = (
            AIActionPolicyDecision.model_validate(
                policy.model_dump()
            )
        )

    except ValueError:

        raise ActionExecutionError(
            "Invalid action failure policy"
        ) from None

    return AIActionExecutionResult(
        action_type=validated_policy.action_type,
        priority=validated_policy.priority,
        status="failed",
        outcome="execution_failed",
        reason_code="execution_error",
        message=(
            "Internal action processing failed. "
            "No external action or CRM modification "
            "was performed."
        ),
        requires_human=validated_policy.requires_human,
        external_action_performed=False,
        crm_updated=False,
    )


# --------------------------------------------------
# ACTION EXECUTION
# --------------------------------------------------


def execute_selected_action(
    selected: SelectedAIAction,
) -> AIActionExecutionResult:
    """
    Dispatch a validated action to its registered handler.

    Deferred and blocked handlers only construct
    their corresponding internal outcome records.

    This function does not commit database changes
    or perform external actions.
    """

    validated = validate_selected_action(
        selected
    )

    request = validated.request

    policy = validated.policy

    try:

        handler = get_action_handler(
            policy.action_type
        )

        result = handler(
            request,
            policy,
        )

        return validate_action_execution_result(
            result=result,
            policy=policy,
        )

    except Exception as exc:

        # Avoid logging customer content, credentials
        # or potentially sensitive exception messages.

        logger.error(
            "Internal AI action failed: action=%s "
            "error_type=%s",
            policy.action_type,
            type(exc).__name__,
        )

        return build_failed_action_result(
            policy
        )


# --------------------------------------------------
# REQUEST-BASED EXECUTION ENTRY POINT
# --------------------------------------------------


def execute_action_request(
    request: AIActionExecutionRequest,
) -> AIActionExecutionResult:
    """
    Evaluate and process a validated internal request.

    This entry point must not be exposed directly
    to untrusted API or customer input.
    """

    try:

        validated_request = (
            validate_action_execution_request(
                request
            )
        )

        policy = evaluate_action_policy(
            validated_request
        )

    except ValueError:

        raise ActionExecutionError(
            "Invalid action execution request"
        ) from None

    selected = SelectedAIAction(
        request=validated_request,
        policy=policy,
    )

    return execute_selected_action(
        selected
    )
