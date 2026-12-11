
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping, Tuple, get_args

from app.schemas.ai_action import (
    ActionType,
    ActionPriority,
    ActionOutcome,
    ActionReasonCode,
)


# --------------------------------------------------
# ACTION REGISTRY TYPES
# --------------------------------------------------

PolicyStatus = Literal[
    "completed",
    "deferred",
    "blocked",
]


@dataclass(frozen=True)
class ActionDefinition:
    """
    Immutable definition of a supported internal AI action.
    """

    action_type: ActionType

    description: str

    allowed_priorities: Tuple[ActionPriority, ...]

    allowed: bool

    status: PolicyStatus

    outcome: ActionOutcome

    reason_code: ActionReasonCode

    reason: str

    result_message: str

    requires_human: bool = False

    requires_linked_lead: bool = False

    requires_customer_consent: bool = False

    requires_confirmed_schedule: bool = False

    external_action_enabled: bool = False

    crm_update_enabled: bool = False


# --------------------------------------------------
# SUPPORTED ACTION DEFINITIONS
# --------------------------------------------------

ACTION_REGISTRY: Mapping[
    ActionType,
    ActionDefinition,
] = MappingProxyType(
    {
        "provide_information": ActionDefinition(
            action_type="provide_information",
            description=(
                "Recommend providing relevant customer "
                "information"
            ),
            allowed_priorities=("low",),
            allowed=True,
            status="completed",
            outcome="information_recommended",
            reason_code="information_required",
            reason=(
                "The customer requires relevant information "
                "before further qualification"
            ),
            result_message=(
                "Information recommendation recorded. "
                "No external communication was performed."
            ),
        ),

        "clarify_requirements": ActionDefinition(
            action_type="clarify_requirements",
            description=(
                "Recommend clarification of customer "
                "requirements"
            ),
            allowed_priorities=("low",),
            allowed=True,
            status="completed",
            outcome="clarification_recommended",
            reason_code="clarification_required",
            reason=(
                "Additional customer requirements or "
                "preferences must be clarified"
            ),
            result_message=(
                "Clarification recommendation recorded. "
                "No additional message was sent."
            ),
        ),

        "nurture_lead": ActionDefinition(
            action_type="nurture_lead",
            description=(
                "Recommend continued lead nurturing"
            ),
            allowed_priorities=("medium",),
            allowed=True,
            status="completed",
            outcome="nurturing_recommended",
            reason_code="nurturing_required",
            reason=(
                "The customer has demonstrated moderate "
                "buying interest"
            ),
            result_message=(
                "Lead nurturing recommendation recorded. "
                "No customer contact or CRM update occurred."
            ),
        ),

        "schedule_follow_up": ActionDefinition(
            action_type="schedule_follow_up",
            description=(
                "Evaluate a requested customer follow-up"
            ),
            allowed_priorities=("medium", "high"),
            allowed=False,
            status="deferred",
            outcome="follow_up_deferred",
            reason_code=(
                "follow_up_prerequisites_missing"
            ),
            reason=(
                "Follow-up scheduling requires a verified "
                "CRM lead association, customer consent "
                "and a confirmed schedule. Automatic "
                "scheduling is currently disabled."
            ),
            result_message=(
                "Follow-up recommendation deferred. "
                "No follow-up or appointment was created."
            ),
            requires_linked_lead=True,
            requires_customer_consent=True,
            requires_confirmed_schedule=True,
        ),

        "prioritize_admission": ActionDefinition(
            action_type="prioritize_admission",
            description=(
                "Recommend prioritizing admission assistance"
            ),
            allowed_priorities=("high",),
            allowed=True,
            status="completed",
            outcome="admission_prioritized",
            reason_code="admission_priority",
            reason=(
                "The qualification result indicates strong "
                "observed buying interest"
            ),
            result_message=(
                "Admission assistance priority recorded. "
                "No enrollment, payment or CRM modification "
                "was performed."
            ),
        ),

        "recommend_human_assistance": ActionDefinition(
            action_type="recommend_human_assistance",
            description=(
                "Record a recommendation for urgent "
                "human assistance"
            ),
            allowed_priorities=("urgent",),
            allowed=True,
            status="completed",
            outcome="human_assistance_requested",
            reason_code="human_assistance_required",
            reason=(
                "The customer requires human assistance "
                "before further sales-related activity"
            ),
            result_message=(
                "Human assistance recommendation generated. "
                "No human agent was notified or connected."
            ),
            requires_human=True,
        ),

        "no_sales_follow_up": ActionDefinition(
            action_type="no_sales_follow_up",
            description=(
                "Prevent this automatic sales follow-up action"
            ),
            allowed_priorities=("low",),
            allowed=False,
            status="blocked",
            outcome="sales_follow_up_blocked",
            reason_code="sales_follow_up_not_allowed",
            reason=(
                "The current lead status does not permit "
                "an automatic sales follow-up recommendation"
            ),
            result_message=(
                "Automatic sales follow-up blocked for "
                "this action. No external contact occurred."
            ),
        ),
    }
)


# --------------------------------------------------
# REGISTRY VALIDATION
# --------------------------------------------------


def validate_action_registry() -> None:
    """
    Verify that every supported action has a consistent
    and safe registry definition.
    """

    expected_actions = set(
        get_args(ActionType)
    )

    registered_actions = set(
        ACTION_REGISTRY.keys()
    )

    if registered_actions != expected_actions:

        raise ValueError(
            "Action registry does not match supported actions"
        )

    valid_priorities = set(
        get_args(ActionPriority)
    )

    valid_outcomes = set(
        get_args(ActionOutcome)
    )

    valid_reason_codes = set(
        get_args(ActionReasonCode)
    )

    for action_type, definition in (
        ACTION_REGISTRY.items()
    ):

        if definition.action_type != action_type:

            raise ValueError(
                "Action registry identifier mismatch"
            )

        if not definition.description.strip():

            raise ValueError(
                "Action description cannot be empty"
            )

        if not definition.reason.strip():

            raise ValueError(
                "Action reason cannot be empty"
            )

        if not definition.result_message.strip():

            raise ValueError(
                "Action result message cannot be empty"
            )

        if not definition.allowed_priorities:

            raise ValueError(
                "Action requires at least one priority"
            )

        if not set(
            definition.allowed_priorities
        ).issubset(valid_priorities):

            raise ValueError(
                "Unsupported action priority"
            )

        if len(
            definition.allowed_priorities
        ) != len(
            set(definition.allowed_priorities)
        ):

            raise ValueError(
                "Duplicate action priorities"
            )

        if definition.status not in (
            "completed",
            "deferred",
            "blocked",
        ):

            raise ValueError(
                "Unsupported action policy status"
            )

        if definition.allowed != (
            definition.status == "completed"
        ):

            raise ValueError(
                "Action permission and status mismatch"
            )

        if definition.outcome not in valid_outcomes:

            raise ValueError(
                "Unsupported action outcome"
            )

        if definition.reason_code not in valid_reason_codes:

            raise ValueError(
                "Unsupported action reason code"
            )

        if definition.requires_human != (
            action_type == "recommend_human_assistance"
        ):

            raise ValueError(
                "Invalid human assistance configuration"
            )

        if definition.requires_human:

            if definition.allowed_priorities != (
                "urgent",
            ):

                raise ValueError(
                    "Human assistance requires urgent priority"
                )

        elif "urgent" in definition.allowed_priorities:

            raise ValueError(
                "Urgent priority is reserved for human assistance"
            )

        if definition.external_action_enabled:

            raise ValueError(
                "External actions are currently disabled"
            )

        if definition.crm_update_enabled:

            raise ValueError(
                "Automatic CRM updates are currently disabled"
            )

        requires_prerequisites = any(
            (
                definition.requires_linked_lead,
                definition.requires_customer_consent,
                definition.requires_confirmed_schedule,
            )
        )

        if requires_prerequisites and definition.allowed:

            raise ValueError(
                "Actions requiring unverified prerequisites "
                "cannot be automatically executed"
            )

        if action_type == "schedule_follow_up":

            if definition.status != "deferred":

                raise ValueError(
                    "Automatic follow-up scheduling "
                    "must remain deferred"
                )

            if not all(
                (
                    definition.requires_linked_lead,
                    definition.requires_customer_consent,
                    definition.requires_confirmed_schedule,
                )
            ):

                raise ValueError(
                    "Follow-up prerequisites are incomplete"
                )

        if action_type == "no_sales_follow_up":

            if definition.status != "blocked":

                raise ValueError(
                    "Restricted sales follow-up must be blocked"
                )

            if definition.allowed_priorities != (
                "low",
            ):

                raise ValueError(
                    "Blocked sales follow-up requires low priority"
                )


# --------------------------------------------------
# REGISTRY LOOKUP
# --------------------------------------------------


def get_action_definition(
    action_type: ActionType,
) -> ActionDefinition:
    """
    Return the immutable definition of a supported action.
    """

    if not isinstance(action_type, str):

        raise ValueError(
            "Action type must be a string"
        )

    if action_type not in ACTION_REGISTRY:

        raise ValueError(
            "Unsupported AI action type"
        )

    return ACTION_REGISTRY[action_type]


def list_supported_actions() -> Tuple[ActionType, ...]:
    """
    Return supported actions in deterministic order.
    """

    return tuple(
        ACTION_REGISTRY.keys()
    )


def is_supported_action(
    action_type: str,
) -> bool:
    """
    Check whether an action exists in the registry.
    """

    return (
        isinstance(action_type, str)
        and action_type in ACTION_REGISTRY
    )


# Validate registry configuration during module import.

validate_action_registry()
