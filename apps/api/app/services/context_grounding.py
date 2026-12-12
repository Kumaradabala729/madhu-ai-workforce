
from typing import Sequence, Tuple

from app.schemas.conversation_context import (
    ConversationContextResolution,
)

from app.services.conversation_context import (
    extract_subject_from_title,
    normalize_context_text,
    validate_subject_candidates,
)

from app.services.knowledge_retrieval import (
    KnowledgeRetrievalResult,
)


CONTEXT_GROUNDING_VERSION = "1.0.0"


SUPPORTED_SUBJECT_CATEGORIES = frozenset(
    {
        "course",
        "fees",
    }
)


def knowledge_matches_resolved_subject(
    result: KnowledgeRetrievalResult,
    subject: str,
) -> bool:
    """
    Determine whether a knowledge reference belongs
    to the exact resolved conversation subject.

    Partial subject matches are not accepted.

    Matching a subject does not establish that every
    requested business fact is supported.
    """

    if not isinstance(
        result,
        KnowledgeRetrievalResult,
    ):

        raise ValueError(
            "Invalid knowledge retrieval result"
        )

    validated_subject = (
        validate_subject_candidates(
            (subject,)
        )[0]
    )

    if (
        result.category
        not in SUPPORTED_SUBJECT_CATEGORIES
    ):

        return False

    try:

        reference_subject = (
            extract_subject_from_title(
                result.title
            )
        )

    except ValueError:

        return False

    if reference_subject is None:

        return False

    return (
        normalize_context_text(
            reference_subject
        )
        == normalize_context_text(
            validated_subject
        )
    )


def filter_subject_grounded_knowledge(
    results: Sequence[KnowledgeRetrievalResult],
    context_resolution: ConversationContextResolution,
) -> Tuple[KnowledgeRetrievalResult, ...]:
    """
    Filter retrieved references using the resolved
    conversation subject.

    Preserve reference order.

    Reject mixed-organization reference collections.

    Never use conversation history as factual evidence.

    Ambiguous or unresolved contexts cannot authorize
    knowledge references.
    """

    if not isinstance(
        context_resolution,
        ConversationContextResolution,
    ):

        raise ValueError(
            "Invalid conversation context resolution"
        )

    if isinstance(results, (str, bytes)):

        raise ValueError(
            "Knowledge results must be a sequence"
        )

    if not isinstance(results, Sequence):

        raise ValueError(
            "Invalid knowledge result sequence"
        )

    validated_results = []

    organization_id = None

    for result in results:

        if not isinstance(
            result,
            KnowledgeRetrievalResult,
        ):

            raise ValueError(
                "Invalid knowledge retrieval result"
            )

        if organization_id is None:

            organization_id = result.organization_id

        elif (
            result.organization_id
            != organization_id
        ):

            raise ValueError(
                "Knowledge references cannot "
                "mix organizations"
            )

        validated_results.append(result)

    if context_resolution.requires_clarification:

        return ()

    subject = context_resolution.resolved_subject

    if subject is None:

        return tuple(validated_results)

    return tuple(
        result
        for result in validated_results
        if knowledge_matches_resolved_subject(
            result,
            subject,
        )
    )


def has_resolved_subject_evidence(
    results: Sequence[KnowledgeRetrievalResult],
    context_resolution: ConversationContextResolution,
) -> bool:
    """
    Check whether retrieved knowledge contains
    evidence associated with the resolved subject.

    This check establishes subject association only.
    It does not verify prices, durations, discounts
    or other individual business claims.
    """

    grounded_results = (
        filter_subject_grounded_knowledge(
            results,
            context_resolution,
        )
    )

    if context_resolution.requires_clarification:

        return False

    if context_resolution.resolved_subject is None:

        return False

    return bool(grounded_results)
