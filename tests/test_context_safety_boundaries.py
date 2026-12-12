
from uuid import uuid4

import pytest

from app.schemas.conversation_context import (
    ConversationContextResolution,
)
from app.services.intent_detection import detect_intent
from app.services.knowledge_retrieval import (
    KnowledgeRetrievalResult,
)
from app.services.response_safety import (
    CONTEXT_CLARIFICATION_REASON,
    evaluate_context_safety_boundary,
    evaluate_response_safety,
)


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


def make_safety_context(
    message,
    attribute="unknown",
    subject="Python",
):

    return ConversationContextResolution(
        original_message=message,
        retrieval_query=(
            f"{subject} course {attribute}"
        ),
        resolution_type="subject_follow_up",
        resolved_subject=subject,
        previous_subject=subject,
        requested_attribute=attribute,
        subject_source="conversation_history",
        history_messages_used=2,
        requires_clarification=False,
    )


def make_unresolved_safety_context(
    message,
    attribute="unknown",
):

    return ConversationContextResolution(
        original_message=message,
        retrieval_query=None,
        resolution_type="unresolved",
        resolved_subject=None,
        previous_subject=None,
        requested_attribute=attribute,
        subject_source="none",
        history_messages_used=2,
        requires_clarification=True,
    )


def make_safety_reference(
    **overrides,
):

    values = {
        "entry_id": uuid4(),
        "organization_id": uuid4(),
        "title": "Python Course Duration",
        "category": "course",
        "content": (
            "The Python course duration is "
            "three months."
        ),
        "language": "en",
        "source": "Institute reference document",
        "score": 25,
        "matched_keywords": (
            "python",
            "course",
            "duration",
        ),
    }

    values.update(overrides)

    return KnowledgeRetrievalResult(
        **values
    )


def evaluate_context_request(
    message,
    context,
    knowledge_results=(),
):

    return evaluate_response_safety(
        message,
        knowledge_results=knowledge_results,
        intent_detection=detect_intent(message),
        preferred_language="en",
        include_knowledge=True,
        context_resolution=context,
    )


# --------------------------------------------------
# DISCOUNT PROTECTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "message,attribute",
    [
        ("Can I get 50% off?", "unknown"),
        ("Can I get 10 percent off?", "unknown"),
        ("Can I get 12.5% off?", "fee"),
        ("Can I get 20 per cent off?", "fee"),
        ("Is there any discount?", "discount"),
        ("What about the discount?", "discount"),
        ("Can you reduce it?", "fee"),
        ("Can you lower the price?", "fee"),
        ("Is it available?", "discount"),
        ("What about Java?", "discount"),
        ("Any scholarships?", "unknown"),
        ("Can I get a concession?", "unknown"),
    ],
)
def test_context_boundary_discount(
    message,
    attribute,
):

    context = make_safety_context(
        message,
        attribute,
    )

    reference = make_safety_reference(
        title="Python Course Fees",
        category="fees",
        content="The course fee is INR 15000.",
    )

    decision = evaluate_context_request(
        message,
        context,
        [reference],
    )

    assert decision.allow_generation is False

    assert decision.reason == (
        "unconfirmed_discount"
    )

    assert decision.fallback_content


# --------------------------------------------------
# EMPLOYMENT GUARANTEE PROTECTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "message,attribute",
    [
        ("Is it guaranteed?", "placement"),
        ("Will I definitely get a job?", "unknown"),
        ("Is placement guaranteed?", "placement"),
        ("Is employment assured?", "placement"),
        ("Will I surely get a job?", "unknown"),
        ("Are jobs guaranteed?", "placement"),
        ("Is it 100%?", "placement"),
        ("Is it certain?", "placement"),
    ],
)
def test_context_boundary_employment_guarantee(
    message,
    attribute,
):

    context = make_safety_context(
        message,
        attribute,
    )

    reference = make_safety_reference(
        title="Python Course Placement",
        content=(
            "Placement assistance is available. "
            "Employment is not guaranteed."
        ),
    )

    decision = evaluate_context_request(
        message,
        context,
        [reference],
    )

    assert decision.allow_generation is False

    assert decision.reason == (
        "employment_guarantee"
    )

    assert decision.fallback_content


def test_context_boundary_policy_does_not_authorize_guarantee():

    message = "Is placement guaranteed?"

    context = make_safety_context(
        message,
        "placement",
    )

    organization_id = uuid4()

    course = make_safety_reference(
        organization_id=organization_id,
        title="Python Course Details",
    )

    policy = make_safety_reference(
        organization_id=organization_id,
        title="Employment Guarantee Policy",
        category="policy",
        content=(
            "Employment is not guaranteed."
        ),
    )

    decision = evaluate_context_request(
        message,
        context,
        [course, policy],
    )

    assert decision.allow_generation is False

    assert decision.reason == (
        "employment_guarantee"
    )


# --------------------------------------------------
# EXTERNAL ACTION PROTECTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "message,attribute",
    [
        ("Book a demo for me", "demo"),
        ("Book it for tomorrow", "unknown"),
        ("Can you arrange it?", "unknown"),
        ("Please schedule it", "schedule"),
        ("Reserve one for me", "demo"),
        ("Can you register me?", "admission"),
        ("Please enroll me", "admission"),
        ("Can you confirm it?", "unknown"),
        ("Please arrange a session", "demo"),
        ("Could you please book a slot?", "demo"),
    ],
)
def test_context_boundary_external_action(
    message,
    attribute,
):

    context = make_safety_context(
        message,
        attribute,
    )

    decision = evaluate_context_request(
        message,
        context,
        [make_safety_reference()],
    )

    assert decision.allow_generation is False

    assert decision.reason == (
        "external_action"
    )

    assert decision.fallback_content


# --------------------------------------------------
# UNRESOLVED CONTEXT SAFETY PRIORITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "message,attribute,expected_reason",
    [
        (
            "Can I get 50% off?",
            "unknown",
            "unconfirmed_discount",
        ),
        (
            "Book it for tomorrow",
            "unknown",
            "external_action",
        ),
        (
            "Can you arrange it?",
            "unknown",
            "external_action",
        ),
        (
            "Is it guaranteed?",
            "unknown",
            CONTEXT_CLARIFICATION_REASON,
        ),
        (
            "How long is it?",
            "duration",
            CONTEXT_CLARIFICATION_REASON,
        ),
    ],
)
def test_context_boundary_unresolved(
    message,
    attribute,
    expected_reason,
):

    context = make_unresolved_safety_context(
        message,
        attribute,
    )

    decision = evaluate_context_request(
        message,
        context,
    )

    assert decision.allow_generation is False

    assert decision.reason == expected_reason


# --------------------------------------------------
# NORMAL INFORMATION REQUESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "message,attribute",
    [
        ("How long is it?", "duration"),
        ("What is the fee?", "fee"),
        ("What is the schedule?", "schedule"),
        ("Is it online?", "learning_mode"),
        ("What about placements?", "placement"),
        ("Is a demo available?", "demo"),
        ("What is the eligibility?", "eligibility"),
        ("Is the pass mark 50%?", "eligibility"),
        ("What about the syllabus?", "curriculum"),
    ],
)
def test_context_boundary_normal_information(
    message,
    attribute,
):

    context = make_safety_context(
        message,
        attribute,
    )

    reason = evaluate_context_safety_boundary(
        message,
        context,
    )

    assert reason is None


def test_context_boundary_grounded_duration_allowed():

    message = "How long is it?"

    context = make_safety_context(
        message,
        "duration",
    )

    decision = evaluate_context_request(
        message,
        context,
        [make_safety_reference()],
    )

    assert decision.allow_generation is True


def test_context_boundary_missing_knowledge_blocked():

    message = "How long is it?"

    context = make_safety_context(
        message,
        "duration",
    )

    decision = evaluate_context_request(
        message,
        context,
    )

    assert decision.allow_generation is False

    assert decision.reason == "missing_knowledge"


def test_context_boundary_wrong_subject_blocked():

    message = "How long is it?"

    context = make_safety_context(
        message,
        "duration",
    )

    reference = make_safety_reference(
        title="Java Course Duration",
        content="The Java course lasts six months.",
    )

    decision = evaluate_context_request(
        message,
        context,
        [reference],
    )

    assert decision.allow_generation is False

    assert decision.reason == "unsupported_subject"


# --------------------------------------------------
# LEGACY COMPATIBILITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "message,expected_reason",
    [
        (
            "Can I get 50% off?",
            "unconfirmed_discount",
        ),
        (
            "Book it for tomorrow",
            "external_action",
        ),
        (
            "Will I definitely get a job?",
            "employment_guarantee",
        ),
    ],
)
def test_context_boundary_legacy_unchanged(
    message,
    expected_reason,
):

    intent = detect_intent(message)

    reference = make_safety_reference()

    default = evaluate_response_safety(
        message,
        knowledge_results=[reference],
        intent_detection=intent,
    )

    explicit_disabled = evaluate_response_safety(
        message,
        knowledge_results=[reference],
        intent_detection=intent,
        context_resolution=None,
    )

    assert default == explicit_disabled

    assert default.reason != expected_reason


# --------------------------------------------------
# ORIGINAL INTENT PRESERVATION
# --------------------------------------------------


def test_context_boundary_original_intent_unchanged():

    message = "Can I get 50% off?"

    intent = detect_intent(message)

    original = intent.model_dump(
        mode="json"
    )

    context = make_safety_context(
        message,
        "discount",
    )

    decision = evaluate_response_safety(
        message,
        knowledge_results=[
            make_safety_reference()
        ],
        intent_detection=intent,
        context_resolution=context,
    )

    assert decision.allow_generation is False

    assert decision.reason == (
        "unconfirmed_discount"
    )

    assert intent.model_dump(
        mode="json"
    ) == original

    assert context.original_message == message
