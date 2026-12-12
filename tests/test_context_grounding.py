
from uuid import uuid4

import pytest

from app.schemas.conversation_context import (
    ConversationContextResolution,
)
from app.services.context_grounding import (
    filter_subject_grounded_knowledge,
    has_resolved_subject_evidence,
    knowledge_matches_resolved_subject,
)
from app.services.knowledge_retrieval import (
    KnowledgeRetrievalResult,
)


# ==================================================
# TEST HELPERS
# ==================================================


def make_reference(
    organization_id=None,
    **overrides,
):

    values = {
        "entry_id": uuid4(),
        "organization_id": (
            organization_id or uuid4()
        ),
        "title": "Python Course Fees",
        "category": "fees",
        "content": "Python course fee is INR 15000.",
        "language": "en",
        "source": "Institute reference document",
        "score": 25,
        "matched_keywords": (
            "python",
            "course",
            "fee",
        ),
    }

    values.update(overrides)

    return KnowledgeRetrievalResult(**values)


def make_context(
    subject="Python",
    **overrides,
):

    values = {
        "original_message": "How long is it?",
        "retrieval_query": (
            f"{subject} course duration"
        ),
        "resolution_type": "subject_follow_up",
        "resolved_subject": subject,
        "previous_subject": subject,
        "requested_attribute": "duration",
        "subject_source": "conversation_history",
        "history_messages_used": 2,
        "requires_clarification": False,
    }

    values.update(overrides)

    return ConversationContextResolution(
        **values
    )


def make_ambiguous_context():

    return ConversationContextResolution(
        original_message="What about that one?",
        resolution_type="ambiguous",
        requested_attribute="unknown",
        history_messages_used=2,
        requires_clarification=True,
    )


def make_standalone_context():

    return ConversationContextResolution(
        original_message="Hello",
        retrieval_query="Hello",
        resolution_type="standalone",
    )


# ==================================================
# EXACT SUBJECT MATCHING
# ==================================================


@pytest.mark.parametrize(
    "subject,title,category,expected",
    [
        (
            "Python",
            "Python Course",
            "course",
            True,
        ),
        (
            "Python",
            "Python Course Fees",
            "fees",
            True,
        ),
        (
            "Python",
            "Python Course Duration",
            "course",
            True,
        ),
        (
            "Python",
            "Python Fee Structure",
            "fees",
            True,
        ),
        (
            "Python",
            "PYTHON COURSE FEES",
            "fees",
            True,
        ),
        (
            "Python",
            "  Python   Course  ",
            "course",
            True,
        ),
        (
            "Python",
            "Java Course",
            "course",
            False,
        ),
        (
            "Python",
            "Advanced Python Course",
            "course",
            False,
        ),
        (
            "Python",
            "Python Robotics Course",
            "course",
            False,
        ),
        (
            "Advanced Python",
            "Python Course",
            "course",
            False,
        ),
        (
            "Advanced Python",
            "Advanced Python Course",
            "course",
            True,
        ),
        (
            "Java",
            "JavaScript Course",
            "course",
            False,
        ),
        (
            "Java",
            "java course",
            "course",
            True,
        ),
        (
            "C",
            "C++ Course",
            "course",
            False,
        ),
        (
            "C++",
            "C++ Course",
            "course",
            True,
        ),
        (
            "C#",
            "C# Course",
            "course",
            True,
        ),
        (
            "C#",
            "C++ Course",
            "course",
            False,
        ),
        (
            "Data Analytics",
            "Data Science Course",
            "course",
            False,
        ),
        (
            "Data Analytics",
            "Data Analytics Course Fees",
            "fees",
            True,
        ),
        (
            "Online Marketing",
            "Online Marketing Course",
            "course",
            True,
        ),
    ],
)
def test_exact_subject_matching(
    subject,
    title,
    category,
    expected,
):

    reference = make_reference(
        title=title,
        category=category,
    )

    assert (
        knowledge_matches_resolved_subject(
            reference,
            subject,
        )
        is expected
    )


# ==================================================
# GENERIC TITLES AND UNSUPPORTED CATEGORIES
# ==================================================


@pytest.mark.parametrize(
    "title",
    [
        "General Fees",
        "Course Fees",
        "Available Courses",
        "Institute Fees",
        "Admission Fees",
        "Fee Structure",
        "",
        "   ",
    ],
)
def test_generic_titles_cannot_ground_subject(
    title,
):

    reference = make_reference(
        title=title,
    )

    assert not knowledge_matches_resolved_subject(
        reference,
        "Python",
    )


@pytest.mark.parametrize(
    "category",
    [
        "general",
        "policy",
        "faq",
        "contact",
        "unknown",
    ],
)
def test_unsupported_category_cannot_ground_subject(
    category,
):

    reference = make_reference(
        title="Python Course",
        category=category,
    )

    assert not knowledge_matches_resolved_subject(
        reference,
        "Python",
    )


# ==================================================
# SUBJECT FILTERING
# ==================================================


def test_filter_preserves_matching_reference_order():

    organization_id = uuid4()

    first = make_reference(
        organization_id,
        title="Python Course Fees",
    )

    unrelated = make_reference(
        organization_id,
        title="Java Course Fees",
    )

    second = make_reference(
        organization_id,
        title="Python Course Duration",
        category="course",
    )

    advanced = make_reference(
        organization_id,
        title="Advanced Python Course",
        category="course",
    )

    results = [
        first,
        unrelated,
        second,
        advanced,
    ]

    original_results = list(results)

    filtered = filter_subject_grounded_knowledge(
        results,
        make_context(),
    )

    assert isinstance(filtered, tuple)

    assert filtered == (
        first,
        second,
    )

    assert results == original_results


def test_filter_rejects_unrelated_references():

    organization_id = uuid4()

    references = [
        make_reference(
            organization_id,
            title="Java Course",
        ),
        make_reference(
            organization_id,
            title="Advanced Python Course",
        ),
    ]

    assert (
        filter_subject_grounded_knowledge(
            references,
            make_context(),
        )
        == ()
    )


def test_filter_accepts_empty_reference_collection():

    assert (
        filter_subject_grounded_knowledge(
            [],
            make_context(),
        )
        == ()
    )


def test_filter_accepts_tuple_collection():

    reference = make_reference()

    assert (
        filter_subject_grounded_knowledge(
            (reference,),
            make_context(),
        )
        == (reference,)
    )


def test_filter_does_not_use_content_as_subject_title():

    reference = make_reference(
        title="Java Course",
        category="course",
        content=(
            "Python course duration is three months."
        ),
    )

    assert (
        filter_subject_grounded_knowledge(
            [reference],
            make_context(),
        )
        == ()
    )


# ==================================================
# AMBIGUOUS AND STANDALONE CONTEXT
# ==================================================


def test_ambiguous_context_removes_all_references():

    reference = make_reference()

    assert (
        filter_subject_grounded_knowledge(
            [reference],
            make_ambiguous_context(),
        )
        == ()
    )


def test_unresolved_context_removes_all_references():

    context = ConversationContextResolution(
        original_message="How long is it?",
        resolution_type="unresolved",
        requested_attribute="duration",
        requires_clarification=True,
    )

    reference = make_reference()

    assert (
        filter_subject_grounded_knowledge(
            [reference],
            context,
        )
        == ()
    )


def test_standalone_context_preserves_references():

    organization_id = uuid4()

    references = [
        make_reference(
            organization_id,
            title="Python Course",
        ),
        make_reference(
            organization_id,
            title="General Institute Information",
            category="general",
        ),
    ]

    assert (
        filter_subject_grounded_knowledge(
            references,
            make_standalone_context(),
        )
        == tuple(references)
    )


# ==================================================
# ORGANIZATION ISOLATION
# ==================================================


@pytest.mark.parametrize(
    "context_factory",
    [
        make_context,
        make_ambiguous_context,
        make_standalone_context,
    ],
)
def test_mixed_organization_references_rejected(
    context_factory,
):

    first = make_reference(
        uuid4(),
    )

    second = make_reference(
        uuid4(),
        title="Java Course",
    )

    with pytest.raises(
        ValueError,
        match="mix organizations",
    ):

        filter_subject_grounded_knowledge(
            [first, second],
            context_factory(),
        )


def test_foreign_reference_rejected_before_filtering():

    first = make_reference(
        uuid4(),
        title="Python Course",
    )

    second = make_reference(
        uuid4(),
        title="Unrelated Course",
    )

    with pytest.raises(
        ValueError,
        match="mix organizations",
    ):

        filter_subject_grounded_knowledge(
            [first, second],
            make_context(),
        )


# ==================================================
# INVALID INPUT VALIDATION
# ==================================================


@pytest.mark.parametrize(
    "invalid_results",
    [
        None,
        "Python Course",
        b"Python Course",
        123,
        {},
        object(),
    ],
)
def test_invalid_reference_collection_rejected(
    invalid_results,
):

    with pytest.raises(ValueError):

        filter_subject_grounded_knowledge(
            invalid_results,
            make_context(),
        )


@pytest.mark.parametrize(
    "invalid_reference",
    [
        None,
        "Python Course",
        123,
        {},
        object(),
    ],
)
def test_invalid_reference_item_rejected(
    invalid_reference,
):

    with pytest.raises(ValueError):

        filter_subject_grounded_knowledge(
            [invalid_reference],
            make_context(),
        )


@pytest.mark.parametrize(
    "invalid_context",
    [
        None,
        "Python",
        {},
        123,
    ],
)
def test_invalid_context_rejected(
    invalid_context,
):

    with pytest.raises(ValueError):

        filter_subject_grounded_knowledge(
            [make_reference()],
            invalid_context,
        )


@pytest.mark.parametrize(
    "invalid_subject",
    [
        None,
        "",
        "   ",
        123,
        "X" * 201,
        "Python\x00Course",
    ],
)
def test_invalid_subject_rejected(
    invalid_subject,
):

    with pytest.raises(ValueError):

        knowledge_matches_resolved_subject(
            make_reference(),
            invalid_subject,
        )


@pytest.mark.parametrize(
    "invalid_reference",
    [
        None,
        {},
        "Python Course",
    ],
)
def test_invalid_direct_reference_rejected(
    invalid_reference,
):

    with pytest.raises(ValueError):

        knowledge_matches_resolved_subject(
            invalid_reference,
            "Python",
        )


# ==================================================
# RESOLVED SUBJECT EVIDENCE
# ==================================================


def test_has_resolved_subject_evidence_returns_true():

    reference = make_reference(
        title="Python Course Duration",
        category="course",
    )

    assert has_resolved_subject_evidence(
        [reference],
        make_context(),
    )


def test_has_resolved_subject_evidence_empty():

    assert not has_resolved_subject_evidence(
        [],
        make_context(),
    )


def test_has_resolved_subject_evidence_wrong_subject():

    reference = make_reference(
        title="Java Course",
    )

    assert not has_resolved_subject_evidence(
        [reference],
        make_context(),
    )


def test_has_resolved_subject_evidence_ambiguous():

    assert not has_resolved_subject_evidence(
        [make_reference()],
        make_ambiguous_context(),
    )


def test_has_resolved_subject_evidence_standalone():

    assert not has_resolved_subject_evidence(
        [make_reference()],
        make_standalone_context(),
    )


def test_has_resolved_subject_evidence_mixed_org():

    references = [
        make_reference(uuid4()),
        make_reference(uuid4()),
    ]

    with pytest.raises(
        ValueError,
        match="mix organizations",
    ):

        has_resolved_subject_evidence(
            references,
            make_context(),
        )


def test_subject_evidence_is_not_attribute_verification():

    # This test documents the current grounding
    # contract. A matching subject does not prove
    # that the requested attribute is supported.

    reference = make_reference(
        title="Python Course Fees",
        category="fees",
        content="Python course fee is INR 15000.",
    )

    context = make_context(
        requested_attribute="duration",
    )

    assert has_resolved_subject_evidence(
        [reference],
        context,
    )

    assert "duration" not in reference.content.lower()
