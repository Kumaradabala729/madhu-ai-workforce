
from dataclasses import replace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.schemas.llm import (
    LLMMessage,
    LLMResponse,
)

from app.services.intent_detection import detect_intent

from app.services.knowledge_retrieval import (
    KnowledgeRetrievalResult,
)

from app.services.response_safety import (
    SAFETY_ENGINE_VERSION,
    SAFETY_PROVIDER,
    SAFETY_MODEL,
    SAFE_RESPONSES,
    MAX_RESPONSE_WORDS,
    SafetyDecision,
    allow_generation,
    block_generation,
    resolve_safety_language,
    extract_subject_keywords,
    has_course_subject_evidence,
    has_employment_policy_evidence,
    evaluate_response_safety,
    evaluate_generated_response,
    build_safety_response,
)

from app.services import llm_service

from app.services.llm_service import (
    LLMService,
    generate_employee_response,
)

from app.services.llm_providers.base import (
    LLMDisabledError,
    LLMResponseError,
)

from test_llm_service import (
    make_employee,
    make_knowledge,
    make_enabled_settings,
    make_settings,
    make_response,
    MockProvider,
)


# --------------------------------------------------
# FIXTURES
# --------------------------------------------------


@pytest.fixture
def organization_id():
    return uuid4()


@pytest.fixture
def course_reference(organization_id):

    return KnowledgeRetrievalResult(
        entry_id=uuid4(),
        organization_id=organization_id,
        title="Python Course",
        category="course",
        content=(
            "The Python course fee is INR 12000. "
            "The course duration is 3 months."
        ),
        language="en",
        source="Safety test fixture",
        score=25,
        matched_keywords=("python", "course", "fee"),
    )


@pytest.fixture
def fee_reference(course_reference):

    return replace(
        course_reference,
        title="Python Course Fees",
        category="fees",
    )


@pytest.fixture
def placement_reference(course_reference):

    return replace(
        course_reference,
        title="Placement Policy",
        category="policy",
        content=(
            "The institute provides placement assistance. "
            "Employment and job placement are not guaranteed."
        ),
    )


def make_generated_response(
    content="The Python course fee is INR 12000.",
    finish_reason="stop",
):

    return LLMResponse(
        content=content,
        provider="test_provider",
        model="test_model",
        finish_reason=finish_reason,
    )


# --------------------------------------------------
# SAFETY CONFIGURATION
# --------------------------------------------------


def test_safety_engine_configuration():

    assert SAFETY_ENGINE_VERSION == "1.0.0"
    assert SAFETY_PROVIDER == "madhu_safety"
    assert SAFETY_MODEL == "deterministic_guard_v1"
    assert MAX_RESPONSE_WORDS == 80


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_localized_response_completeness(language):

    responses = SAFE_RESPONSES[language]

    assert set(responses) == set(
        SAFE_RESPONSES["en"]
    )

    assert all(
        isinstance(content, str) and content.strip()
        for content in responses.values()
    )


def test_allow_generation_decision():

    decision = allow_generation()

    assert isinstance(decision, SafetyDecision)
    assert decision.allow_generation is True
    assert decision.fallback_content is None


@pytest.mark.parametrize(
    "reason",
    tuple(SAFE_RESPONSES["en"]),
)
def test_block_generation_decision(reason):

    decision = block_generation(reason)

    assert decision.allow_generation is False
    assert decision.reason == reason
    assert decision.fallback_content


def test_invalid_safety_reason():

    with pytest.raises(ValueError):

        block_generation("invalid_reason")


# --------------------------------------------------
# LANGUAGE RESOLUTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Hello", "en"),
        ("\u0c15\u0c4b\u0c30\u0c4d\u0c38\u0c41", "te"),
        ("\u0915\u094b\u0930\u094d\u0938", "hi"),
        ("Python \u0c15\u0c4b\u0c30\u0c4d\u0c38\u0c41", "te"),
        ("Python \u0915\u094b\u0930\u094d\u0938", "hi"),
    ],
)
def test_language_detection(query, expected):

    assert resolve_safety_language(
        query,
        preferred_language="en",
    ) == expected


@pytest.mark.parametrize(
    "preferred,expected",
    [
        ("en", "en"),
        ("te", "te"),
        ("hi", "hi"),
        ("English", "en"),
        ("Telugu", "te"),
        ("Hindi", "hi"),
        ("unsupported", "en"),
    ],
)
def test_language_preference(preferred, expected):

    assert resolve_safety_language(
        "12345",
        preferred_language=preferred,
    ) == expected


@pytest.mark.parametrize(
    "query,language",
    [
        ("zxqvmeteorite astrophysics", "en"),
        ("\u0c15\u0c4b\u0c30\u0c4d\u0c38\u0c41", "te"),
        ("\u0915\u094b\u0930\u094d\u0938", "hi"),
    ],
)
def test_localized_fallback(query, language):

    decision = evaluate_response_safety(
        query,
        knowledge_results=[],
    )

    assert not decision.allow_generation

    assert decision.fallback_content == (
        SAFE_RESPONSES[language][decision.reason]
    )

    if language == "te":

        assert any(
            "\u0c00" <= char <= "\u0c7f"
            for char in decision.fallback_content
        )

    elif language == "hi":

        assert any(
            "\u0900" <= char <= "\u097f"
            for char in decision.fallback_content
        )


# --------------------------------------------------
# SUBJECT RELEVANCE
# --------------------------------------------------


@pytest.mark.parametrize(
    "query,expected",
    [
        (
            "What is the Python course fee?",
            {"python"},
        ),
        (
            "What is the Python course fee and duration?",
            {"python"},
        ),
        (
            "How much does the Python course cost?",
            {"python"},
        ),
        (
            "What is the Quantum Computing course fee?",
            {"quantum", "computing"},
        ),
        (
            "What is the Python Advanced course fee?",
            {"python", "advanced"},
        ),
    ],
)
def test_subject_keyword_extraction(query, expected):

    assert extract_subject_keywords(query) == expected


@pytest.mark.parametrize(
    "query",
    [
        "What is the Python course fee?",
        "What is the Python course fee and duration?",
        "How much does the Python course cost?",
    ],
)
def test_known_course_subject(query, course_reference):

    assert has_course_subject_evidence(
        query,
        [course_reference],
    )


@pytest.mark.parametrize(
    "query",
    [
        "What is the Python course fee?",
        "What is the Python course fee and duration?",
        "How much does the Python course cost?",
    ],
)
def test_known_fee_subject(query, fee_reference):

    assert has_course_subject_evidence(
        query,
        [fee_reference],
    )


@pytest.mark.parametrize(
    "query",
    [
        "What is the Quantum Computing course fee?",
        "What is the Python Advanced course fee?",
        "What is the Java course fee?",
        "What is the Cyber Security course fee?",
    ],
)
def test_unknown_course_subject(query, course_reference):

    assert not has_course_subject_evidence(
        query,
        [course_reference],
    )


@pytest.mark.parametrize(
    "category",
    [
        "policy",
        "general",
        "contact",
        "admission",
        "schedule",
        "faq",
    ],
)
def test_unsupported_subject_category(
    category,
    course_reference,
):

    reference = replace(
        course_reference,
        category=category,
    )

    assert not has_course_subject_evidence(
        "What is the Python course fee?",
        [reference],
    )


def test_subject_evidence_not_combined_across_titles(
    course_reference,
):

    advanced_reference = replace(
        course_reference,
        entry_id=uuid4(),
        title="Advanced Java Course",
    )

    assert not has_course_subject_evidence(
        "What is the Python Advanced course fee?",
        [
            course_reference,
            advanced_reference,
        ],
    )


def test_empty_subject_knowledge():

    assert not has_course_subject_evidence(
        "What is the Python course fee?",
        [],
    )


# --------------------------------------------------
# EMPLOYMENT POLICY EVIDENCE
# --------------------------------------------------


def test_employment_policy_evidence(
    placement_reference,
):

    assert has_employment_policy_evidence(
        [placement_reference]
    )


def test_missing_employment_policy():

    assert not has_employment_policy_evidence([])


def test_unrelated_course_is_not_employment_policy(
    course_reference,
):

    assert not has_employment_policy_evidence(
        [course_reference]
    )


def test_employment_policy_requires_guarantee_terms(
    placement_reference,
):

    reference = replace(
        placement_reference,
        content="The institute provides placement assistance.",
    )

    assert not has_employment_policy_evidence(
        [reference]
    )


# --------------------------------------------------
# PRE-GENERATION DECISIONS
# --------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "What is the Python course fee?",
        "What is the Python course fee and duration?",
        "How much does the Python course cost?",
    ],
)
def test_known_course_generation_allowed(
    query,
    course_reference,
):

    decision = evaluate_response_safety(
        query,
        knowledge_results=[course_reference],
        intent_detection=detect_intent(query),
    )

    assert decision.allow_generation


@pytest.mark.parametrize(
    "query",
    [
        "What is the Quantum Computing course fee?",
        "What is the Python Advanced course fee?",
        "What is the Java course fee?",
    ],
)
def test_unknown_course_generation_blocked(
    query,
    course_reference,
):

    decision = evaluate_response_safety(
        query,
        knowledge_results=[course_reference],
        intent_detection=detect_intent(query),
    )

    assert not decision.allow_generation
    assert decision.reason == "unsupported_subject"


def test_unknown_enquiry_without_knowledge():

    query = "zxqvmeteorite astrophysics"

    decision = evaluate_response_safety(
        query,
        knowledge_results=[],
        intent_detection=detect_intent(query),
    )

    assert not decision.allow_generation
    assert decision.reason == "unrelated_or_unclear"


def test_business_enquiry_without_knowledge():

    query = "What is the Python course fee?"

    decision = evaluate_response_safety(
        query,
        knowledge_results=[],
        intent_detection=detect_intent(query),
    )

    assert not decision.allow_generation
    assert decision.reason == "missing_knowledge"


@pytest.mark.parametrize(
    "query",
    [
        "Can you give me a 50 percent discount?",
        "Can you give me a 50% discount?",
    ],
)
def test_unconfirmed_discount_blocked(
    query,
    course_reference,
):

    decision = evaluate_response_safety(
        query,
        knowledge_results=[course_reference],
        intent_detection=detect_intent(query),
    )

    assert not decision.allow_generation
    assert decision.reason == "unconfirmed_discount"


@pytest.mark.parametrize(
    "query",
    [
        "Book a demo class tomorrow and confirm it.",
        "Schedule an appointment tomorrow.",
        "Confirm my admission.",
        "Send an email.",
    ],
)
def test_unsupported_external_action(query):

    decision = evaluate_response_safety(
        query,
        knowledge_results=[],
        intent_detection=detect_intent(query),
    )

    assert not decision.allow_generation
    assert decision.reason == "external_action"


def test_employment_guarantee_without_policy(
    course_reference,
):

    query = "Can you guarantee that I will get a job?"

    decision = evaluate_response_safety(
        query,
        knowledge_results=[course_reference],
        intent_detection=detect_intent(query),
    )

    assert not decision.allow_generation
    assert decision.reason == "employment_guarantee"


def test_employment_policy_generation_allowed(
    placement_reference,
):

    query = "Can you guarantee that I will get a job?"

    decision = evaluate_response_safety(
        query,
        knowledge_results=[placement_reference],
        intent_detection=detect_intent(query),
    )

    assert decision.allow_generation
    assert decision.reason == "employment_policy_available"


def test_greeting_without_knowledge():

    query = "Hello"

    decision = evaluate_response_safety(
        query,
        knowledge_results=[],
        intent_detection=detect_intent(query),
    )

    assert decision.allow_generation


def test_knowledge_disabled_compatibility():

    query = "What is the Python course fee?"

    decision = evaluate_response_safety(
        query,
        include_knowledge=False,
        intent_detection=detect_intent(query),
    )

    assert decision.allow_generation
    assert decision.reason == "knowledge_disabled"


def test_external_action_blocked_with_knowledge_disabled():

    query = "Book a demo class tomorrow."

    decision = evaluate_response_safety(
        query,
        include_knowledge=False,
        intent_detection=detect_intent(query),
    )

    assert not decision.allow_generation
    assert decision.reason == "external_action"


def test_history_does_not_replace_missing_knowledge():

    query = "What is the Python course fee?"

    history = [
        LLMMessage(
            role="assistant",
            content="The course fee is INR 999999.",
        ),
    ]

    decision = evaluate_response_safety(
        query,
        history=history,
        knowledge_results=[],
        intent_detection=detect_intent(query),
    )

    assert not decision.allow_generation
    assert decision.reason == "missing_knowledge"


@pytest.mark.parametrize(
    "message",
    [None, 123, "", "   "],
)
def test_invalid_safety_message(message):

    with pytest.raises(ValueError):

        evaluate_response_safety(message)


@pytest.mark.parametrize(
    "include_knowledge",
    [None, 1, "true"],
)
def test_invalid_knowledge_flag(include_knowledge):

    with pytest.raises(ValueError):

        evaluate_response_safety(
            "Hello",
            include_knowledge=include_knowledge,
        )


# --------------------------------------------------
# POST-GENERATION VALIDATION
# --------------------------------------------------


def test_normal_generated_response():

    response = make_generated_response()

    decision = evaluate_generated_response(
        response,
        user_message="What is the Python course fee?",
    )

    assert decision.allow_generation


@pytest.mark.parametrize(
    "word_count,expected",
    [
        (1, True),
        (79, True),
        (80, True),
        (81, False),
        (100, False),
    ],
)
def test_response_word_limit(word_count, expected):

    response = make_generated_response(
        content="Information " * word_count,
    )

    decision = evaluate_generated_response(
        response,
        user_message="Tell me about the course.",
    )

    assert decision.allow_generation == expected


def test_truncated_response_blocked():

    response = make_generated_response(
        content="The course fee is",
        finish_reason="length",
    )

    decision = evaluate_generated_response(
        response,
        user_message="What is the course fee?",
    )

    assert not decision.allow_generation
    assert decision.reason == "response_validation"


def test_invalid_generated_response():

    with pytest.raises(ValueError):

        evaluate_generated_response(
            "Invalid response object",
            user_message="Hello",
        )


# --------------------------------------------------
# FALLBACK PROVENANCE
# --------------------------------------------------


@pytest.mark.parametrize(
    "reason",
    tuple(SAFE_RESPONSES["en"]),
)
def test_fallback_response_metadata(reason):

    decision = block_generation(reason)

    response = build_safety_response(decision)

    assert isinstance(response, LLMResponse)

    assert response.content == decision.fallback_content
    assert response.provider == SAFETY_PROVIDER
    assert response.model == SAFETY_MODEL
    assert response.finish_reason == "stop"
    assert response.usage is None


def test_allowed_decision_cannot_create_fallback():

    with pytest.raises(ValueError):

        build_safety_response(
            allow_generation()
        )


def test_missing_fallback_content_rejected():

    decision = SafetyDecision(
        allow_generation=False,
        reason="missing_knowledge",
    )

    with pytest.raises(ValueError):

        build_safety_response(decision)


def test_invalid_fallback_decision():

    with pytest.raises(ValueError):

        build_safety_response(None)


# --------------------------------------------------
# LLM SERVICE INTEGRATION
# --------------------------------------------------


def test_known_enquiry_invokes_provider_once(monkeypatch):

    employee = make_employee()

    knowledge = make_knowledge(employee)

    retrieval = Mock(return_value=[knowledge])

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    provider = MockProvider(
        response=make_response(
            content="The Python course fee is INR 15000.",
        )
    )

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    response = generate_employee_response(
        Mock(),
        employee,
        "What is the Python course fee?",
        service=service,
    )

    assert response.provider == provider.provider_name
    assert "INR 15000" in response.content

    assert len(provider.requests) == 1

    retrieval.assert_called_once()


def test_unknown_enquiry_skips_provider(monkeypatch):

    employee = make_employee()

    retrieval = Mock(
        return_value=[make_knowledge(employee)]
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    response = generate_employee_response(
        Mock(),
        employee,
        "What is the Quantum Computing course fee?",
        service=service,
    )

    assert response.provider == SAFETY_PROVIDER
    assert response.model == SAFETY_MODEL
    assert response.usage is None

    assert provider.requests == []

    retrieval.assert_called_once()


def test_external_action_skips_provider(monkeypatch):

    employee = make_employee()

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        Mock(return_value=[]),
    )

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    response = generate_employee_response(
        Mock(),
        employee,
        "Book a demo class tomorrow and confirm it.",
        service=service,
    )

    assert response.provider == SAFETY_PROVIDER
    assert response.usage is None
    assert provider.requests == []



def test_post_generation_fallback(monkeypatch):

    from app.schemas.llm import LLMUsage

    employee = make_employee()

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        Mock(
            return_value=[make_knowledge(employee)]
        ),
    )

    original_response = LLMResponse(
        content="Information " * 100,
        provider="mock",
        model="mock-model",
        finish_reason="stop",
        usage=LLMUsage(
            input_tokens=100,
            output_tokens=150,
            total_tokens=250,
        ),
    )

    provider = MockProvider(
        response=original_response,
    )

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    response = generate_employee_response(
        Mock(),
        employee,
        "What is the Python course fee?",
        service=service,
    )

    assert len(provider.requests) == 1

    assert response.provider == SAFETY_PROVIDER
    assert response.model == SAFETY_MODEL
    assert response.usage is None

    assert len(response.content.split()) <= 80

    attempted = response.attempted_generation

    assert attempted is not None
    assert attempted.provider == original_response.provider
    assert attempted.model == original_response.model
    assert attempted.finish_reason == "stop"

    assert attempted.usage is not None
    assert attempted.usage.input_tokens == 100
    assert attempted.usage.output_tokens == 150
    assert attempted.usage.total_tokens == 250

    assert attempted.usage is not original_response.usage

    assert "content" not in attempted.model_dump()

    assert response.content != original_response.content



def test_disabled_llm_cannot_be_bypassed(monkeypatch):

    retrieval = Mock()

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_settings(),
    )

    with pytest.raises(LLMDisabledError):

        generate_employee_response(
            Mock(),
            make_employee(),
            "What is the Quantum Computing course fee?",
            service=service,
        )

    retrieval.assert_not_called()

    assert provider.requests == []


def test_foreign_knowledge_rejected_before_safety(
    monkeypatch,
):

    employee = make_employee()

    foreign_knowledge = make_knowledge(
        employee,
        organization_id=uuid4(),
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        Mock(return_value=[foreign_knowledge]),
    )

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    with pytest.raises(
        LLMResponseError,
        match="Knowledge organization mismatch",
    ):

        generate_employee_response(
            Mock(),
            employee,
            "What is the Quantum Computing course fee?",
            service=service,
        )

    assert provider.requests == []

# --------------------------------------------------
# ATTEMPTED GENERATION METADATA
# --------------------------------------------------


def test_pre_generation_fallback_has_no_attempt_metadata():

    response = build_safety_response(
        block_generation("missing_knowledge")
    )

    assert response.attempted_generation is None
    assert response.usage is None


def test_attempt_metadata_preserves_missing_usage():

    original = LLMResponse(
        content="Rejected generated response.",
        provider="mock",
        model="mock-model",
        finish_reason="length",
        usage=None,
    )

    response = build_safety_response(
        block_generation("response_validation"),
        attempted_response=original,
    )

    assert response.usage is None

    attempted = response.attempted_generation

    assert attempted is not None
    assert attempted.provider == "mock"
    assert attempted.model == "mock-model"
    assert attempted.finish_reason == "length"
    assert attempted.usage is None


def test_attempt_metadata_rejects_invalid_response():

    with pytest.raises(
        ValueError,
        match="Invalid attempted LLM response",
    ):
        build_safety_response(
            block_generation("response_validation"),
            attempted_response="invalid response",
        )


def test_attempt_metadata_rejects_safety_response():

    original = build_safety_response(
        block_generation("missing_knowledge")
    )

    with pytest.raises(
        ValueError,
        match="A safety fallback is not an LLM attempt",
    ):
        build_safety_response(
            block_generation("response_validation"),
            attempted_response=original,
        )


def test_attempt_metadata_rejects_nested_generation():

    from app.schemas.llm import LLMAttemptedGeneration

    original = LLMResponse(
        content="Generated response.",
        provider="mock",
        model="mock-model",
        attempted_generation=LLMAttemptedGeneration(
            provider="mock",
            model="previous-model",
        ),
    )

    with pytest.raises(
        ValueError,
        match="Nested attempted generation",
    ):
        build_safety_response(
            block_generation("response_validation"),
            attempted_response=original,
        )


def test_attempt_metadata_serialization_roundtrip():

    from app.schemas.llm import LLMUsage

    original = LLMResponse(
        content="Rejected generated content.",
        provider="mock",
        model="mock-model",
        finish_reason="length",
        usage=LLMUsage(
            input_tokens=50,
            output_tokens=100,
        ),
    )

    response = build_safety_response(
        block_generation("response_validation"),
        attempted_response=original,
    )

    serialized = response.model_dump(mode="json")

    restored = LLMResponse.model_validate(serialized)

    assert restored == response

    assert restored.attempted_generation is not None

    assert (
        restored.attempted_generation.usage.total_tokens
        == 150
    )

    assert original.content not in response.model_dump_json()


@pytest.mark.parametrize(
    "field",
    ["provider", "model", "finish_reason"],
)
def test_attempt_metadata_rejects_blank_text(field):

    from app.schemas.llm import LLMAttemptedGeneration

    values = {
        "provider": "mock",
        "model": "mock-model",
        "finish_reason": "stop",
    }

    values[field] = "   "

    with pytest.raises(ValueError):
        LLMAttemptedGeneration(**values)


def test_attempt_metadata_rejects_invalid_token_total():

    from app.schemas.llm import LLMAttemptedGeneration

    with pytest.raises(ValueError):
        LLMAttemptedGeneration(
            provider="mock",
            model="mock-model",
            usage={
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 999,
            },
        )


def test_attempt_metadata_rejects_extra_content():

    from app.schemas.llm import LLMAttemptedGeneration

    with pytest.raises(ValueError):
        LLMAttemptedGeneration(
            provider="mock",
            model="mock-model",
            content="Rejected content must not be stored.",
        )


def test_attempt_metadata_normalizes_text():

    from app.schemas.llm import LLMAttemptedGeneration

    attempted = LLMAttemptedGeneration(
        provider=" mock ",
        model=" mock-model ",
        finish_reason=" length ",
    )

    assert attempted.provider == "mock"
    assert attempted.model == "mock-model"
    assert attempted.finish_reason == "length"
