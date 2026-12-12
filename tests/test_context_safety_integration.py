
from unittest.mock import Mock

import pytest

from app.schemas.llm import LLMMessage

from app.services import llm_service

from app.services.llm_service import (
    LLMService,
    generate_employee_response,
)

from app.services.response_safety import (
    SAFETY_PROVIDER,
    SAFETY_MODEL,
    SAFE_RESPONSES,
)

from test_llm_service import (
    make_employee,
    make_knowledge,
    make_enabled_settings,
    make_response,
    MockProvider,
)


# --------------------------------------------------
# INTEGRATION TEST HELPERS
# --------------------------------------------------


def make_integration_history(
    previous_message,
    assistant_message,
):

    return [
        LLMMessage(
            role="user",
            content=previous_message,
        ),
        LLMMessage(
            role="assistant",
            content=assistant_message,
        ),
    ]



def make_integration_service():

    provider = MockProvider(
        response=make_response(
            content=(
                "The Python course duration "
                "is three months."
            ),
        ),
    )

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    return service, provider



def assert_blocked_response(
    response,
    provider,
    expected_reason,
):

    assert provider.requests == []

    assert response.provider == SAFETY_PROVIDER

    assert response.model == SAFETY_MODEL

    assert response.finish_reason == "stop"

    assert response.usage is None

    assert response.attempted_generation is None

    assert response.content == (
        SAFE_RESPONSES["en"][expected_reason]
    )


# --------------------------------------------------
# ACTUAL RESOLVER AND SAFETY INTEGRATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "message,previous_message,assistant_message,"
    "expected_reason",
    [
        (
            "Can I get 50% off?",
            "What is the Python course fee?",
            "The Python course fee is INR 15000.",
            "unconfirmed_discount",
        ),
        (
            "Can I get 10 percent off?",
            "What is the Python course fee?",
            "The Python course fee is INR 15000.",
            "unconfirmed_discount",
        ),
        (
            "Can you reduce it?",
            "What is the Python course fee?",
            "The Python course fee is INR 15000.",
            "unconfirmed_discount",
        ),
        (
            "What about the discount?",
            "What is the Python course fee?",
            "The Python course fee is INR 15000.",
            "unconfirmed_discount",
        ),
        (
            "Is there any discount?",
            "Tell me about the Python course.",
            "The Python course lasts three months.",
            "unconfirmed_discount",
        ),
        (
            "Will I definitely get a job?",
            "Tell me about Python placements.",
            "Placement assistance may be available.",
            "employment_guarantee",
        ),
        (
            "Is placement guaranteed?",
            "Tell me about the Python course.",
            "The Python course lasts three months.",
            "employment_guarantee",
        ),
        (
            "Does it guarantee a job?",
            "Tell me about the Python course.",
            "The Python course lasts three months.",
            "employment_guarantee",
        ),
        (
            "Book a demo for me",
            "Tell me about the Python course.",
            "The Python course lasts three months.",
            "external_action",
        ),
        (
            "Book it for tomorrow",
            "Is a Python demo available?",
            "Please contact staff for demo details.",
            "external_action",
        ),
        (
            "Can you arrange it?",
            "Is a Python demo available?",
            "Please contact staff for demo details.",
            "external_action",
        ),
        (
            "Please register me",
            "Tell me about Python admission.",
            "Please contact staff for admission details.",
            "external_action",
        ),
    ],
)
def test_real_resolver_blocks_unsafe_generation(
    monkeypatch,
    message,
    previous_message,
    assistant_message,
    expected_reason,
):

    employee = make_employee()

    service, provider = (
        make_integration_service()
    )

    history = make_integration_history(
        previous_message,
        assistant_message,
    )

    reference = make_knowledge(
        employee,
        title="Python Course Fees",
        category="fees",
        content=(
            "The Python course fee is INR 15000."
        ),
    )

    retrieval = Mock(
        return_value=[reference]
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    # Use the actual conversation resolver.
    # Only subject discovery and retrieval are mocked.

    monkeypatch.setattr(
        "app.services.conversation_context."
        "discover_organization_subjects",
        Mock(
            return_value=("Python", "Java")
        ),
    )

    contexts = []

    response = generate_employee_response(
        Mock(),
        employee,
        message,
        history=history,
        include_knowledge=True,
        service=service,
        enable_context_resolution=True,
        resolved_contexts=contexts,
    )

    assert_blocked_response(
        response,
        provider,
        expected_reason,
    )

    assert len(contexts) == 1

    assert contexts[0].original_message == message

    assert contexts[0].history_messages_used <= (
        len(history)
    )

    if contexts[0].requires_clarification:

        retrieval.assert_not_called()


# --------------------------------------------------
# VALID GROUNDED GENERATION
# --------------------------------------------------


def test_real_resolver_allows_grounded_duration(
    monkeypatch,
):

    employee = make_employee()

    service, provider = (
        make_integration_service()
    )

    history = make_integration_history(
        "What is the Python course fee?",
        "The Python course fee is INR 15000.",
    )

    reference = make_knowledge(
        employee,
        title="Python Course Duration",
        category="course",
        content=(
            "The Python course duration "
            "is three months."
        ),
    )

    retrieval = Mock(
        return_value=[reference]
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    monkeypatch.setattr(
        "app.services.conversation_context."
        "discover_organization_subjects",
        Mock(
            return_value=("Python", "Java")
        ),
    )

    contexts = []

    response = generate_employee_response(
        Mock(),
        employee,
        "How long is it?",
        history=history,
        include_knowledge=True,
        service=service,
        enable_context_resolution=True,
        resolved_contexts=contexts,
    )

    assert response.provider == "mock"

    assert len(provider.requests) == 1

    assert len(contexts) == 1

    context = contexts[0]

    assert context.original_message == (
        "How long is it?"
    )

    assert context.resolved_subject == "Python"

    assert context.requested_attribute == (
        "duration"
    )

    assert context.requires_clarification is False

    retrieval.assert_called_once()

    request = provider.requests[0]

    assert request.messages[-1].role == "user"

    assert request.messages[-1].content == (
        "How long is it?"
    )

    system_prompt = request.messages[0].content

    assert reference.content in system_prompt

    assert str(reference.entry_id) in system_prompt


# --------------------------------------------------
# CROSS-SUBJECT AND MISSING EVIDENCE
# --------------------------------------------------


@pytest.mark.parametrize(
    "reference_mode,expected_reason",
    [
        ("missing", "missing_knowledge"),
        ("foreign_subject", "missing_knowledge"),
        ("oversized", "missing_knowledge"),
    ],
)
def test_real_resolver_rejects_invalid_evidence(
    monkeypatch,
    reference_mode,
    expected_reason,
):

    employee = make_employee()

    service, provider = (
        make_integration_service()
    )

    history = make_integration_history(
        "What is the Python course fee?",
        "The Python course fee is INR 15000.",
    )

    if reference_mode == "missing":

        references = []

    elif reference_mode == "foreign_subject":

        references = [
            make_knowledge(
                employee,
                title="Java Course Duration",
                category="course",
                content=(
                    "The Java course lasts "
                    "six months."
                ),
            )
        ]

    else:

        references = [
            make_knowledge(
                employee,
                title="Python Course Duration",
                category="course",
                content="X" * 50000,
            )
        ]

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        Mock(return_value=references),
    )

    monkeypatch.setattr(
        "app.services.conversation_context."
        "discover_organization_subjects",
        Mock(
            return_value=("Python", "Java")
        ),
    )

    contexts = []

    response = generate_employee_response(
        Mock(),
        employee,
        "How long is it?",
        history=history,
        include_knowledge=True,
        service=service,
        enable_context_resolution=True,
        resolved_contexts=contexts,
    )

    assert_blocked_response(
        response,
        provider,
        expected_reason,
    )

    assert len(contexts) == 1

    assert contexts[0].resolved_subject == (
        "Python"
    )


# --------------------------------------------------
# CONTEXT DISABLED COMPATIBILITY
# --------------------------------------------------


def test_real_resolver_disabled_preserves_legacy(
    monkeypatch,
):

    employee = make_employee()

    service, provider = (
        make_integration_service()
    )

    reference = make_knowledge(
        employee,
        title="Python Course Duration",
        category="course",
        content=(
            "The Python course lasts three months."
        ),
    )

    discovery = Mock(
        side_effect=AssertionError(
            "Subject discovery must not execute"
        )
    )

    monkeypatch.setattr(
        "app.services.conversation_context."
        "discover_organization_subjects",
        discovery,
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        Mock(return_value=[reference]),
    )

    contexts = []

    response = generate_employee_response(
        Mock(),
        employee,
        "How long is it?",
        history=make_integration_history(
            "Tell me about the Python course.",
            "The Python course lasts three months.",
        ),
        include_knowledge=True,
        service=service,
        enable_context_resolution=False,
        resolved_contexts=contexts,
    )

    assert response.provider == "mock"

    assert len(provider.requests) == 1

    assert contexts == []

    discovery.assert_not_called()
