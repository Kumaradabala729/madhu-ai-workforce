"""Exercise conversational replies with synthetic knowledge and no external calls."""
from unittest.mock import Mock

import pytest

from app.schemas.llm import LLMMessage
from app.services import conversation_context, llm_service
from app.services.response_safety import SAFETY_PROVIDER
from test_llm_service import (
    MockProvider, make_employee, make_enabled_settings, make_knowledge, make_response,
)


@pytest.mark.parametrize("question,subject,amount,other", [
    ("పైథాన్ కోర్సు ఫీజు ఎంత అండి?", "Python", "8000", "9500"),
    ("జావా కోర్సు ఫీజు ఎంత అండి?", "Java", "9500", "8000"),
    ("ఫీజు ఎంత అండి?", "Java", "9500", "8000"),
    ("कोर्स की फीस कितनी होगी?", "Java", "9500", "8000"),
])
@pytest.mark.parametrize("wrong_course_price", [False, True])
def test_fee_reply_uses_only_the_resolved_course(
    monkeypatch, question, subject, amount, other, wrong_course_price
):
    employee = make_employee()
    monkeypatch.setattr(conversation_context, "discover_organization_subjects",
                        Mock(return_value=("Python", "Java")))
    retrieval = Mock(return_value=[
        make_knowledge(employee, title=f"{name} Course Fees",
                       content=f"The {name} course fee is INR {price}.")
        for name, price in (("Python", "8000"), ("Java", "9500"))
    ])
    monkeypatch.setattr(llm_service, "retrieve_knowledge", retrieval)
    answer = f"ఫీజు ₹{other if wrong_course_price else amount}."
    provider = MockProvider(response=make_response(content=answer))
    result = llm_service.generate_employee_response(
        Mock(), employee, question,
        history=[LLMMessage(role="user", content="జావా తర్వాతి బ్యాచ్ ఎప్పుడండి?")],
        enable_context_resolution=True,
        service=llm_service.LLMService(provider=provider, configuration=make_enabled_settings()),
    )
    assert retrieval.call_args.args[2] == f"{subject} course fee"
    request, = provider.requests
    assert request.messages[-1].content == question
    assert amount in request.messages[0].content
    assert other not in request.messages[0].content
    assert (result.provider == SAFETY_PROVIDER) is wrong_course_price
    assert (result.content == answer) is not wrong_course_price
