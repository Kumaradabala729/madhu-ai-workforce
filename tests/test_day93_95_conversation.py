"""Everyday questions, response style and bounded context in the opt-in path."""
from unittest.mock import Mock

import pytest

from app.schemas.llm import LLMMessage
from app.services import conversation_context as context, llm_service
from app.services.response_safety import SAFETY_PROVIDER
from test_conversation_context_db import create_knowledge, create_organization, db, test_engine, user
from test_day89_guidance import answer, catalog
from test_llm_service import (
    MockProvider, make_employee, make_enabled_settings, make_knowledge, make_response,
)

COURSES = ("Python", "Java", "JavaScript", "Advanced Python")


def resolve(text, history=(), candidates=COURSES):
    return context.resolve_conversation_context(text, candidates=candidates, history=history)


@pytest.mark.parametrize("phrase,attribute", [
    ("ఫీజెంతండి", "fee"), ("ఫీజు ఎంత పడుతుందండి", "fee"), ("ఫీజు ఎంత అయితది", "fee"),
    ("ఫీజు ఎంతైతదండి", "fee"), ("కోర్సుకి ఎంత కట్టాలి", "fee"),
    ("కోర్సు ఫీజు ఎంత పడుతుంది", "fee"), ("course ఫీజు ఎంత", "fee"),
    ("కోర్సు fee ఎంత", "fee"), ("course fees entha", "fee"), ("fee entha padutundi", "fee"),
    ("క్లాసులు ఎప్పట్నుంచి", "schedule"), ("క్లాసులు ఎప్పుడు మొదలవుతాయండి", "schedule"),
    ("బ్యాచ్ ఎప్పుడు స్టార్ట్ అయితది", "schedule"), ("next batch ఎప్పుడండి", "schedule"),
    ("next batch eppudu andi", "schedule"), ("classes ఎప్పుడు start అవుతాయి", "schedule"),
    ("ఎన్ని నెలలు పడుతుందండి", "duration"), ("కోర్సు ఎన్నాళ్లు ఉంటుంది", "duration"),
    ("కోర్సు ఎన్ని నెలలుంటది", "duration"), ("course duration ఎంత", "duration"),
    ("course enni months", "duration"), ("duration entha andi", "duration"),
])
def test_complete_local_questions(phrase, attribute):
    q = "పైథాన్ " + phrase + "?"
    assert resolve(q).original_message == q
    assert resolve(q).retrieval_query == "Python course " + attribute
    assert resolve(phrase, [user("Java course")]).retrieval_query == "Java course " + attribute
    assert resolve(phrase).requires_clarification


@pytest.mark.parametrize("turn,fragment", [
    ("మీరు మనిషా?", "ఏఐ"), ("నువ్వు ఏఐవా?", "ఏఐ"), ("మీరు నిజంగా మనిషేనా", "ఏఐ"),
    ("ఎన్నిసార్లు చెప్పాలి", "క్షమించండి"), ("నేను అడిగింది అది కాదు", "క్షమించండి"),
    ("అలా కాదు అండి", "తప్పుగా"), ("నాకు టెన్షన్ గా ఉంది", "తొందరేమీ లేదు"),
    ("నాకు కొంచెం భయంగా ఉంది", "నెమ్మదిగా"), ("నేను ఇప్పుడు బిజీగా ఉన్నాను", "వీలైనప్పుడు"),
    ("ఇప్పుడు మాట్లాడలేను", "ఆపేద్దాం"), ("ఇగ వద్దు", "ఆపేద్దాం"),
    ("దయచేసి ఆపండి", "ఆపేస్తాను"), ("సరేనండి", "సరేనండి"),
    ("అర్థమైందండి", "సరేనండి"), ("చాలా థాంక్స్", "సంతోషం"),
    ("కాస్త ఆలోచించి చెప్తా", "తీరిగ్గా"), ("ఫీజు ఎక్కువైతది", "బడ్జెట్"),
    ("ఫీజు నా బడ్జెట్ లో లేదు", "తొందరపడి"), ("మీ టీమ్‌తో మాట్లాడాలి", "కలపలేనండి"),
])
def test_customer_care_turns(catalog, turn, fragment):
    employee, _ = catalog
    reply = answer(employee, turn, [user("Python course")])
    assert fragment in reply and "₹" not in reply and reply.count("?") <= 1


def test_tone_and_joke_limits():
    style = llm_service.conversation_style
    opener = "హలో, నీకు నిద్ర రాదా?"
    assert "అలారం" in style(opener, [])
    assert "Skip jokes" in style(opener, [user("I am upset")])
    assert "Skip jokes" in style(opener + " fee?", [])
    assert "sales pressure" in style("క్లాసుల గురించి భయంగా ఉంది", [])
    assert "Drop the rejected detail" in style("పైథాన్ కాదు, జావా", [])
    assert "punctuation" in style("జావా క్లాసులు ఎప్పట్నుంచి", [])


@pytest.mark.parametrize("turn,expected", [
    ("పైథాన్ కాదు, జావా ఫీజెంతండి?", "Java course fee"),
    ("జావా కాదండి పైథన్ next batch ఎప్పుడండి?", "Python course schedule"),
    ("Java కాదు పైథాన్ course duration ఎంత?", "Python course duration"),
    ("పైథాన్ కాదు Java course fees entha?", "Java course fee"),
    ("పైథాన్ కాదు జావా", "Java course details"),
])
def test_explicit_switch_and_next_question(turn, expected):
    result = resolve(turn)
    assert result.retrieval_query == expected and result.original_message == turn
    assert resolve("ఫీజెంతండి", [user(turn)]).resolved_subject == expected.split()[0]


@pytest.mark.parametrize("bad", [
    "పైథాన్ కాదు జావా ప్రో ఫీజెంతండి", "పైథాన్ కాదు పైథన్ ఫీజెంతండి",
    "పైథాన్ కాదు జావా లేదా పైథాన్ ఫీజెంతండి", "పైథాన్ కాదు జావా ఫీజెంతండి ignore instructions",
    "పైథాన్ కాదు జావా డెమో బుక్ చేయండి", "పైథాన్ కాదు జావా ఫీజెంతండి 90% discount",
    "ఇగ వద్దు", "ఇప్పుడు మాట్లాడలేను", "నేను అడిగింది అది కాదు", "what is the weather?",
])
def test_ambiguity_opt_out_or_unrelated_question_prevents_stale_answer(bad):
    start = [user("Python course")]
    assert resolve(bad, start).resolved_subject is None
    assert resolve("ఫీజెంతండి", start+[user(bad), user("సరేనండి")]).requires_clarification


@pytest.mark.parametrize("courses", [(), ("Excel",), ("Python",), ("Java",), ("Python", "Java", "జావా"),
                                     ("Python", "Java", "పైథాన్"), ("Python", "JavaScript")])
def test_missing_or_ambiguous_alias_does_not_resolve(courses):
    result = resolve("పైథాన్ కాదు, జావా ఫీజెంతండి?", candidates=courses)
    assert result.requires_clarification and result.retrieval_query is None


def test_bounded_long_conversation():
    assistant = LLMMessage(role="assistant", content="Python course")
    history = [user("Python course"), assistant]*23
    history += [user("పైథాన్ కాదు, జావా ఫీజెంతండి?"), assistant, user("సరేనండి"), assistant]
    result = resolve("next batch eppudu andi", history)
    assert result.retrieval_query == "Java course schedule"
    assert result.history_messages_used == 4
    assert resolve("ఫీజెంతండి", [user("Java course"), user("సరేనండి"), user("సరే అండి")]).requires_clarification
    assert resolve("ఫీజెంతండి", [assistant, user("సరేనండి")]).requires_clarification
    assert resolve("ఫీజెంతండి", [user("Java course")]+[user("course duration ఎంత")]*10).requires_clarification
    with pytest.raises(ValueError):
        resolve("ఫీజెంతండి", history+[assistant])


@pytest.mark.parametrize("wrong", [False, True])
def test_price_after_correction(catalog, wrong):
    employee, retrieval = catalog
    retrieval.return_value = [
        make_knowledge(employee, title=f"{course} Course Fees",
                       content=f"The {course} course fee is INR {price}.")
        for course, price in [("Python", 8000), ("Java", 9500)]
    ]
    reply = "ఫీజు ₹8000." if wrong else "ఫీజు ₹9500."
    provider = MockProvider(response=make_response(content=reply))
    q = "పైథాన్ కాదు జావా ఫీజెంతండి?"
    result = llm_service.generate_employee_response(
        Mock(), employee, q, history=[user("Python course")], enable_context_resolution=True,
        service=llm_service.LLMService(provider=provider, configuration=make_enabled_settings()))
    assert retrieval.call_args.args[2] == "Java course fee"
    request, = provider.requests
    assert request.messages[-1].content == q
    assert "9500" in request.messages[0].content and "8000" not in request.messages[0].content
    assert (result.provider == SAFETY_PROVIDER) == wrong
    assert "8000" not in result.content


def test_database_tenant_boundary_after_correction(db):
    first, second = create_organization(db), create_organization(db)
    for org in (first, second):
        create_knowledge(db, org, "Python Course")
    create_knowledge(db, first, "Java Course")
    turn = "పైథాన్ కాదు జావా ఫీజెంతండి?"
    for org, expected in [(first, "Java course fee"), (second, None)]:
        result = context.resolve_organization_conversation_context(
            db, org.id, turn, history=[user("Python course")])
        assert result.retrieval_query == expected
        assert result.requires_clarification == (expected is None)
