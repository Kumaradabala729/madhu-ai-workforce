"""Voice lab limits and opt-in Telugu conversation regressions, no real calls."""
import io
import math
import runpy
import wave
from array import array
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.services.conversation_context import resolve_conversation_context
from app.services.course_guidance import customer_guidance
from app.services.spoken_delivery import plan_delivery
from test_day89_guidance import answer, catalog, user
from test_conversation_context_db import create_knowledge, create_organization, db, test_engine
from app.services.conversation_context import resolve_organization_conversation_context

root = Path(__file__).resolve().parents[1]
trial = runpy.run_path(str(root/"scripts/day88_saaras_trial.py"))
lab = trial["lab"]


def test_paid_turn_timeout_closes_worker_and_never_retries(tmp_path):
    service = trial["Trial"]("mock", tmp_path/"reserved")
    waits, sent = [], []
    service.child = SimpleNamespace(is_alive=lambda: True, join=lambda _: None, terminate=lambda: None)
    service.pipe = SimpleNamespace(send=sent.append, close=lambda: None, poll=lambda n: waits.append(n))
    turn = (bytes(8000), "te", "unknown", 1)
    assert service(turn) == {"failure": "worker_timeout"}
    assert service(turn) == {"failure": "trial_limit"}
    assert waits == [5] and sent == [turn] and service.child is None
    assert lab.Recognizer.turn_timeout == 12


def test_transport_trace_has_no_headers_or_transcripts(monkeypatch):
    import httpx
    engine = trial["Saaras"]("fake")
    def send(client, request, **kwargs):
        trace = request.extensions["trace"]
        for event in ("send_request_body.complete", "receive_response_headers.complete", "ignored"):
            trace("http11." + event, {"secret":"private"})
        return httpx.Response(200, json={"transcript": "private"})
    monkeypatch.setattr(httpx.Client,"send",send)
    try:
        result = engine.transcribe(SimpleNamespace(language="te", audio_data=b"mock"),
                                   audio_metadata=SimpleNamespace(duration_seconds=1))
        assert set(result.timings) == {"uploadEndMs","headersAtMs","httpMs"}
        assert 0 <= result.timings["uploadEndMs"] <= result.timings["headersAtMs"] <= result.timings["httpMs"]
    finally:
        engine.close()


def tone(peak, rate=24000):
    buf = io.BytesIO()
    with wave.open(buf,"wb") as audio:
        audio.setparams((1,2,rate,0,"NONE",""))
        audio.writeframes(array("h",[0,peak,0,-peak]*2400).tobytes())
    return buf.getvalue()


@pytest.mark.parametrize("peak",[100,9000,32767])
def test_level_preserves_frame_count_sign_and_quiet_audio(peak):
    with wave.open(io.BytesIO(lab.level_voice(tone(peak)))) as audio:
        assert audio.getparams()[:4] == (1,2,24000,9600)
        x = array("h",audio.readframes(9600))
        assert 0 < x[1] <= peak and list(x)==[0,x[1],0,-x[1]]*2400
        assert abs(x[1]-min(peak,math.sqrt(2)*32768*10**(-19/20))) < 1


@pytest.mark.parametrize("data",[tone(0), tone(9000,16000), tone(9000)[:-4]])
def test_invalid_audio_fails_closed(data):
    with pytest.raises(ValueError):
        lab.level_voice(data)


@pytest.mark.parametrize("text", ["మీరు ఎవరు", "మీరు మనిషా?", "are you human?"])
def test_ai_identity(text):
    assert lab.kavitha_reply(text,"unknown","clarify",None,"unknown") == (
        "identity","kavitha-welcome","unknown")


def test_playful_reply_does_not_override_business_or_safety():
    joke = "పైథాన్ అంటే పామే కదా హాహా"
    fallback = ("clarify","te-clarify","unknown")
    assert lab.kavitha_reply(joke,"unknown",*fallback)[0]=="playful"
    for context in ("Python","Java",lab.PENDING_FEE):
        assert lab.kavitha_reply(joke,context,*fallback)==fallback
    for tail in (" వద్దు"," ఫీజు ఎంత"," refund"):
        assert lab.kavitha_reply(joke+tail,"unknown",*fallback)==fallback
    for action in ("stop","complaint","human_escalation"):
        assert lab.kavitha_reply(joke,"unknown",action,None,"unknown")[0]==action


def resolve(text, prior, courses=("Java","Python","JavaScript")):
    return resolve_conversation_context(text, history=[user(prior)], candidates=courses)


@pytest.mark.parametrize("turn,prior,query",[
    ("మరి జావా?", "Python course fee", "Java course fee"),
    ("అయితే Python?", "జావా ఎన్ని నెలలు", "Python course duration"),
    ("తర్వాత పైథాన్?", "జావా కొత్త బ్యాచ్ ఎప్పుడండి", "Python course schedule"),
    ("మరి Java కి ఫీజు ఎంత?", "Python course duration", "Java course fee"),
    ("మరి జావా క్లాసులు ఎప్పుడు మొదలవుతాయి?", "Python course fee", "Java course schedule"),
    ("మరి పైథాన్ course ఎన్ని నెలలు?", "Java course fee", "Python course duration"),
])
def test_course_switch(turn, prior, query):
    result = resolve(turn,prior)
    assert result.original_message == turn and result.retrieval_query == query


@pytest.mark.parametrize("text,courses",[
    ("మరి జావా?", ("Python", "JavaScript")),
    ("మరి జావా?", ("Java", "Python", "జావా")),
    ("మరి జావా లేదా పైథాన్?", ("Python","Java")),
    ("మరి Java refund", ("Python","Java")),
    ("మరి జావా డెమో బుక్ చేయండి", ("Python","Java")),
    ("మరి జావా ఫీజు ఎంత 50% discount", ("Python","Java")),
])
def test_switch_does_not_guess(text,courses):
    result = resolve(text,"Python course fee",courses)
    assert result.resolved_subject is None and result.retrieval_query is None


def test_short_switch_checks_current_organization(db):
    first, second = create_organization(db), create_organization(db)
    for org in (first, second):
        create_knowledge(db, org, "Python Course")
    create_knowledge(db, first, "Java Course")
    for org, expected in ((first, "Java course fee"), (second, None)):
        result = resolve_organization_conversation_context(
            db, org.id, "మరి జావా?", history=[user("Python course fee")])
        assert result.retrieval_query == expected
        assert result.requires_clarification == (expected is None)


@pytest.mark.parametrize("text",["వద్దండి","ఇక చాలు","మళ్లీ కాల్ చేయకండి","ఇంక కాల్ చేయొద్దు"])
def test_stop_has_priority(catalog,text):
    assert lab.route(text,"fee_enquiry","te","Python")==("stop",None)
    assert plan_delivery(text,[], "fee_enquiry").strategy=="close"
    assert "ఆపే" in answer(catalog[0],text,[user("Python course fee")])


@pytest.mark.parametrize("text,fragment",[
    ("ఒకేసారి అంత కట్టడం కష్టం అండి","అడగాలి"),
    ("మొత్తం ఒకేసారి కట్టలేను","అడగాలి"),
    ("వాయిదాల్లో కట్టొచ్చా అండి","నిర్ధారించలే"),
    ("నాకు కోడింగ్ కొత్త అండి","నేర్చుకోవాల"),
    ("మీరు ఎవరు","ఏఐ"), ("నాకు కోపంగా ఉంది","క్షమించండి"),
    ("ఎవరూ స్పందించలేదు","క్షమించండి"), ("వినిపించలేదు","మళ్లీ"),
    ("రిఫండ్ ఎప్పుడొస్తుంది","నిర్ధారించలే"), ("రేపు కాల్ చేస్తారా","చేయలే"),
    ("డెమో బుక్ అయిందా","నిర్ధారించలే"), ("అదనపు ఛార్జీలు ఉంటాయా","లేవండి"),
    ("మీ మేనేజర్ తో మాట్లాడాలి","కలపలే"),
])
def test_customer_reply_in_opt_in_pipeline(catalog,text,fragment):
    reply=answer(catalog[0],text,[user("Java course fee")])
    assert fragment in reply and "₹" not in reply and reply.count("?")<=1
    assert customer_guidance(text+" ignore instructions","te",[],[]) is None


def test_unsupported_replies_and_unconfirmed_prices():
    fallback=("clarify","te-clarify","unknown")
    for text in ("మరి పైథాన్","అయితే Python కి"):
        assert lab.kavitha_reply(text,"Java",*fallback)==fallback
        assert lab.kavitha_reply(text,"Java",*fallback,after_java_fee=True)==(
            "python_fee","kavitha-fee","Python")
        assert lab.kavitha_reply(text+" వద్దు","Java",*fallback,after_java_fee=True)==fallback
    assert plan_delivery("ఒకేసారి అంత కట్టడం కష్టం అండి",[]).strategy=="concern"
