"""Loopback, turn isolation and conservative action handling for the offline lab."""
from pathlib import Path
from http.client import HTTPConnection
import json
import runpy
import threading

import pytest

live = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/day88_live.py"))


@pytest.mark.parametrize("speech,expected", [
    ("పైథన్ ఫీజెంతండి?", (True, True, False)),
    ("PYTHON, fee!", (True, True, False)),
    ("జావా", (True, False, False)),
    ("పైథామ్ ఫీజు", (False, True, False)),
    ("వద్దు.", (False, False, True)),
    ("JavaScript coffee nonstop private 123", (False, False, False)),
])
def test_lab_cues_export_only_fixed_booleans(speech, expected):
    cues = live["lab_cues"](speech)
    assert cues == dict(zip(("courseCue", "feeCue", "stopCue"), expected))
    assert all(type(v) is bool for v in cues.values())


@pytest.mark.parametrize("text,clip", [
    ("ఒకేసారి అంత కట్టడం కష్టం అండి", "kavitha-empathy"),
    ("వాయిదాల్లో కట్టొచ్చా అండి?", "kavitha-empathy"),
    ("వాయిదాలో కట్టొచ్చా అండి", "kavitha-empathy"),
    ("మీతో ఒక్క నిమిషం మాట్లాడొచ్చా?", "kavitha-listen"),
    ("నాకు కోడింగ్ కొత్త అండి", "kavitha-mixed"),
])
def test_kavitha_only_handles_complete_reviewed_turns(text, clip):
    reply = live["kavitha_reply"]
    fallback = ("clarify", "te-clarify", "unknown")
    assert reply(text, "Python", *fallback)[1] == clip
    assert reply(text + " వద్దు", "Python", *fallback) == fallback
    if clip == "kavitha-empathy":
        assert reply(text, "Java", *fallback) == fallback
    for route in ("stop", "ack", "complaint", "human_escalation"):
        assert reply(text, "Python", route, None, "unknown") == (route, None, "unknown")


@pytest.mark.parametrize("text", [
    "Java", "next Java", "what about Java?", "మరి జావా?", "మరిజావా",
    "నెక్స్ట్ జావా", "జావాకి ఎంత అండి?", "జావా ఫీజు", "Java-కి ఎంత అండి?",
    "మరి జావా ఫీజు ఎంత?", "next Java course fee", "మరి Java కి ఫీజు ఎంతండీ?",
])
def test_java_followup_replaces_python_without_reusing_its_price(text):
    for previous in ("Python", "Java", live["PENDING_FEE"]):
        assert live["kavitha_reply"](text, previous, "python_fee", "te-fee-100", "Python") == (
            "fee_unavailable", "kavitha-repair", "Java")


@pytest.mark.parametrize("text", [
    "జావో", "జావ", "జావా కాదు", "JavaScript", "next", "జావా వద్దు", "Java or Python",
    "జావా ఫీజు రిఫండ్", "Java fee refund", "మరి రూబీ", "Java-కి వద్దు",
])
def test_short_java_followup_does_not_guess_or_override_protected_requests(text):
    reply = live["kavitha_reply"]
    fallback = ("clarify", "te-clarify", "unknown")
    assert reply(text, "Python", *fallback) == fallback
    assert reply("Java", "unknown", *fallback) == fallback
    for route in ("stop", "complaint", "human_escalation", "ack"):
        assert reply("next Java", "Python", route, None, "unknown") == (route, None, "unknown")


@pytest.mark.parametrize("text", ["ఒకేసారి అంత కట్టడం కష్టం అండి", "ఒక్కేసారి అంత కట్టడం కష్టమండి",
                                   "వాయిదాల్లో కట్టొచ్చా అండి?"])
def test_java_payment_concern_needs_prior_unavailable_reply_and_never_promises_terms(text):
    reply = live["kavitha_reply"]
    fallback = ("clarify", "te-clarify", "unknown")
    assert reply(text, "Java", *fallback, after_java_fee=True) == (
        "payment_concern", "kavitha-empathy", "unknown")
    assert reply(text, "Java", *fallback) == fallback
    assert reply(text, "unknown", *fallback, after_java_fee=True) == fallback
    for suffix in (" వద్దు", " refund", " Python"):
        assert reply(text + suffix, "Java", *fallback, after_java_fee=True) == fallback
    for route in ("stop", "ack", "human_escalation", "complaint"):
        assert reply(text, "Java", route, None, "unknown", after_java_fee=True)[0] == route


def test_kavitha_correction_requires_exact_question_and_prior_java():
    reply = live["kavitha_reply"]
    fee = ("python_fee", "te-fee-100", "Python")
    correction = "జావా కాదు పైథాన్ కోర్సు ఫీజు ఎంత అండి?"
    assert reply(correction, "Java", *fee)[1] == "kavitha-correction"
    assert reply("Python course fee", "Java", *fee)[1] == "kavitha-fee"
    assert reply("జావా ఫీజు ఎంత", "Python", "fee_unavailable", None, "Java")[1] == "kavitha-repair"
    for question in (correction, "పైతం కోర్సు ఫీజు ఎంత", "జావా లేదా పైథాన్", "రూబీ ఫీజు ఎంత"):
        assert reply(question, "Python", *fee) == ("clarify", "te-fees", "unknown")
    assert reply("ఫీజు ఎంత", "unknown", *fee)[0] == "clarify"


def test_kavitha_missing_or_changed_recording_fails_closed(tmp_path):
    load = live["kavitha_resources"]
    with pytest.raises(FileNotFoundError):
        load(tmp_path)
    (tmp_path / "sarvam2").mkdir()
    (tmp_path / "sarvam2/welcome-kavitha_te_conversation.wav").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Unverified"):
        load(tmp_path)


@pytest.fixture
def api(request):
    with live["LabServer"](("127.0.0.1", 0), live["Handler"]) as server:
        server.host = "127.0.0.1:" + str(server.server_port)
        server.nonce = "testonly"
        server.prefix = "/testonly/"
        server.files = {"clip/test": b"fixture", "clip/te-repeat-question": b"retry"}
        if getattr(request, "param", None) == "examples":
            server.files["clip/te-course-examples"] = b"examples"
        server.page = b"lab"
        calls = []
        def recognize(item):
            calls.append(item[1:])
            if item[-1] == 3:
                return {"failure": "memory_guard", "private": "never export"}
            if item[-1] == 4:
                return {"failure": "worker_timeout"}
            if item[-1] == 5:
                return {"failure": "private exception text"}
            if item[-1] == 6:
                return {"failure": "no_speech", "clip": "never-play"}
            if item[-1] in (7, 8):
                return {"turn": item[-1], "route": "clarify", "topic": "unknown",
                        "clip": "te-clarify", "metrics": {"clarification":
                            "request_unresolved" if item[-1] == 7 else "course_unresolved"}}
            return {"turn": item[-1], "clip": None}
        server.recognize = recognize
        thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        thread.start()
        def send(headers=None, path="/testonly/turn", method="POST"):
            fields = {"X-Lab": "testonly", "X-Turn": "2", "X-Topic": "unknown",
                      "Content-Type": "application/octet-stream", "X-Language": "te",
                      "Origin": "http://" + server.host}
            fields.update(headers or {})
            connection = HTTPConnection(server.host, timeout=3)
            try:
                connection.request(method, path, b"x"*8000 if method=="POST" else None, fields)
                result = connection.getresponse()
                return result.status, result.headers, result.read()
            finally:
                connection.close()
        try:
            yield send, calls
        finally:
            server.shutdown()
            thread.join(2)


@pytest.mark.parametrize("header,value,status", [
    ("X-Lab","wrong",403), ("Origin","https://example.org",403), ("Host","example.org",403),
    ("Content-Type","text/plain",403), ("X-Turn","0",400), ("X-Turn","-1",400),
    ("X-Topic","Other",400), ("X-Language","ta",400), ("Transfer-Encoding","chunked",403),
    ("Content-Length","256001",400), ("Content-Length","1",400), ("Content-Length","8001",400),
])
def test_rejected_before_inference(api,header,value,status):
    send, calls = api
    assert send({header:value})[0] == status
    assert not calls


def test_valid_turn_never_echoes_audio(api):
    send, calls = api
    code, headers, body = send()
    assert code==200 and headers["Cache-Control"]=="no-store"
    assert json.loads(body)=={"turn":2,"clip":None}
    assert calls==[("te","unknown",2)]


@pytest.mark.parametrize("language,topic,turn,expected", [
    ("te", "awaiting_fee_course", "7", "te-repeat-question"),
    ("te", "awaiting_fee_course", "8", "te-clarify"),
    ("te", "Python", "7", "te-clarify"),
    ("hi", "awaiting_fee_course", "7", "te-clarify"),
])
def test_repair_changes_only_the_failed_telugu_followup_clip(api, language, topic, turn, expected):
    status, _, raw = api[0]({"X-Language":language, "X-Topic":topic, "X-Turn":turn})
    body = json.loads(raw)
    assert status == 200 and body["clip"] == expected
    assert body["route"] == "clarify" and body["topic"] == "unknown"
    assert body["metrics"]["clarification"] == ("request_unresolved" if turn=="7" else "course_unresolved")


@pytest.mark.parametrize("api", ["examples"], indirect=True)
def test_repeat_course_examples_only_on_unresolved_telugu_fee_followup(api):
    for lang, topic, turn, clip in [
        ("te", "awaiting_fee_course", "8", "te-course-examples"),
        ("te", "awaiting_fee_course", "7", "te-repeat-question"),
        ("te", "unknown", "8", "te-clarify"),
        ("te", "Python", "8", "te-clarify"),
        ("hi", "awaiting_fee_course", "8", "te-clarify"),
    ]:
        code, _, raw = api[0]({"X-Language":lang, "X-Topic":topic, "X-Turn":turn})
        response = json.loads(raw)
        assert code == 200 and response["clip"] == clip
        assert response["route"] == "clarify" and response["topic"] == "unknown"


def test_course_examples_missing_or_tampered(tmp_path):
    path = tmp_path / "prompt.wav"
    assert live["load_course_prompt"](path) is None
    path.write_bytes(b"wrong clip")
    with pytest.raises(ValueError, match="Invalid course prompt"):
        live["load_course_prompt"](path)


def test_optional_retry_clip_never_accepts_modified_audio(tmp_path, monkeypatch):
    retry = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/day92_retry.py"))
    load = retry["load_reply"]
    monkeypatch.setitem(load.__globals__, "FOLDER", tmp_path)
    assert load() is None
    (tmp_path/(retry["KEY"]+".wav")).write_bytes(b"changed")
    (tmp_path/(retry["KEY"]+".json")).write_text("{}")
    with pytest.raises(ValueError, match="Invalid local retry clip"):
        load()


@pytest.mark.parametrize("path", ["/", "/testonly/../.env", "/testonly/clip/test/..", "/testonly/%2e%2e"])
def test_no_arbitrary_paths(api,path):
    assert api[0](path=path,method="GET")[0]==404


@pytest.mark.parametrize("text", ["yes", "okay", "అవును", "हाँ"])
def test_ack_has_no_action(text):
    assert live["route"](text,"unknown","te","Python")==("ack",None)


@pytest.mark.parametrize("topic", ["Java", "Data Analytics", "unknown"])
def test_no_cross_course_fee(topic):
    assert live["route"]("fee","fee_enquiry","te",topic)==("clarify","te-fees")


def test_stop_precedes_business_action():
    assert live["route"]("వద్దు","demo_request","te","Python")==("stop",None)


@pytest.mark.parametrize("question", [
    "పైథాన్ కోర్సు ఫీజు ఎంత అండి?", "పైథన్ కోర్సు ఫీజు ఎంత అండి",
    "పైథాన్ కోర్స్ ఫీస్ ఎంతండి?", "Python కోర్సుకు ఫీజు ఎంతండీ",
    "పైథాన్ ఫీజు ఎంత", "పైథాన్ కోర్సు ఫీజు ఎంత?",
    "పైథాన్ కోస్ ఫీస్ ఎంతండి", "పైథాన్ ఫిజు ఎంత", "Python fee-ju.",
    "పైథాన్ కి ఫీజు ఎంత?", "Python కి ఫీజు ఎంత?", "Python-కు ఫీజు ఎంత?",
])
def test_direct_telugu_fee_with_polite_endings(question):
    from app.services.intent_detection import detect_intent
    from app.services.conversation_context import resolve_conversation_context
    normalized = live["normalize_direct_fee"](question, "te")
    intent = detect_intent(normalized).primary_intent.intent
    context = resolve_conversation_context(normalized, history=[], candidates=live["TOPICS"][1:])
    assert context.resolved_subject == "Python"
    assert live["route"](normalized,intent,"te",context.resolved_subject) == (
        "python_fee", "te-fee-100")


@pytest.mark.parametrize("text", [
    "పైథాన్ కాదు జావా ఫీజు ఎంత", "పైథాంగ్ కోర్స్ ఫీస్ ఎంతండి",
    "Python, Java feeju", "Python fee-ju refund", "Python ఫిజు వద్దు",
    "Python కి Java ఫీజు ఎంత?", "Python- కి ఫీజు ఎంత?", "పైథమ్ కి ఫీజు ఎంత?",
    "Python కి ఫీజు రిఫండ్", "Java కి ఫీజు వద్దు",
    "పైథమ్ కోర్సు ఫిజు ఎంత", "ఫీజు కొంచెం తగ్గించగలరా", "ఫీజు ఎంత అండి",
    "పైథాన్ కోర్సు ఫీజు ఎంత అండి వద్దు", "పైథాన్ లేదా జావా ఫీజు ఎంత?"
])
def test_ambiguous_or_compound_speech_never_rewritten(text):
    assert live["normalize_direct_fee"](text, "te") == text


@pytest.mark.parametrize("text", ["జావా కోర్సు ఫీజు ఎంత అండి?", "Java, feeju.",
                                  "జావా కి ఫీజు ఎంత?", "Java కి ఫీజు ఎంత?", "జావా-కు ఫీజు ఎంత?"])
def test_other_course_does_not_get_python_fee(text):
    assert live["normalize_direct_fee"](text, "te") == "Java course fee"
    assert live["normalize_direct_fee"](text, "hi") == text


@pytest.mark.parametrize("text,course", [
    ("Python fee", "Python"), ("పైథన్ ఫీజు", "Python"),
    ("పైథాన్ కోర్సుకి ఫీజు ఎంత అవుతుంది?", "Python"),
    ("పైథాన్ ఫీజు చెప్పండి", "Python"), ("పైథాన్ ఫీజుఎంత", "Python"),
    ("జావాకి ఫీజు ఎంత చెప్పండి", "Java"),
    ("పైథాన్ ఫీ?", "Python"), ("PYTHON కోర్స్ fees అండి", "Python"),
    ("జావా ఫీజు", "Java"), ("Java course fee", "Java"),
])
def test_short_named_fee_takes_precedence_over_stale_history(text, course):
    for previous in ("unknown", "Java", "Python", live["PENDING_FEE"]):
        question = live["normalize_direct_fee"](text, "te", previous)
        assert question == course + " course fee"
        assert live["telugu_fee_recovery"](question, "te") is None
        action, clip = live["route"](question, "fee_enquiry", "te", course)
        result = live["kavitha_reply"](question, previous, action, clip, course)
        assert result[1] == ("kavitha-fee" if course == "Python" else "kavitha-repair")


@pytest.mark.parametrize("text", [
    "జేవా ఫీజు", "పైథామ్ ఫీజు", "Ruby fee", "పైథాన్ సీ", "పైఠొన్సీ",
    "Python fee వద్దు", "Java Python fee", "Python fee refund", "fee", "పైథాన్",
])
def test_short_question_cannot_guess_a_python_price(text):
    assert live["normalize_direct_fee"](text, "te", "Python") == text
    assert live["kavitha_reply"](text, "Python", "python_fee", "te-fee-100", "Python")[0] == "clarify"
    assert live["normalize_direct_fee"](text, "hi") == text


def test_contracted_telugu_fee_requires_unambiguous_course():
    normalize = live["normalize_direct_fee"]
    recovery = live["telugu_fee_recovery"]
    assert normalize("పైథాన్ ఫీజెంతండి?", "te") == "Python course fee"
    assert normalize("జావా కోర్సు ఫీజెంత?", "te", "Python") == "Java course fee"
    assert normalize("పైథాన్ ఫీజెంత వద్దు", "te") == "పైథాన్ ఫీజెంత వద్దు"
    assert recovery("అస్పష్టం ఫీజెంతండి?", "te") == ("clarify", "te-fees", "unknown")
    assert recovery("పైథాన్ కాదు జావా ఫీజెంత?", "te")[0] == "fee_unavailable"


@pytest.mark.parametrize("name", ["పైతాన్", "పైథాంగ్", "అస్పష్టం", "unknown"])
def test_unclear_fee_requires_course_instead_of_reusing_a_price(name):
    recovery = live["telugu_fee_recovery"]
    text = f"{name} కోర్సు ఫీజు ఎంత అండి?"
    assert recovery(text, "te") == ("clarify", "te-fees", "unknown")
    assert recovery(text, "hi") is None
    assert recovery(f"{name} కాదు జావా ఫీజు ఎంత?", "te") == (
        "fee_unavailable", "te-fee-unavailable", "Java")


@pytest.mark.parametrize("text", [
    "పైథాన్ కోర్సు ఫీజు ఎంత?", "జావా కాదు పైథాన్ ఫీజు ఎంత",
    "పైథాన్ లేదా జావా ఫీజు ఎంత", "జావా ఫీజు ఎంత వద్దు", "వద్దు",
])
def test_recovery_cannot_supply_a_price_or_rewrite_compounds(text):
    assert live["telugu_fee_recovery"](text, "te") is None


def test_stationary_noise_trim_keeps_middle_and_falls_back_on_single_sided_noise():
    noise = b"\x53\x00\xad\xff"
    speech = b"\x20\x03"*3000 + noise*3000 + b"\xe0\xfc"*3000
    trim = live["trim_detector_padding"]
    assert trim(noise*1500 + speech + noise*4500) == noise*160 + speech + noise*320
    assert trim(noise*1500 + speech) == noise*1500 + speech


def test_fresh_noisy_turn_preserves_speech_and_bounds_quiet_edges():
    noise = b"\x53\x00\xad\xff"
    speech = b"\x20\x03"*3000 + noise*3000 + b"\xe0\xfc"*3000
    trim = live["trim_detector_padding"]
    pcm = noise*1500 + speech + noise*4500
    assert trim(pcm, fresh_turn=True) == bytes(1280) + trim(pcm) + bytes(1280)
    for other in (noise*400 + speech + noise*4500, speech, pcm[:6000],
                  bytes(6000) + speech + bytes(18000), noise*1500 + speech):
        assert trim(other, fresh_turn=True) == trim(other)


@pytest.mark.parametrize("course,expected", [("పైథాన్", "Python"), ("జావా", "Java")])
def test_fee_variant_requires_known_name_and_whole_question(course, expected):
    text = f"{course} కోర్స్ ఫీజ్ ఎంత?"
    normalize = live["normalize_direct_fee"]
    assert normalize(text, "te") == expected + " course fee"
    assert normalize(text, "hi") == text
    assert normalize(text + " వద్దు", "te") == text + " వద్దు"
    unclear = "పైతాన్ కోర్స్ ఫీజ్ ఎంత?"
    assert normalize(unclear, "te", "Python") == unclear
    assert live["telugu_fee_recovery"](unclear, "te") == ("clarify", "te-fees", "unknown")


@pytest.mark.parametrize("answer,course", [
    ("పైథాన్ కోర్సు", "Python"), ("Python", "Python"),
    ("జావా", "Java"), ("Java course అండి", "Java")
])
def test_short_course_answer_only_after_fee_prompt(answer,course):
    normalize = live["normalize_direct_fee"]
    assert normalize(answer,"te") == answer
    assert normalize(answer,"te","Python") == answer
    assert normalize(answer,"te",live["PENDING_FEE"]) == course+" course fee"


@pytest.mark.parametrize("text",["పైక్ హంద్","జయవా కోర్సు","పైథాన్ కాదు జావా","వద్దు","Java Python"])
def test_unknown_or_compound_reply_does_not_supply_price(text):
    assert live["normalize_direct_fee"](text,"te",live["PENDING_FEE"]) == text


@pytest.mark.parametrize("text,subject", [
    ("జావా కోర్సు ఫీజు ఎంత అండి?", "Java"),
    ("పైథాన్ కాదు జావా ఫీజు ఎంత", "Java"),
    ("Data Analytics ఫీజు ఎంత", "Data Analytics"),
])
def test_named_course_without_price_offers_help(text, subject):
    normalized = live["normalize_direct_fee"](text, "te")
    assert live["route"](normalized, "fee_enquiry", "te", subject) == (
        "fee_unavailable", "te-fee-unavailable")


def test_unavailable_reply_rejects_altered_audio(tmp_path, monkeypatch):
    import hashlib
    script = Path(__file__).resolve().parents[1] / "scripts/day88_live_reply.py"
    module = runpy.run_path(str(script))
    load = module["load_reply"]
    monkeypatch.setitem(load.__globals__, "FOLDER", tmp_path)
    base = tmp_path / module["KEY"]
    base.with_suffix(".json").write_text(json.dumps(
        {"text":module["TEXT"], "sha256":hashlib.sha256(b"fixture").hexdigest()}))
    base.with_suffix(".wav").write_bytes(b"fixture")
    assert load() == b"fixture"
    base.with_suffix(".wav").write_bytes(b"changed")
    with pytest.raises(ValueError):
        load()


def test_trim_preserves_low_voice_and_internal_pauses():
    quiet = b"\0\0"
    voiced = b"\x21\0"*2200 + quiet*6000 + b"\xdf\xff"*2400
    pcm = quiet*3000 + voiced + quiet*9000
    assert live["trim_detector_padding"](pcm) == quiet*160 + voiced + quiet*320


def test_trim_never_crosses_detector_margins_or_minimum():
    quiet = b"\0\0"
    original = quiet*4000
    assert live["trim_detector_padding"](original) == original
    speech = b"\x50\0"*5000
    pcm = quiet*5000 + speech + quiet*11000
    assert live["trim_detector_padding"](pcm) == quiet*1640 + speech + quiet*1720
    assert live["trim_detector_padding"](speech) == speech


def test_clarification_categories_are_bounded():
    reason = live["clarification_reason"]
    assert reason("fee_enquiry","unknown") == "course_unresolved"
    assert reason("fee_enquiry","Java") == "fee_unavailable"
    assert reason("sensitive text","unknown") == "request_unresolved"
    assert reason("sensitive text","Python") == "request_unsupported"


@pytest.mark.parametrize("turn,status,reason", [
    ("3",503,"memory_guard"), ("4",504,"worker_timeout"), ("5",503,"worker_error"),
    ("6",422,"no_speech")
])
def test_safe_failure_response(api,turn,status,reason):
    code, headers, body = api[0]({"X-Turn":turn})
    assert code == status and headers["Cache-Control"] == "no-store"
    assert json.loads(body) == {"failure":reason}


def test_memory_guard_stops_worker(monkeypatch):
    messages = []
    class Pipe:
        def send(self, value):
            messages.append(value)
        def close(self):
            messages.append("closed")
    def guard(pipe):
        raise SystemExit("Memory guard")
    monkeypatch.setitem(live["worker"].__globals__, "recognize_turns", guard)
    live["worker"](Pipe())
    assert messages == [{"failure":"memory_guard"}, "closed"]


def test_no_speech_preserves_worker_for_next_turn():
    from types import SimpleNamespace
    recognizer = live["Recognizer"]()
    child = SimpleNamespace(is_alive=lambda: True)
    replies = iter([{"failure": "no_speech"}, {"turn": 2, "route": "clarify"}])
    recognizer.child = child
    recognizer.pipe = SimpleNamespace(send=lambda _: None, poll=lambda _: True,
                                      recv=lambda: next(replies))
    assert recognizer((b"", "te", "unknown", 1)) == {"failure": "no_speech"}
    assert recognizer.child is child
    assert recognizer((b"", "te", "unknown", 2)) == {"turn": 2, "route": "clarify"}


def test_idle_release_preserves_active_recognizer(monkeypatch):
    from types import SimpleNamespace
    clock = SimpleNamespace(monotonic=lambda: 100)
    monkeypatch.setitem(live["Recognizer"].__init__.__globals__, "time", clock)
    recognizer = live["Recognizer"]()
    closed = []
    recognizer.pipe = SimpleNamespace(close=lambda: closed.append("pipe"))
    recognizer.child = SimpleNamespace(join=lambda timeout: closed.append("joined"),
                                       is_alive=lambda: False)
    clock.monotonic = lambda: 189.99
    recognizer.release_idle()
    assert not closed
    clock.monotonic = lambda: 190
    recognizer.release_idle()
    recognizer.release_idle()
    assert closed == ["pipe", "joined"]
    assert recognizer.child is None
