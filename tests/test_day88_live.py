"""Loopback, turn isolation and conservative action handling for the offline lab."""
from pathlib import Path
from http.client import HTTPConnection
import json
import runpy
import threading

import pytest

live = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/day88_live.py"))


@pytest.fixture
def api():
    with live["LabServer"](("127.0.0.1", 0), live["Handler"]) as server:
        server.host = "127.0.0.1:" + str(server.server_port)
        server.nonce = "testonly"
        server.prefix = "/testonly/"
        server.files = {"clip/test": b"fixture"}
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
    "పైథాన్ కోస్ ఫీస్ ఎంతండి"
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
    "పైథమ్ కోర్సు ఫిజు ఎంత", "ఫీజు కొంచెం తగ్గించగలరా", "ఫీజు ఎంత అండి",
    "పైథాన్ కోర్సు ఫీజు ఎంత అండి వద్దు", "పైథాన్ లేదా జావా ఫీజు ఎంత?"
])
def test_ambiguous_or_compound_speech_never_rewritten(text):
    assert live["normalize_direct_fee"](text, "te") == text


def test_other_course_does_not_get_python_fee():
    text = "జావా కోర్సు ఫీజు ఎంత అండి?"
    assert live["normalize_direct_fee"](text, "te") == "Java course fee"
    assert live["normalize_direct_fee"](text, "hi") == text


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
