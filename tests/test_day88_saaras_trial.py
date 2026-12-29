"""No network calls, credentials or recordings needed."""
import runpy
from pathlib import Path
from types import SimpleNamespace
import pytest

root = Path(__file__).resolve().parents[1]
trial = runpy.run_path(str(root / "scripts/day88_saaras_trial.py"))
lab, Trial = trial["lab"], trial["Trial"]


def test_trial_limit_includes_silence_and_survives_restart(tmp_path, monkeypatch):
    calls = []
    def request(self, item):
        calls.append(item[3])
        return {"failure": "no_speech"}
    monkeypatch.setattr(lab.Recognizer, "__call__", request)
    marker = tmp_path / "used"
    service = Trial("fake", marker)
    for size, lang in [(7999,"te"), (8001,"te"), (256002,"te"), (8000,"en")]:
        assert service((bytes(size),lang,"unknown",1))["failure"] == "recognition_error"
    assert not marker.exists()
    item = bytes(256000),"te","unknown",1
    for _ in range(12):
        assert service(item)["failure"] == "no_speech"
        service.close()
    assert service(item)["failure"] == Trial("fake",marker)(item)["failure"] == "trial_limit"
    assert len(calls) == 12 and marker.read_bytes() == b""


def test_trial_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(lab.Recognizer, "__call__", lambda self,item: {"failure":"worker_timeout"})
    service = Trial("fake", tmp_path / "used")
    item = bytes(8000),"te","unknown",1
    assert service(item)["failure"] == "worker_timeout"
    assert service(item)["failure"] == "trial_limit"


def test_trial_page():
    page = (root/"docs/day-88-live.html").read_text("utf8")
    shown = Trial.disclose(page)
    assert 'type="checkbox" id="consent"' in shown and "Sarvam" in shown
    assert "local recognizer" not in shown and 'hidden disabled id="prepare"' in shown
    with pytest.raises(RuntimeError):
        Trial.disclose("changed template")


def test_no_upload_without_consent_header():
    from email.message import Message
    handler = object.__new__(lab.Handler)
    handler.server = SimpleNamespace(host="localhost",prefix="/test/",trial=True)
    handler.path = "/test/turn"
    handler.headers = Message()
    for key, value in {"Host":"localhost","Origin":"http://localhost","X-Lab":"test",
                       "Content-Type":"application/octet-stream","Content-Length":"8000",
                       "X-Turn":"1","X-Language":"te","X-Topic":"unknown"}.items():
        handler.headers[key] = value
    handler.send_error = lambda code:code
    assert handler.do_POST() == 403
    handler.headers["X-Trial-Consent"] = "saaras-te"
    handler.headers["X-Trial-Consent"] = "saaras-te"
    assert handler.do_POST() == 403


def test_trial_preparation_has_no_audio_or_budget_effect(tmp_path, monkeypatch):
    marker = tmp_path / "approval"
    service = Trial("fake", marker)
    commands = []
    def exchange(item):
        commands.append(item)
        return {"ready": True}
    monkeypatch.setattr(service, "_exchange", exchange)
    assert service.prepare() == {"ready": True}
    assert commands == ["prepare_trial"]
    assert service.remaining == 12 and not marker.exists()
    marker.touch()
    assert service.prepare() == {"failure": "trial_limit"}
    service.remaining = 0
    assert service.prepare() == {"failure": "trial_limit"}
    assert commands == ["prepare_trial"]


def test_prepare_only_accepts_empty_consented_trial_request():
    from email.message import Message
    handler = object.__new__(lab.Handler)
    handler.server = SimpleNamespace(host="localhost", prefix="/test/", trial=False,
        recognize=SimpleNamespace(prepare=lambda: {"ready": True}))
    handler.path = "/test/prepare"
    handler.headers = Message()
    for key, value in {"Host":"localhost","Origin":"http://localhost","X-Lab":"test",
                       "Content-Type":"application/octet-stream","Content-Length":"0"}.items():
        handler.headers[key] = value
    handler.send_error = lambda code: code
    handler.reply = lambda data, mime, status=200: (status, data)
    assert handler.do_POST() == 403
    handler.server.trial = True
    assert handler.do_POST() == 403
    handler.headers["X-Trial-Consent"] = "saaras-te"
    assert handler.do_POST() == (200, b'{"ready":true}')
    handler.headers.replace_header("Content-Length","8000")
    assert handler.do_POST() == 400


def test_transport_reuse_is_worker_local_and_cookie_free(monkeypatch):
    import httpx
    engine = trial["Saaras"]("fake")
    requests = []
    def send(client, request, **kwargs):
        assert request.url == trial["ENDPOINT"] and not client.follow_redirects
        assert not client.cookies and "cookie" not in request.headers
        client.cookies.set("test", "rejected")
        requests.append(client)
        return httpx.Response(200, json={"transcript": "Python fee"})
    monkeypatch.setattr(httpx.Client, "send", send)
    engine.prepare()
    engine.prepare()
    assert requests == []
    for _ in range(2):
        engine.transcribe(SimpleNamespace(language="te", audio_data=b"test"),
                          audio_metadata=SimpleNamespace(duration_seconds=1))
    assert requests == [engine.client, engine.client]
    engine.close()
    assert requests[0].is_closed and engine.client is None
