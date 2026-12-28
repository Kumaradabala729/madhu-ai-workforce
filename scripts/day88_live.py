"""Isolated, consent-only loopback test. No database, action writer, cloud or LLM."""
import hashlib
from array import array
import io
import json
import multiprocessing
import os
import re
import secrets
import socket
import sys
import time
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "tmp/day88"
LANGUAGES = ("te", "hi", "en")
TOPICS = ("unknown", "Python", "Java", "Data Analytics")
PENDING_FEE = "awaiting_fee_course"
LIMIT = 16000 * 8 * 2


_COURSE_NAMES = {"పైథాన్":"Python", "పైథన్":"Python", "python":"Python",
                 "జావా":"Java", "java":"Java"}
_DIRECT_FEE = re.compile(
    r"(పైథాన్|పైథన్|python|జావా|java) (?:కోర్సు |కోర్స్ |కోర్సుకు |కోస్ |course )?"
    r"(?:ఫీజు|ఫీజులు|ఫీస్|ఫీసు|fee|fees) ఎంత(?: అండ[ిీ]|ండ[ిీ])?"
)


def telugu_fee_recovery(text, language):
    """Unknown names can trigger a question, never a price or a fuzzy match."""
    if language != "te":
        return None
    spoken = " ".join(text.casefold().strip(" .!?।").split())
    if re.fullmatch(
        r"[\u0c00-\u0c7fa-z]{1,32} కాదు (?:జావా|java) (?:కోర్సు )?"
        r"(?:ఫీజు|ఫీస్) ఎంత(?: అండి|ండి)?", spoken
    ):
        return "fee_unavailable", "te-fee-unavailable", "Java"
    if re.fullmatch(
        r"[\u0c00-\u0c7fa-z]{1,32} (?:కోర్సు |కోర్స్ |కోస్ |course )?"
        r"(?:ఫీజు|ఫీస్|ఫీసు) ఎంత(?: అండి|ండి| అండీ|ండీ)?", spoken
    ) and not _DIRECT_FEE.fullmatch(spoken):
        return "clarify", "te-fees", "unknown"
    return None


def trim_detector_padding(pcm):
    """Remove only detector margins. Preserve extra context in steady noise."""
    if len(pcm) < 8000 or len(pcm) > LIMIT or len(pcm) % 2:
        return pcm
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    start, end = 0, len(samples)
    # Only estimate noise when both 40 ms edges show comparable low-level
    # oscillation. Never raise the cutoff on one-sided noise or quiet speech.
    edges = (samples[:640], samples[-640:])
    peaks = [max(map(abs, edge)) for edge in edges]
    steady = (
        min(peaks) > 32 and max(peaks) <= 100 and min(peaks) >= .85*max(peaks)
        and all(sum((x < 0) != (y < 0) for x, y in zip(edge, edge[1:])) > 150
                for edge in edges)
    )
    cutoff = round(1.2 * max(peaks)) if steady else 32
    while start < min(3520, len(samples)) and abs(samples[start]) <= cutoff:
        start += 1
    while end > max(start, len(samples)-9600) and abs(samples[end-1]) <= cutoff:
        end -= 1
    cushion = 320 if steady else 160
    start, end = max(0, start-cushion), min(len(samples), end+2*cushion)
    if end-start < 4000:
        return pcm
    return pcm[2*start:2*end]


def clarification_reason(intent, topic):
    if intent == "fee_enquiry":
        return "course_unresolved" if topic == "unknown" else "fee_unavailable"
    return "request_unresolved" if topic == "unknown" else "request_unsupported"


def normalize_direct_fee(text, language, previous="unknown"):
    """Canonicalize only an entire, unambiguous Telugu price question."""
    if language == "te":
        spoken = " ".join(text.casefold().strip(" .!?।").split())
        if previous == PENDING_FEE:
            answer = re.fullmatch(r"([^ ]+)(?: కోర్సు| కోర్స్| course)?(?: అండి| అండీ)?", spoken)
            if answer and answer[1] in _COURSE_NAMES:
                return _COURSE_NAMES[answer[1]] + " course fee"
        match = _DIRECT_FEE.fullmatch(spoken)
        if match:
            return _COURSE_NAMES[match[1]] + " course fee"
    return text


def route(text, intent, language, topic):
    """Only return keys of pre-checked synthetic replies. Never execute actions."""
    text = " ".join(text.casefold().strip(" .!?।").split())
    if text in {"yes", "okay", "ok", "hmm", "అవును", "సరే", "అలాగే", "हाँ", "ठीक है"}:
        return "ack", None
    if text in {"stop", "no", "no thanks", "వద్దు", "ఆపు", "ఆపండి", "नहीं", "रुकिए"}:
        return "stop", None
    if intent in ("human_escalation", "complaint"):
        return intent, language+"-agent" if intent=="human_escalation" else language+"-complaint"
    if intent == "fee_enquiry":
        # Only the fictional Python fixture has a confirmed fee.
        if language == "te" and topic in ("Java", "Data Analytics"):
            named = " ".join(_COURSE_NAMES.get(word,word).casefold() for word in text.split())
            if f" {topic.casefold()} " in f" {named} ":
                return "fee_unavailable", "te-fee-unavailable"
        return ("python_fee", language+"-fee-100") if topic=="Python" else ("clarify",language+"-fees")
    if intent == "demo_request" and language == "te":
        return "demo_question", "mix-demo-100"
    if intent == "course_enquiry" and topic == "Python":
        return "python",language+"-fees"
    return "clarify",language+"-clarify"


def worker(pipe):
    try:
        recognize_turns(pipe)
    except SystemExit as exc:
        if exc.code != "Memory guard":
            raise
        pipe.send({"failure": "memory_guard"})
    except MemoryError:
        pipe.send({"failure": "memory_guard"})
    except Exception:
        pipe.send({"failure": "worker_error"})
    finally:
        pipe.close()


def recognize_turns(pipe):
    os.chdir(ROOT)
    sys.path.insert(0,str(ROOT/"tmp/day85/run22"))
    import diagnostics as d
    from app.core.voice_exceptions import VoiceNoSpeechError
    from app.services.intent_detection import detect_intent
    from app.services.conversation_context import resolve_conversation_context
    from app.schemas.llm import LLMMessage
    model = loaded = None
    while True:
        try:
            item = pipe.recv()
        except EOFError:
            return
        if item is None:
            return
        pcm, lang, previous, turn = item
        try:
            d.flags()
            d.guard(True)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setparams((1,2,16000,0,"NONE",""))
                audio = trim_detector_padding(pcm) if lang == "te" else pcm
                w.writeframes(audio)
            trimmed_ms = (len(pcm)-len(audio)) / 32
            data = buf.getvalue()
            start = time.perf_counter()
            cold = lang != loaded
            if cold:
                model = loaded = None
                model, cfg = d.stt(lang)
                loaded = lang
            meta = d.validate_wav_audio(data, configuration=cfg)
            try:
                result = model.transcribe(d.STTRequest(audio_data=data, language=lang,
                                          include_timestamps=False),audio_metadata=meta)
            except VoiceNoSpeechError:
                # Reject the turn without routing or restarting a healthy model.
                d.guard()
                pipe.send({"failure": "no_speech"})
                continue
            d.guard()
            text = normalize_direct_fee(result.text, lang, previous)
            if previous == PENDING_FEE:
                previous = "unknown"
            recognized = time.perf_counter()
            intent = detect_intent(text).primary_intent.intent
            classified = time.perf_counter()
            # Spoken aliases are only mapped for reviewed complete tokens.
            normalized = " ".join({"పైథాన్":"Python","జావా":"Java","पायथन":"Python",
                "जावा":"Java"}.get(word,word) for word in text.split())
            history = [] if previous=="unknown" else [LLMMessage(role="user",content=previous+" course")]
            resolved = resolve_conversation_context(normalized,history=history,candidates=TOPICS[1:])
            topic = resolved.resolved_subject or "unknown"
            recovery = telugu_fee_recovery(text, lang)
            if recovery and intent not in ("human_escalation", "complaint"):
                action, clip, topic = recovery
                intent = "fee_enquiry"
            else:
                action, clip = route(text,intent,lang,topic)
            if action == "ack":
                topic = previous
            if action == "stop":
                topic = "unknown"
            ended = time.perf_counter()
            pipe.send(dict(route=action,clip=clip,turn=turn,topic=topic,
                       metrics=dict(cold=cold,trimmedMs=trimmed_ms,
                                    clarification=clarification_reason(intent,topic) if action=="clarify" else None,
                                    sttMs=1000*(recognized-start),
                                    intentMs=1000*(classified-recognized),
                                    contextAndRouteMs=1000*(ended-classified))))
        except MemoryError:
            raise
        except Exception:
            pipe.send({"failure": "recognition_error"})
            return
        finally:
            pcm = audio = data = text = result = item = buf = history = normalized = None


class Recognizer:
    def __init__(self):
        self.child = None
        self.last_used = time.monotonic()

    def release_idle(self):
        # Called only between requests in the single-threaded HTTP parent.
        if self.child is not None and time.monotonic() - self.last_used >= 90:
            self.close()

    def close(self):
        if self.child is not None:
            self.pipe.close()
            self.child.join(.5)
            if self.child.is_alive():
                self.child.terminate()
                self.child.join(2)
            self.child = None

    def __call__(self, item):
        if not self.child or not self.child.is_alive():
            self.close()
            self.pipe, other = multiprocessing.Pipe()
            self.child = multiprocessing.Process(target=worker,args=(other,),daemon=True)
            self.child.start()
            other.close()
        try:
            self.pipe.send(item)
            if self.pipe.poll(12):
                result = self.pipe.recv()
                self.last_used = time.monotonic()
                if "failure" in result and result["failure"] != "no_speech":
                    self.close()
                return result
            failure = "worker_timeout"
        except (EOFError, OSError):
            failure = "worker_error"
        self.close()
        return {"failure": failure}


def resources():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from day88_live_reply import KEY, load_reply
    finally:
        sys.path.pop(0)
    files = {"clip/"+KEY: load_reply()}
    base = LAB / "bench/syspin"
    for lang in (*LANGUAGES,"mix"):
        for line in (base / f"tts-{lang}.jsonl").read_text().splitlines():
            row=json.loads(line)
            if not row["ok"] or not row["id"].endswith(("-welcome-100","-fee-100","-demo-100")):
                continue
            key = row["id"]
            data = (base/(key+".wav")).read_bytes()
            if hashlib.sha256(data).hexdigest()!=row["sha"]:
                raise ValueError("Invalid benchmark clip")
            files["clip/"+key] = data
    care = ROOT / "tmp/day85/care"
    for line in (care/"audio-manifest.jsonl").read_text("utf8").splitlines():
        row=json.loads(line)
        if row["voice"]!="syspin" or not row["id"].endswith(("-agent","-clarify","-complaint","-fees")):
            continue
        data=(care/"audio/syspin"/(row["id"]+".wav")).read_bytes()
        if hashlib.sha256(data).hexdigest()!=row["sha256"]:
            raise ValueError("Invalid care clip")
        files["clip/"+row["id"]] = data
    return files


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(3)

    def send_error(self, code, message=None, explain=None):
        # Finish the error response before closing a connection with pending PCM.
        # A TCP reset on Windows can otherwise hide the status from the caller.
        super().send_error(code, message, explain)
        try:
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(0.05)
            deadline = time.monotonic() + 0.05
            remaining = LIMIT
            while remaining and time.monotonic() < deadline:
                chunk = self.connection.recv(min(remaining, 8192))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:
            return

    def allowed(self):
        return self.headers.get_all("Host")==[self.server.host] and self.path.startswith(self.server.prefix)

    def reply(self, data, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Cross-Origin-Resource-Policy","same-origin")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Permissions-Policy","microphone=(self), camera=()")
        self.send_header("Content-Security-Policy",
            "default-src 'none'; connect-src 'self'; media-src 'self'; worker-src blob:; "
            "script-src 'nonce-"+self.server.nonce+"' blob:; style-src 'unsafe-inline'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.allowed():
            path = self.path[len(self.server.prefix):]
            if not path:
                return self.reply(self.server.page,"text/html; charset=utf-8")
            if path in self.server.files:
                return self.reply(self.server.files[path],"audio/wav")
        self.send_error(404)

    def do_POST(self):
        h = self.headers
        if (not self.allowed() or self.path!=self.server.prefix+"turn"
                or h.get_all("Origin")!=["http://"+self.server.host]
                or h.get_all("X-Lab")!=[self.server.prefix.strip("/")]
                or h.get_all("Content-Type")!=["application/octet-stream"]
                or "Transfer-Encoding" in h or len(h.get_all("Content-Length",[]))!=1):
            return self.send_error(403)
        size=h.get("Content-Length","")
        turn=h.get("X-Turn","")
        lang,topic=h.get("X-Language"),h.get("X-Topic")
        if (not re.fullmatch("[0-9]{1,6}",size) or not 8000<=int(size)<=LIMIT
                or int(size)%2 or lang not in LANGUAGES or topic not in (*TOPICS, PENDING_FEE)
                or not re.fullmatch("[1-9][0-9]{0,6}",turn)):
            return self.send_error(400)
        pcm=self.rfile.read(int(size))
        if len(pcm)!=int(size):
            return self.send_error(400)
        response=self.server.recognize((pcm,lang,topic,int(turn)))
        if response is None:
            return self.send_error(503)
        if "failure" in response:
            reason = response["failure"]
            if reason == "no_speech":
                return self.reply(b'{"failure":"no_speech"}', "application/json", 422)
            if reason not in ("memory_guard", "worker_timeout", "recognition_error"):
                reason = "worker_error"
            return self.reply(json.dumps({"failure": reason}).encode(), "application/json",
                              504 if reason == "worker_timeout" else 503)
        self.reply(json.dumps(response).encode(),"application/json")


class LabServer(HTTPServer):
    request_queue_size = 1

    def handle_error(self, request, client_address):
        print("Local client connection ended",flush=True)


def serve():
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.chdir(ROOT)
    sys.path.insert(0,str(ROOT/"tmp/day85/run22"))
    # Keep the HTTP parent small. Only the killable child imports ASR and
    # revalidates flags and headroom before any inference.
    import ctypes
    import struct
    memory = ctypes.create_string_buffer(64)
    memory[0] = 64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(memory):
        raise OSError("Cannot check memory")
    values = struct.unpack("II7Q", memory)
    if values[3] < 2.5*2**30 or values[5] < 5*2**30:
        raise SystemExit("Memory guard")
    with LabServer(("127.0.0.1",0),Handler) as server:
        server.timeout=1
        server.host="127.0.0.1:"+str(server.server_port)
        server.prefix="/"+secrets.token_hex(24)+"/"
        server.nonce=secrets.token_hex(16)
        page=(ROOT/"docs/day-88-live.html").read_text("utf8")
        for mark,file in [("TURN_CODE","day88_turns.js"),("LIVE_CODE","day88_live.js")]:
            page=page.replace("/*"+mark+"*/",(ROOT/"scripts"/file).read_text("utf8"))
        server.page=page.replace("<script>",'<script nonce="'+server.nonce+'">').encode()
        server.files=resources()
        server.recognize=Recognizer()
        try:
            os.startfile("http://"+server.host+server.prefix)
            end=time.monotonic()+900
            while time.monotonic()<end:
                server.handle_request()
                server.recognize.release_idle()
        finally:
            server.recognize.close()


if __name__=="__main__":
    serve()
