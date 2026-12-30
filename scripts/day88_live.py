"""Consent-only loopback lab. Offline unless started by a separate approved trial."""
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
JAVA_FEE_UNAVAILABLE = "java_fee_unavailable"
LIMIT = 16000 * 8 * 2


_COURSE_NAMES = {"పైథాన్":"Python", "పైథన్":"Python", "python":"Python",
                 "జావా":"Java", "java":"Java"}
_DIRECT_FEE = re.compile(
    r"(పైథాన్|పైథన్|python|జావా|java)(?:[ -]?(?:కి|కు))?,? (?:కోర్సు |కోర్స్ |కోర్సుకు |కోర్సుకి |కోస్ |course )?"
    r"(?:(?:ఫీ|ఫీజు|ఫిజు|ఫీజులు|ఫీజ్|ఫీస్|ఫీసు|fee|fees|fee-?ju)(?: ఎంత| చెప్పండి| ఎంత చెప్పండి| ఎంత అవుతుంది)?"
    r"|ఫీజెంత|ఫీజుఎంత)(?: అండ[ిీ]|ండ[ిీ])?"
)


def telugu_fee_recovery(text, language):
    """Unknown names can trigger a question, never a price or a fuzzy match."""
    if language != "te":
        return None
    spoken = " ".join(text.casefold().strip(" .!?।").split())
    if re.fullmatch(
        r"[\u0c00-\u0c7fa-z]{1,32} కాదు (?:జావా|java) (?:కోర్సు )?"
        r"(?:(?:ఫీజు|ఫీజ్|ఫీస్) ఎంత|ఫీజెంత)(?: అండి|ండి)?", spoken
    ):
        return "fee_unavailable", "te-fee-unavailable", "Java"
    if re.fullmatch(
        r"[\u0c00-\u0c7fa-z]{1,32} (?:కోర్సు |కోర్స్ |కోస్ |course )?"
        r"(?:(?:ఫీ|ఫీజు|ఫీజులు|ఫీజ్|ఫీస్|ఫీసు|fee|fees)(?: ఎంత)?|ఫీజెంత)(?: అండి|ండి| అండీ|ండీ)?", spoken
    ) and not _DIRECT_FEE.fullmatch(spoken):
        return "clarify", "te-fees", "unknown"
    return None


def trim_detector_padding(pcm, *, fresh_turn=False):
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
    # On a fresh noisy turn, replace part of the discarded noise with
    # 40 ms of quiet per side for the recognizer. Never lengthen the turn.
    if fresh_turn and steady and min(start, len(samples)-end) >= 640:
        quiet = bytes(640 * 2)
        return quiet + pcm[2*start:2*end] + quiet
    return pcm[2*start:2*end]


def lab_cues(transcript):
    """Fixed diagnostic flags only. Never supply transcript text to the browser."""
    words = set(re.findall(r"[a-z\u0c00-\u0c7f]+", transcript.casefold()))
    return {
        "courseCue": bool(words.intersection(_COURSE_NAMES)),
        "feeCue": bool(words.intersection({
            "fee", "fees", "feeju", "ఫీ", "ఫీజు", "ఫిజు", "ఫీజులు", "ఫీస్", "ఫీసు", "ఫీజ్",
            "ఫీజెంత", "ఫీజెంతండి", "ఫీజెంతండీ",
        })),
        "stopCue": bool(words.intersection({"వద్దు", "ఆపు", "ఆపండి", "stop", "no"})),
    }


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


# Exact reviewed refusals. A general stop still ends this call without guessing
# whether the caller intended a permanent contact preference change.
REFUSALS = frozenset({
    "మళ్లీ కాల్ చేయకండి", "మళ్ళీ కాల్ చేయకండి", "ఇంక కాల్ చేయొద్దు",
    "ఇక నాకు ఫోన్ చేయకండి", "నాకు మళ్లీ ఫోన్ చేయకండి", "మళ్ళీ call చేయకండి",
    "don't call me again", "do not call me again", "stop calling me",
})

def refuses_contact(text):
    return " ".join(text.casefold().strip(" .!?।").split()) in REFUSALS


def route(text, intent, language, topic):
    """Only return keys of pre-checked synthetic replies. Never execute actions."""
    text = " ".join(text.casefold().strip(" .!?।").split())
    if text in {"yes", "okay", "ok", "hmm", "అవును", "సరే", "అలాగే", "हाँ", "ठीक है"}:
        return "ack", None
    if text in {"stop", "no", "no thanks", "వద్దు", "ఆపు", "ఆపండి", "नहीं", "रुकिए",
                "వద్దండి", "ఇక చాలు", "ఇప్పుడు మాట్లాడలేను", "మళ్లీ కాల్ చేయకండి",
                "ఇంక కాల్ చేయొద్దు", "దయచేసి ఆపండి", "ఇగ వద్దు"}:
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


def kavitha_reply(text, previous, action, clip, topic, *, after_java_fee=False):
    """Opt-in Telugu lab. Select only reviewed fictional replies, never actions."""
    if action in ("stop", "ack", "human_escalation", "complaint"):
        return action, clip, topic
    spoken = " ".join(text.casefold().strip(" .!?।").split())
    if spoken in {"మీరు ఎవరు", "మీరు మనిషా", "మీరు నిజంగా మనిషేనా", "నువ్వు ఏఐవా", "are you human"}:
        return "identity", "kavitha-welcome", "unknown"
    if after_java_fee and previous == "Java" and re.fullmatch(
        r"(?:మరి|అయితే|తర్వాత) (?:పైథాన్|పైథన్|python)(?: కి|కి| కోర్సు)?(?: అండి)?", spoken
    ):
        return "python_fee", "kavitha-fee", "Python"
    if previous == "unknown" and spoken in {
        "పైథాన్ అంటే పామే కదా హాహా", "python అంటే పామే కదా హాహా",
    }:
        return "playful", "kavitha-joke", "unknown"
    # A short change of course is meaningful after a fee discussion. Only
    # accept a whole Java turn. Never infer Java from a missing course name.
    if previous in ("Python", "Java", PENDING_FEE):
        followup = re.sub(
            r"^(?:(?:next|and|what about|నెక్స్ట్|నెక్స్టు|తర్వాత|తరువాత|అయితే) |మరి ?)",
            "", spoken, count=1)
        if re.fullmatch(
            r"(?:java|జావా)(?:[ -]?(?:కి|కు|లో))?(?: course| కోర్స్| కోర్సు)?"
            r"(?: అయితే| సంగతి| ఎంత| fee| fees| ఫీజు| ఫీస్| ఫీజెంత)?(?: అండి| అండీ|ండి)?",
            followup,
        ) or normalize_direct_fee(followup, "te") == "Java course fee":
            return "fee_unavailable", "kavitha-repair", "Java"
    if spoken in {"మీతో ఒక్క నిమిషం మాట్లాడొచ్చా", "వింటున్నారా", "ఒక విషయం చెప్పనా"}:
        return "listen", "kavitha-listen", "unknown"
    if spoken in {"నాకు కోడింగ్ కొత్త", "నాకు కోడింగ్ కొత్త అండి", "నాకు coding కొత్త అండి",
                  "నాకు coding కొత్త", "కోడింగ్ నాకు కొత్త", "నాకు కోడింగ్ రాదు"}:
        return "beginner", "kavitha-mixed", "unknown"
    # The 8 kHz synthetic caller produced this exact final-word substitution.
    # Limit it to a non-committal empathy reply in an existing fee context.
    if spoken == "ఒకేసారి అంత కట్టడం కష్టం అంది" or re.fullmatch(
        r"(?:(?:ఒకేసారి|ఒక్కేసారి) (?:అంత )?కట్టడం కష్ట(?:ం(?: అండ[ిీ])?|మండ[ిీ])"
        r"|(?:వాయిదాల(?:లో|్లో|ో)|emi లో|installments లో) కట్టొచ్చా(?: అండ[ిీ]|ండ[ిీ])?"
        r"|ఒకేసారి అంత కట్టలేను|మొత్తం ఒకేసారి కట్టలేను|ఒకేసారి చెల్లించడం కష్టం)", spoken
    ):
        if previous == "Python":
            return "installments", "kavitha-empathy", "Python"
        if after_java_fee and previous == "Java":
            # The clip only asks the team to confirm terms. Retire fee context.
            return "payment_concern", "kavitha-empathy", "unknown"
    if action == "fee_unavailable" and topic == "Java":
        return action, "kavitha-repair", topic
    if action == "python_fee":
        correction = re.fullmatch(r"(?:జావా|java) కాదు (.+)", spoken)
        if correction and previous == "Java" and normalize_direct_fee(
                correction[1], "te") == "Python course fee":
            return action, "kavitha-correction", "Python"
        if topic == "Python" and (spoken == "python course fee" or (
                previous == "Python" and spoken in {"ఫీజు ఎంత", "ఫీజు ఎంత అండి", "ఫీజెంతండి"})):
            return action, "kavitha-fee", topic
        return "clarify", "te-fees", "unknown"
    return action, clip, topic


def worker(pipe, kavitha=False, engine=None):
    try:
        if engine is not None:
            recognize_turns(pipe, kavitha, engine)
        elif kavitha:
            recognize_turns(pipe, True)
        else:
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
        if engine is not None and hasattr(engine, "close"):
            engine.close()


def recognize_turns(pipe, kavitha=False, engine=None):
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
        if item == "prepare_trial":
            d.flags()
            d.guard(True)
            engine.prepare()
            d.guard(True)
            pipe.send({"ready": True})
            continue
        pcm, lang, previous, turn = item
        try:
            d.flags()
            d.guard(True)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setparams((1,2,16000,0,"NONE",""))
                audio = (trim_detector_padding(pcm, fresh_turn=previous == "unknown")
                         if lang == "te" else pcm)
                w.writeframes(audio)
            trimmed_ms = (len(pcm)-len(audio)) / 32
            data = buf.getvalue()
            start = time.perf_counter()
            cold = lang != loaded
            if cold:
                model = loaded = None
                model, cfg = d.stt(lang)
                if engine is not None:
                    model = engine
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
            after_java_fee = previous == JAVA_FEE_UNAVAILABLE
            if after_java_fee:
                previous = "Java"
            reply_context = previous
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
            if kavitha and lang == "te":
                action, clip, topic = kavitha_reply(text, reply_context, action, clip, topic,
                                                    after_java_fee=after_java_fee)
            refusal = lang == "te" and refuses_contact(result.text)
            if refusal:
                action, clip, topic = "stop", None, "unknown"
            ended = time.perf_counter()
            cues = lab_cues(result.text) if kavitha and lang == "te" else {}
            if engine is not None:
                timings = getattr(result, "timings", {})
                for key in ("uploadEndMs", "headersAtMs", "httpMs"):
                    value = timings.get(key)
                    if type(value) in (float, int) and 0 <= value <= 12000:
                        cues[key] = value
            pipe.send(dict(route=action,clip=clip,turn=turn,topic=topic,
                       **({"refuses_contact": True} if refusal else {}),
                       metrics=dict(**cues,cold=cold,trimmedMs=trimmed_ms,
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
    turn_timeout = 12

    def __init__(self, kavitha=False, engine=None):
        self.kavitha = kavitha
        self.engine = engine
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

    def prepare(self):
        if self.engine is None:
            raise RuntimeError("Trial engine required")
        return self._exchange("prepare_trial")

    def __call__(self, item):
        return self._exchange(item)

    def _exchange(self, item):
        if not self.child or not self.child.is_alive():
            self.close()
            self.pipe, other = multiprocessing.Pipe()
            self.child = multiprocessing.Process(target=worker,args=(other,self.kavitha,self.engine),daemon=True)
            self.child.start()
            other.close()
        try:
            self.pipe.send(item)
            if self.pipe.poll(12 if item == "prepare_trial" else self.turn_timeout):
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


def load_course_prompt(path):
    """Optional local Day 91 example, pinned independently of its metadata."""
    if not path.exists():
        return None
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "2b0c7d6bb0f5200688daafcaba99ae5970315f360a7c2b054a8bf47587ec8c95":
        raise ValueError("Invalid course prompt")
    return data


def resources():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from day88_live_reply import KEY, load_reply
        import day92_retry
    finally:
        sys.path.pop(0)
    files = {"clip/"+KEY: load_reply()}
    course_prompt = load_course_prompt(ROOT / "tmp/day91/recovery/prompt.wav")
    if course_prompt is not None:
        files["clip/te-course-examples"] = course_prompt
    retry = day92_retry.load_reply()
    if retry is not None:
        files["clip/"+day92_retry.KEY] = retry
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
        trial = getattr(self.server,"trial",False)
        prepare = trial and self.path == self.server.prefix+"prepare"
        if (not self.allowed() or (not prepare and self.path!=self.server.prefix+"turn")
                or (trial and h.get_all("X-Trial-Consent")!=["saaras-te"])
                or h.get_all("Origin")!=["http://"+self.server.host]
                or h.get_all("X-Lab")!=[self.server.prefix.strip("/")]
                or h.get_all("Content-Type")!=["application/octet-stream"]
                or "Transfer-Encoding" in h or len(h.get_all("Content-Length",[]))!=1):
            return self.send_error(403)
        size=h.get("Content-Length","")
        if prepare:
            if size != "0":
                return self.send_error(400)
            if self.server.recognize.prepare() != {"ready": True}:
                return self.reply(b'{"ready":false}', "application/json", 503)
            return self.reply(b'{"ready":true}', "application/json")
        turn=h.get("X-Turn","")
        lang,topic=h.get("X-Language"),h.get("X-Topic")
        if (not re.fullmatch("[0-9]{1,6}",size) or not 8000<=int(size)<=LIMIT
                or int(size)%2 or lang not in LANGUAGES
                or (topic not in (*TOPICS, PENDING_FEE)
                    and not (topic == JAVA_FEE_UNAVAILABLE and lang == "te"
                             and getattr(self.server.recognize, "kavitha", False)))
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
            if reason not in ("memory_guard", "worker_timeout", "recognition_error", "trial_limit"):
                reason = "worker_error"
            return self.reply(json.dumps({"failure": reason}).encode(), "application/json",
                              504 if reason == "worker_timeout" else 503)
        if (lang == "te" and topic == PENDING_FEE
                and response.get("route") == "clarify"
                and response.get("topic") == "unknown"):
            reason = response.get("metrics", {}).get("clarification")
            if reason == "request_unresolved" and "clip/te-repeat-question" in self.server.files:
                response = dict(response, clip="te-repeat-question")
            elif reason == "course_unresolved" and "clip/te-course-examples" in self.server.files:
                # Offer examples only after a second miss. No price or topic is selected.
                response = dict(response, clip="te-course-examples")
        self.reply(json.dumps(response).encode(),"application/json")


class LabServer(HTTPServer):
    request_queue_size = 1

    def handle_error(self, request, client_address):
        print("Local client connection ended",flush=True)


def level_voice(data):
    """Attenuate a verified 24 kHz mono clip without changing its timing."""
    with wave.open(io.BytesIO(data)) as source:
        frames = source.getnframes()
        if source.getparams()[:3] != (1, 2, 24000) or not 0 < frames <= 30 * 24000:
            raise ValueError("Unexpected speech format")
        samples = array("h", source.readframes(frames))
    if len(samples) != frames:
        raise ValueError("Truncated speech")
    if sys.byteorder != "little":
        samples.byteswap()
    rms = (sum(v*v for v in samples) / frames) ** .5
    if rms < 32:
        raise ValueError("No usable speech")
    gain = min(1.0, 32768 * 10**(-19/20) / rms, 29000 / max(map(abs, samples)))
    scaled = array("h", (round(v * gain) for v in samples))
    if sys.byteorder != "little":
        scaled.byteswap()
    out = io.BytesIO()
    with wave.open(out, "wb") as target:
        target.setparams((1, 2, 24000, 0, "NONE", ""))
        target.writeframes(scaled.tobytes())
    return out.getvalue()


def kavitha_resources(folder):
    pins = {
        "welcome": (2, "689b1ac15a1ec3cadd9a7f7fade9613c52de91fbd536dcb29ce33f6e2c4ed2ff"),
        "fee": (1, "47bee1095a2073d3a82b799442aae700e9a423f8f41decc76c6a4b262055ab5c"),
        "repair": (1, "3a234c533ef1085d438478e978a7e2c9c85493f274a367e195aec840932cf18f"),
        "empathy": (2, "da5c9897a0e588a2aa53ff5a32e7929168cc64ab57cbdb490142c8840a2fd0b4"),
        "correction": (2, "ead947102e56b7f49d7e5f9e52f5995075516419397324bcde284584b08adf8c"),
        "mixed": (2, "9849450e1eb4d97935452041ed8e44f7e8b254dff149e3647b1b85f33b0cfd48"),
        "listen": (3, "9e5996cdda32a661d08cbb911edb0ef14522c14a1761caf54c96a3cc9902f946"),
        "joke": (2, "cc11fc0a2e03c2a08b1c3c0b32a5ab7b9253d6fb8af10b3e22f201d5d3b7c410"),
    }
    clips = {}
    for name, (batch, digest) in pins.items():
        data = (folder / f"sarvam{batch}" / f"{name}-kavitha_te_conversation.wav").read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Unverified Kavitha recording")
        clips["clip/kavitha-" + name] = level_voice(data)
    return clips


def serve(kavitha=False, *, trial=None):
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
        server.trial=trial is not None
        server.host="127.0.0.1:"+str(server.server_port)
        server.prefix="/"+secrets.token_hex(24)+"/"
        server.nonce=secrets.token_hex(16)
        page=(ROOT/"docs/day-88-live.html").read_text("utf8")
        server.files=resources()
        if kavitha:
            server.files.update(kavitha_resources(ROOT / "tmp/voice-study"))
            server.files["clip/te-welcome-100"] = server.files["clip/kavitha-welcome"]
            page = page.replace('id="kavitha" hidden', 'id="kavitha"')
        for mark,file in [("TURN_CODE","day88_turns.js"),("LIVE_CODE","day88_live.js")]:
            page=page.replace("/*"+mark+"*/",(ROOT/"scripts"/file).read_text("utf8"))
        if trial is not None:
            page=trial.disclose(page)
        server.page=page.replace("<script>",'<script nonce="'+server.nonce+'">').encode()
        server.recognize=Recognizer(kavitha) if trial is None else trial
        try:
            os.startfile("http://"+server.host+server.prefix)
            end=time.monotonic()+900
            while time.monotonic()<end:
                server.handle_request()
                server.recognize.release_idle()
        finally:
            server.recognize.close()


if __name__=="__main__":
    serve(kavitha=sys.argv[1:] == ["--kavitha"])
