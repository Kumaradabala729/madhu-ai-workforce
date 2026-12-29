"""One development audition. Run only with explicit approval and key via stdin."""
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day88_live as lab

# Single-threaded loopback server. Even 12 full-length turns total only 96 s.
MAX_TURNS = 12
ENDPOINT = "https://api.sarvam.ai/speech-to-text"


class Saaras:
    def __init__(self, key):
        self.key = key
        self.client = None

    def prepare(self):
        # Only construct the transport in the child. No socket opens until POST.
        import httpx
        if self.client is None:
            self.client = httpx.Client(trust_env=False, follow_redirects=False, timeout=7,
                                       limits=httpx.Limits(max_connections=1, keepalive_expiry=30))

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None

    def transcribe(self, request, *, audio_metadata):
        from app.core.voice_exceptions import VoiceNoSpeechError
        if request.language != "te" or not 0 < audio_metadata.duration_seconds <= 8:
            raise ValueError("Outside trial scope")
        self.prepare()
        started = time.perf_counter()
        phases = {}

        def measure(event, _info):
            # Never retain event payloads, request headers, audio or response data.
            for suffix, name in (("send_request_body.complete", "uploadEndMs"),
                                 ("receive_response_headers.complete", "headersAtMs")):
                if event.endswith(suffix):
                    phases[name] = round((time.perf_counter() - started) * 1000, 1)

        try:
            response = self.client.post(
                ENDPOINT, headers={"api-subscription-key": self.key},
                extensions={"trace": measure},
                data={"model": "saaras:v4", "language_code": "te-IN", "mode": "codemix"},
                files={"file": ("sample.wav", request.audio_data, "audio/wav")})
            if response.status_code != 200 or len(response.content) > 65536:
                raise RuntimeError("Speech unavailable")
            text = json.loads(response.content)["transcript"]
        finally:
            self.client.cookies.clear()
        if not isinstance(text, str) or len(text) > 1024:
            raise ValueError("Invalid speech result")
        if not text.strip():
            raise VoiceNoSpeechError()
        phases["httpMs"] = round((time.perf_counter() - started) * 1000, 1)
        return SimpleNamespace(text=text.strip(), timings=phases)


class Trial(lab.Recognizer):
    # Bound each complete exchange, even when multiple HTTP phases stall.
    turn_timeout = 5
    def __init__(self, key, reservation):
        super().__init__(True, Saaras(key))
        self.reservation = reservation
        self.remaining = MAX_TURNS

    def prepare(self):
        if not self.remaining or (self.remaining == MAX_TURNS and self.reservation.exists()):
            return {"failure": "trial_limit"}
        return super().prepare()

    def __call__(self, item):
        pcm, lang, _, _ = item
        if lang != "te" or not 8000 <= len(pcm) <= lab.LIMIT or len(pcm) % 2:
            return {"failure": "recognition_error"}
        if self.remaining == MAX_TURNS:
            # One exclusive, empty marker for the entire approval. No audio or text.
            try:
                self.reservation.touch(exist_ok=False)
            except OSError:
                self.remaining = 0
        if not self.remaining:
            return {"failure": "trial_limit"}
        self.remaining -= 1
        result = super().__call__(item)
        if "failure" in result and result["failure"] != "no_speech":
            self.remaining = 0
        return result

    @staticmethod
    def disclose(page):
        # Fail closed if the offline page changes under this one-off test.
        changes = [
            (r"<h1>.*?</h1>", """<h1>Maya · Sarvam Saaras microphone test</h1>
<article><strong>Cloud recognition · Telugu only · 12 turns maximum</strong>
<p>Start microphone sends detected speech and possible background sounds to Sarvam
for transcription, up to 8 seconds per turn. Use headphones in a private place.
Use fictional questions only. The lab saves no audio or transcripts locally.
End session stops the microphone. Requests already sent may finish.</p>
<label><input type="checkbox" id="consent"> Send my test speech to Sarvam</label></article>"""),
            (r"Press Prepare voice, then Start microphone\.", "Check the box and press Start microphone."),
            (r"<p>Wear headphones\. This isolated test.*?</p>", ""),
            (r"<p>To switch languages.*?</p>", ""),
            (r"<p>Optional preparation.*?</p>", ""),
            (r"Other languages use the original lab voices\.", ""),
            (r'<select id="lang">.*?</select>', '<select id="lang"><option value="te">తెలుగు</option></select>'),
            (r'<button id="prepare">', '<button hidden disabled id="prepare">'),
        ]
        for pattern, replacement in changes:
            page, count = re.subn(pattern, lambda _: replacement, page)
            if count != 1:
                raise RuntimeError("Unexpected lab page")
        return page


if __name__ == "__main__":
    marker = lab.ROOT / "tmp/voice-study/stt1/live-approval-30.reserved"
    if sys.argv[1:] != ["--approved-live-30"] or marker.exists() or sys.stdin.isatty():
        raise SystemExit("No unused trial")
    key = sys.stdin.readline(512).strip()
    if not re.fullmatch(r"[!-~]{12,500}", key):
        raise SystemExit("Unavailable credential")
    lab.serve(True, trial=Trial(key, marker))
