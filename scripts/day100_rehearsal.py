"""Offline loopback rehearsal with scripted transcripts and simulated browser media."""
import os
from pathlib import Path
import secrets
import subprocess
import sys
import threading
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import day88_live as lab

# The Node driver independently checks routes, context and playback.
TURNS = (
    "మీరు ఎవరు?", "పైథాన్ ఫీజు ఎంత?", "మరి జావా?", "ఒక్కేసారి అంత కట్టడం కష్టమండి",
    "వద్దు", "నాకు coding కొత్త", "Java course fee", "మరి పైథాన్?", "వాయిదాల్లో కట్టొచ్చా?",
    "ఇక చాలు", "పైథాన్ అంటే పామే కదా హాహా", "ఆపండి",
)


class Scripted:
    def __init__(self, rounds):
        self.lines = iter(TURNS * rounds)

    def transcribe(self, request, *, audio_metadata):
        if request.language != "te" or not 0.25 <= audio_metadata.duration_seconds <= 8:
            raise ValueError("Unexpected input")
        return SimpleNamespace(text=next(self.lines))


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "tmp/day85/run22"))
    import diagnostics as d
    d.flags()
    d.guard(True)
    rounds = 20
    with lab.LabServer(("127.0.0.1", 0), lab.Handler) as server:
        server.host = "127.0.0.1:" + str(server.server_port)
        server.prefix = "/" + secrets.token_hex(24) + "/"
        server.nonce = secrets.token_hex(16)
        server.files = lab.kavitha_resources(ROOT / "tmp/voice-study")
        server.recognize = lab.Recognizer(True, Scripted(rounds))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            subprocess.run(["node", "scripts/day100_rehearsal.cjs", str(rounds)],
                           input=("http://" + server.host + server.prefix).encode(),
                           timeout=100, check=True)
        finally:
            server.shutdown()
            thread.join()
            server.recognize.close()
    d.guard(True)
    d.flags()


if __name__ == "__main__":
    main()
