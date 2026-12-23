"""Build the isolated Telugu reply for a named course without a verified price."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "tmp/day88/live-replies"
KEY = "te-fee-unavailable"
TEXT = "ఆ కోర్సు ఫీజు వివరాలు ప్రస్తుతం నా దగ్గర లేవండి. మా బృందంతో మాట్లాడాలనుకుంటున్నారా?"


def load_reply():
    manifest = json.loads((FOLDER / (KEY + ".json")).read_text("utf8"))
    audio = (FOLDER / (KEY + ".wav")).read_bytes()
    if manifest != {"text": TEXT, "sha256": hashlib.sha256(audio).hexdigest()}:
        raise ValueError("Invalid local fee reply")
    return audio


def main():
    import os
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "tmp/day85/run22"))
    import diagnostics as d
    d.flags()
    d.guard(True)
    cfg = d.Settings.model_validate(dict(d.settings.model_dump(),
                                         voice_enabled=True, voice_tts_enabled=True))
    provider = d.create_tts_provider(cfg, builder=d.build_syspin_provider)
    audio = provider.synthesize(d.TTSRequest(language="te", text=TEXT, speaking_rate=1.0)).audio_data
    d.guard()
    d.flags()
    meta = d.validate_wav_audio(audio, configuration=cfg)
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / (KEY + ".wav")).write_bytes(audio)
    (FOLDER / (KEY + ".json")).write_text(json.dumps({
        "text": TEXT, "sha256": hashlib.sha256(audio).hexdigest()
    }), "utf8")
    if load_reply() != audio:
        raise ValueError("Reply verification failed")
    print(KEY, meta.duration_seconds)


if __name__ == "__main__":
    main()
