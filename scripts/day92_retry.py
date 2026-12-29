"""Prepare and check a neutral Telugu repair prompt for the offline lab."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "tmp/day92"
TEXT = "క్షమించండి. మీ ప్రశ్న ఇంకోసారి చెప్తారా?"
KEY = "te-repeat-question"


def load_reply():
    metadata = FOLDER / (KEY + ".json")
    wav = FOLDER / (KEY + ".wav")
    if not metadata.exists() and not wav.exists():
        return None
    data = wav.read_bytes()
    if json.loads(metadata.read_bytes()) != {
        "text": TEXT, "sha256": hashlib.sha256(data).hexdigest(),
    }:
        raise ValueError("Invalid local retry clip")
    return data


def main(job):
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "tmp/day85/run22"))
    import diagnostics as d
    d.flags()
    d.guard(True)
    if job == "render":
        cfg = d.Settings.model_validate(dict(d.settings.model_dump(),
                                             voice_enabled=True, voice_tts_enabled=True))
        provider = d.create_tts_provider(cfg, builder=d.build_syspin_provider)
        data = provider.synthesize(d.TTSRequest(
            language="te", text=TEXT, speaking_rate=1.0)).audio_data
        d.guard()
        meta = d.validate_wav_audio(data, configuration=cfg)
        FOLDER.mkdir(parents=True, exist_ok=True)
        (FOLDER / (KEY+".wav")).write_bytes(data)
        (FOLDER / (KEY+".json")).write_text(json.dumps({
            "text": TEXT, "sha256": hashlib.sha256(data).hexdigest()
        }), "utf8")
        if load_reply() != data:
            raise ValueError("Retry verification failed")
        print("Duration", meta.duration_seconds)
    elif job == "check":
        data = load_reply()
        if not data:
            raise ValueError("Render the local retry clip first")
        model, cfg = d.stt("te")
        result = d.score(model, cfg, "te", KEY, data, TEXT, terms=("ప్రశ్న", "ఇంకోసారి"))
        if not all(result.get("term_hits") or [False]):
            raise SystemExit("Check the recovery wording")
    else:
        raise ValueError("Use render or check")
    d.guard()
    d.flags()


if __name__ == "__main__":
    main(sys.argv[1])
