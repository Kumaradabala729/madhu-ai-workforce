"""Offline check of a spoken clarification and independent simulated replies."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "tmp/day91/recovery"
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tmp/day85/run22")]
PROMPT = "ఏ కోర్సు ఫీజు కావాలండి? పైథాన్ కోర్సు లేదా జావా అని చెప్పండి."
CASES = {
    "python": ("పైథాన్ కోర్సు", "python_fee"),
    "java": ("జావా", "fee_unavailable"),
    "python_polite": ("పైథాన్ కోర్సు అండి", "python_fee"),
    "java_polite": ("జావా అండి", "fee_unavailable"),
    "stop": ("వద్దు", "stop"),
    "ambiguous": ("పైథాన్ లేదా జావా", "clarify"),
    "java_course_polite": ("జావా కోర్సు అండి", "fee_unavailable"),
    "java_full": ("జావా ఫీజు ఎంత?", "fee_unavailable"),
    "java_course": ("జావా కోర్సు", "fee_unavailable"),
    "python_full": ("పైథాన్ ఫీజు ఎంత?", "python_fee"),
    "python_course_full": ("పైథాన్ కోర్సు ఫీజు ఎంత అండి?", "python_fee"),
    "java_course_full": ("జావా కోర్సు ఫీజు ఎంత అండి?", "fee_unavailable"),
    "prompt_echo": (PROMPT, "clarify"),
}


def read_clip(key, text):
    data = (FOLDER / (key + ".wav")).read_bytes()
    row = json.loads((FOLDER / (key + ".json")).read_bytes())
    if row != {"text": text, "sha256": hashlib.sha256(data).hexdigest()}:
        raise ValueError("Unexpected local recording")
    return data


def render(d, voice):
    if voice == "syspin":
        cfg = d.Settings.model_validate(dict(d.settings.model_dump(),
                                             voice_enabled=True, voice_tts_enabled=True))
        provider = d.create_tts_provider(cfg, builder=d.build_syspin_provider)

        def speak(text, rate):
            return provider.synthesize(d.TTSRequest(
                language="te", text=text, speaking_rate=rate)).audio_data
    else:
        from day88_bench import piper
        speak = piper(d)
    lines = {voice+"-"+key: text for key, (text, _) in CASES.items()}
    if voice == "syspin":
        lines["prompt"] = PROMPT
    for key, text in lines.items():
        d.guard(True)
        if (FOLDER / (key+".json")).exists():
            read_clip(key, text)
            continue
        data = speak(text, 1.0)
        d.guard()
        meta = d.validate_wav_audio(data, configuration=d.settings)
        (FOLDER / (key+".wav")).write_bytes(data)
        (FOLDER / (key+".json")).write_text(json.dumps(
            {"text": text, "sha256": hashlib.sha256(data).hexdigest()}), "utf8")
        read_clip(key, text)
        print(key, round(meta.duration_seconds, 2))


def evaluate(d):
    from day88_live import Recognizer, PENDING_FEE
    server = Recognizer()
    rows = []
    try:
        for voice in ("syspin", "venkatesh"):
            for key, (text, expected) in CASES.items():
                with wave.open(io.BytesIO(read_clip(voice+"-"+key, text))) as w:
                    if w.getparams()[:3] != (1, 2, 16000):
                        raise ValueError("Unexpected PCM format")
                    pcm = w.readframes(w.getnframes())
                for mode in ("clean", "noise"):
                    d.guard(True)
                    segment = subprocess.run(["node", "scripts/day90_probe.cjs", mode],
                                             input=pcm, stdout=subprocess.PIPE,
                                             check=True, timeout=10).stdout
                    result = server((segment, "te", PENDING_FEE, len(rows)+1)) if segment else {}
                    route = result.get("route", result.get("failure", "segmentation"))
                    rows.append(dict(voice=voice, key=key, mode=mode, route=route, expected=expected))
                    if route == "memory_guard":
                        raise SystemExit("Memory guard")
                    if route == "python_fee" and expected != "python_fee":
                        raise ValueError("Unsafe course price")
                    d.guard()
    finally:
        server.close()
    (FOLDER/"results.json").write_text(json.dumps(rows, indent=2), "utf8")
    for key in CASES:
        cases = [r for r in rows if r["key"] == key]
        print(key, sum(r["route"] == r["expected"] for r in cases), "/", len(cases),
              [(r["voice"],r["mode"],r["route"]) for r in cases if r["route"] != r["expected"]])
    if any(r["route"] != r["expected"] for r in rows):
        raise SystemExit("Unresolved replies")


def main(job):
    os.chdir(ROOT)
    import diagnostics as d
    d.flags()
    d.guard(True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    if job in ("syspin", "venkatesh"):
        render(d, job)
    elif job == "evaluate":
        evaluate(d)
    elif job == "prompt":
        model, cfg = d.stt("te")
        result = d.score(model, cfg, "te", "prompt", read_clip("prompt", PROMPT),
                         PROMPT, terms=("పైథాన్ కోర్సు", "జావా"))
        if not all(result.get("term_hits") or [False]):
            raise SystemExit("Prompt needs review")
    else:
        raise ValueError("Unknown job")
    d.flags()
    d.guard()


if __name__ == "__main__":
    main(sys.argv[1])
