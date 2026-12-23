"""Recheck exact and numeric matches separately, never logging recognized text."""
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path


def fee_match(text, phrase):
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c
                   for c in unicodedata.normalize("NFC", text).casefold())
    text = text.replace("हज़ार", "हजार")
    numbers = re.findall(r"\d+(?:[,.]\d+)*", text)
    if any(n not in ("8000", "8,000", "8000.00", "8,000.00") for n in numbers):
        return "conflicting_or_other_digits"
    if numbers:
        return "numeric_8000"
    if re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text):
        return "spelled"
    return "review"


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from day88_bench import LAB, OUT
    sys.path.insert(0, str(LAB / "run22"))
    import diagnostics as d
    d.flags()
    outcomes = []
    for lang, phrase in (("hi", "आठ हजार"), ("en", "eight thousand")):
        if sys.argv[1:] != [lang]:
            continue
        d.guard(True)
        if lang == "en":
            from app.services.voice_providers.faster_whisper_provider import FasterWhisperSTTProvider
            cfg = d.Settings.model_validate(dict(d.settings.model_dump(),voice_enabled=True,voice_stt_enabled=True,voice_stt_provider="faster_whisper",voice_stt_model="base",voice_stt_device="cpu",voice_stt_compute_type="int8",voice_stt_cpu_threads=1))
            model = FasterWhisperSTTProvider(cfg)
        else:
            model, cfg = d.stt(lang)
        folder = OUT / "syspin"
        for r in map(json.loads, (folder/f"tts-{lang}.jsonl").read_text().splitlines()):
            if "-fee-" not in r["id"] or not r["ok"]:
                continue
            d.guard(True)
            data = (folder/(r["id"]+".wav")).read_bytes()
            if hashlib.sha256(data).hexdigest()!=r["sha"]:
                raise ValueError("Audio hash mismatch")
            meta = d.validate_wav_audio(data, configuration=cfg)
            result = model.transcribe(d.STTRequest(audio_data=data, language=lang,
                                      include_timestamps=False), audio_metadata=meta)
            d.guard()
            outcomes.append([r["id"], fee_match(result.text, phrase)])
            (OUT.parent/f"fee-check-{lang}.json").write_text(json.dumps(outcomes), "utf8")
        del model
        d.gc.collect()
    d.flags()
    print(outcomes)


if __name__ == "__main__":
    main()
