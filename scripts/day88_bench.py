"""Offline serial benchmark. Uses the isolated laptop's verified Day 85 runtime."""
import ctypes
import gc
import hashlib
import io
import json
import os
import re
import struct
import sys
import time
import unicodedata
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "tmp/day85"
OUT = ROOT / "tmp/day88/bench"
sys.path.insert(0, str(ROOT / "scripts"))
from day88_cases import trials


def resource_peak():
    counters = ctypes.create_string_buffer(80)
    counters[0] = 80
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(-1), counters, 80):
        raise OSError("Missing Windows process counters")
    return round(struct.unpack_from("Q", counters, 8)[0] / 1048576, 2)


def words(text):
    return "".join(c if c.isalnum() or unicodedata.category(c).startswith("M")
                   else " " for c in unicodedata.normalize("NFC", text).casefold()).split()


def error_counts(ref, heard, entity, distance):
    a, b = words(ref), words(heard)
    letters = "".join(a)
    target = words(entity)
    if not target or not any(a[i:i+len(target)] == target for i in range(len(a))):
        raise ValueError("Missing reference entity")
    return dict(characters=len(letters), edits=distance(letters, "".join(b)), words=len(a),
                word_errors=distance(a, b),
                entity_hit=any(b[i:i+len(target)] == target for i in range(len(b))))


def piper(d):
    import numpy as np
    import onnxruntime as ort
    from app.services.voice_providers.syspin_provider import _convert
    folder = LAB / "care"
    path = folder / "te_IN-venkatesh-medium.onnx"
    for suffix, digest in [
        ("", "dfaa5b7833cd48d946f3fe18c9c934aaa4e8590aac6922fddf34783a694c3c87"),
        (".json", "59bad556763d1f24b3434201d7bdee275bb1a70db3e1c65d38e6c3d39b224343"),
    ]:
        if hashlib.sha256(Path(str(path)+suffix).read_bytes()).hexdigest() != digest:
            raise ValueError("Piper integrity failure")
    sys.path.insert(0, str(folder / "runtime"))
    from piper_tts import PiperVoice, SynthesisConfig
    ort.set_seed(88)
    model = PiperVoice.load(path, use_cuda=False)

    def render(text, rate):
        parts = []
        for chunk in model.synthesize(text, syn_config=SynthesisConfig(
                length_scale=model.config.length_scale / rate)):
            d.guard()
            if chunk.sample_rate != 22050:
                raise ValueError("Unexpected rate")
            if parts:
                parts.append(np.zeros(2756, dtype="float32"))
            parts.append(np.frombuffer(chunk.audio_int16_bytes, "<i2").astype("float32") / 32768)
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", ""))
            wav.writeframes(_convert(np.concatenate(parts)[None, :], 16000))
        return output.getvalue()
    return render


def run(stage, voice, language):
    if not __debug__ or stage not in ("tts", "stt") or voice not in ("venkatesh", "syspin", "charvi", "satvik"):
        raise ValueError("Unexpected job")
    if language not in ("te", "mix", "hi", "en") or (voice == "venkatesh" and language in ("hi","en")):
        raise ValueError("Unsupported language")
    if voice in ("charvi", "satvik") and (stage != "stt" or language not in ("te", "mix")):
        raise ValueError("Mithi synthesis uses the separate offline worker")
    os.chdir(ROOT)
    sys.path.insert(0, str(LAB / "run22"))
    import diagnostics as d
    import numpy as np
    d.flags()
    d.guard(True)
    lang = "te" if language == "mix" else language
    folder = OUT / voice
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stage}-{language}.jsonl"
    prior = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    done = {r["id"]: r for r in prior if r.get("ok")}
    cold = True
    model = None
    jobs = list(trials(language))
    if voice in ("charvi", "satvik"):
        jobs = [j for j in jobs if j[-1] in (1, .95)]
    if stage == "stt":
        known = {r["id"]: r["sha"] for r in map(json.loads,
                 (folder / f"tts-{language}.jsonl").read_text().splitlines()) if r["ok"]}
    for key, text, entity, rate in jobs:
        audio_file = folder / (key + ".wav")
        if key in done:
            if hashlib.sha256(audio_file.read_bytes()).hexdigest() != done[key]["sha"]:
                raise ValueError("Previous file mismatch")
            continue
        free = d.guard(True)
        d.flags()
        row = dict(id=key, stage=stage, voice=voice, rate=rate, cold=cold, free=free, ok=False)
        if stage == "stt":
            if key not in known:
                raise ValueError("TTS incomplete")
            data = audio_file.read_bytes()
            row["sha"] = hashlib.sha256(data).hexdigest()
            if row["sha"] != known[key]:
                raise ValueError("Unverified sample")
            meta = d.validate_wav_audio(data, configuration=d.settings)
        cpu = time.process_time()
        start = time.perf_counter()
        try:
            if model is None:
                if stage == "stt":
                    model, cfg = d.stt(lang)
                elif voice == "venkatesh":
                    model = piper(d)
                else:
                    cfg = d.Settings.model_validate(dict(d.settings.model_dump(),
                        voice_enabled=True, voice_tts_enabled=True))
                    model = d.create_tts_provider(cfg, builder=d.build_syspin_provider)
            if stage == "tts":
                if voice == "venkatesh":
                    data = model(text, rate)
                else:
                    data = model.synthesize(d.TTSRequest(
                        language=lang, text=text, speaking_rate=rate)).audio_data
            else:
                response = model.transcribe(d.STTRequest(audio_data=data,
                    language=lang, include_timestamps=False), audio_metadata=meta)
            elapsed = time.perf_counter() - start
            row.update(ms=elapsed*1000, cpu_pct=100*(time.process_time()-cpu)/elapsed/os.cpu_count())
            d.guard()
            if stage == "tts":
                meta = d.validate_wav_audio(data, configuration=d.settings)
                with wave.open(io.BytesIO(data)) as wav:
                    x = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(float)/32768
                    assert len(x) == wav.getnframes() == meta.frame_count
                    assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (16000,2,1)
                rms = float(np.sqrt(np.mean(x*x)))
                assert .001 < rms < .9 and np.mean(abs(x)>.999)<.01
                row.update(sha=hashlib.sha256(data).hexdigest(), rms=rms)
                audio_file.write_bytes(data)
            else:
                row.update(error_counts(text, response.text, entity, d.dist))
            row.update(ok=True, duration=meta.duration_seconds, rtf=elapsed/meta.duration_seconds)
        except Exception as exc:
            row.update(failure=type(exc).__name__, elapsed_ms=(time.perf_counter()-start)*1000)
        row["peak_mib"] = resource_peak()
        with path.open("a", encoding="utf8") as log:
            log.write(json.dumps(row)+"\n")
        if not row["ok"]:
            raise RuntimeError(f"{key}: {row['failure']}")
        d.flags()
        d.guard()
        cold = False
    del model
    gc.collect()
    print(stage, voice, language, len(jobs), d.guard(), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
