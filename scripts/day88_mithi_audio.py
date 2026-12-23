"""Validate local Mithi Tiny output and make 16 kHz copies for matched recognition."""
from pathlib import Path
import hashlib
import json
import wave
import sys

from day88_cases import trials
from day88_bench import OUT, LAB


def prepare():
    sys.path.insert(0, str(LAB / "run22"))
    import diagnostics as d
    import av
    import numpy as np
    d.flags()
    src = OUT.parent / "mithi"
    for name in ("charvi", "satvik"):
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        for lang in ("te", "mix"):
            rows = []
            for key, _, _, rate in trials(lang):
                if rate not in (1, .95):
                    continue
                d.guard(True)
                stem = name + "-" + key
                record = json.loads((src / (stem+".json")).read_text())
                pcm = (src / (stem+".pcm")).read_bytes()
                if record["key"] != key or record["voice"] != name or record["rate"] != rate:
                    raise ValueError("Mismatched sample")
                x = np.frombuffer(pcm, "<i2").astype("float32") / 32768
                if (not .1 < len(x)/24000 < 30 or not .001 < np.sqrt(np.mean(x*x)) < .9
                        or np.mean(np.abs(x) > .999) >= .01):
                    raise ValueError("Invalid signal " + stem)
                frame = av.AudioFrame.from_ndarray(x[None, :], format="flt", layout="mono")
                frame.sample_rate = 24000
                convert = av.AudioResampler(format="s16", layout="mono", rate=16000)
                data = b"".join(f.to_ndarray().astype("<i2").tobytes()
                                for f in convert.resample(frame) + convert.resample(None))
                if abs(len(data)/32000 - len(x)/24000) > .001:
                    raise ValueError("Resample mismatch")
                path = folder / (key + ".wav")
                with wave.open(str(path), "wb") as w:
                    w.setparams((1, 2, 16000, 0, "NONE", ""))
                    w.writeframes(data)
                audio = path.read_bytes()
                d.validate_wav_audio(audio, configuration=d.settings)
                rows.append(dict(id=key, stage="tts", voice=name, rate=rate, ok=True,
                                 cold=False, ms=record["complete"], first_ms=record["first"],
                                 rtf=record["complete"]*24/len(x), duration=len(x)/24000,
                                 sha=hashlib.sha256(audio).hexdigest()))
            (folder / f"tts-{lang}.jsonl").write_text(
                "".join(json.dumps(x)+"\n" for x in rows), "utf8")
            print(name, lang, len(rows))
    d.flags()


if __name__ == "__main__":
    prepare()
