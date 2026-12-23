"""Descriptive signal statistics, never a substitute for human ratings."""
import json
import wave
from pathlib import Path
from statistics import median

import numpy as np


def measure(pcm):
    # Non-overlapping 40 ms windows, voiced candidate range 70-380 Hz.
    pitches = []
    for offset in range(0, len(pcm)-639, 640):
        frame = pcm[offset:offset+640].astype(float)
        frame -= frame.mean()
        if np.sqrt(np.mean(frame**2)) < 0.015:
            continue
        window = frame * np.hanning(640)
        values = np.correlate(window, window, mode="full")[639:]
        peaks = np.flatnonzero((values[1:-1] >= values[2:]) &
                               (values[1:-1] > values[:-2])) + 1
        candidates = [lag for lag in peaks if 42 <= lag <= 229 and values[lag] > .35*values[0]]
        if candidates:
            pitches.append(16000 / max(candidates, key=lambda lag: values[lag]))
    gaps = []
    start = None
    for i in range(0,len(pcm)-159,160):
        if np.max(np.abs(pcm[i:i+160])) <= 64/32768:
            if start is None:
                start = i
        else:
            if start and i-start>=1600:
                gaps.append((i-start)/16)
            start = None
    return dict(voiced_windows=len(pitches),
                median_f0_hz=round(median(pitches),1) if pitches else None,
                f0_iqr_hz=round(float(np.percentile(pitches,75)-np.percentile(pitches,25)),1)
                if pitches else None,
                quiet_gaps_ms=gaps, duration_s=len(pcm)/16000)


if __name__ == "__main__":
    from day88_bench import OUT, LAB
    import sys
    sys.path.insert(0,str(LAB/"run22"))
    import diagnostics as d
    d.flags()
    results = {}
    for p in sorted(OUT.glob("*/*.wav")):
        d.guard(True)
        with wave.open(str(p)) as w:
            assert w.getnchannels()==1 and w.getframerate()==16000 and w.getsampwidth()==2
            data=np.frombuffer(w.readframes(w.getnframes()),"<i2").astype(float)/32768
        results[p.parent.name+"/"+p.stem]=measure(data)
    (OUT.parent/"acoustics.json").write_text(json.dumps(results),"utf8")
    print(len(results), "signal checks")
