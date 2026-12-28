"""Local, synthetic-only evaluation. No microphone, raw transcripts or network."""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tmp/day85/run22")]


def segment(folder, index, mode):
    path = ROOT / "tmp/day88" / folder / f"{index}.wav"
    with wave.open(str(path)) as inp:
        if inp.getparams()[:3] != (1, 2, 16000):
            raise ValueError("Invalid probe audio")
        data = inp.readframes(inp.getnframes())
    return subprocess.run(
        ["node", "scripts/day90_probe.cjs", mode], input=data,
        stdout=subprocess.PIPE, check=True, timeout=10,
    ).stdout


def main():
    os.chdir(ROOT)
    import diagnostics as d
    from day88_live import Recognizer
    d.guard(True)
    d.flags()
    server = Recognizer()
    rows = []
    try:
        for mode in ("clean", "noise"):
            for folder in ("fee-probe", "fee-probe-f"):
                for index in range(6):
                    free = d.guard(True)
                    pcm = segment(folder, index, mode)
                    start = time.perf_counter()
                    result = server((pcm, "te", "unknown", len(rows)+1)) if pcm else {}
                    ms = round(1000*(time.perf_counter()-start), 1)
                    route = result.get("route", result.get("failure", "segmentation"))
                    expected = "python_fee" if index < 4 else "fee_unavailable"
                    follow = {}
                    if (route == "clarify" and result.get("metrics", {}).get("clarification")
                            == "course_unresolved"):
                        d.guard(True)
                        # Simulate a separate customer turn answering the actual
                        # course prompt. Never count it as first-turn success.
                        # Two independent replies to the same prompt. Retain
                        # the original longer answer even if the short one wins.
                        for offset, label in enumerate(("name", "with_course")):
                            d.guard(True)
                            answer = segment("fee-follow", (0 if index < 4 else 2)+offset, mode)
                            if not answer:
                                follow[label] = "segmentation"
                                continue
                            retry = server((answer, "te", "awaiting_fee_course", 100+2*len(rows)+offset))
                            follow[label] = retry.get("route", retry.get("failure"))
                            if follow[label] == "memory_guard":
                                raise SystemExit("Memory guard")
                            if follow[label] == "python_fee" and index >= 4:
                                raise ValueError("Wrong course after clarification")
                    rows.append(dict(mode=mode, folder=folder, index=index, expected=expected,
                                     route=route, follow=follow, ms=ms, before=free, after=d.guard(),
                                     cold=result.get("metrics", {}).get("cold")))
                    if route == "python_fee" and index >= 4:
                        raise ValueError("Wrong course price")
                    if result.get("failure") == "memory_guard":
                        raise SystemExit("Memory guard")
    finally:
        server.close()
    d.flags()
    out = ROOT / "tmp/day90"
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(rows, indent=2), "utf8")
    for mode in ("clean", "noise"):
        group = [r for r in rows if r["mode"] == mode]
        print(mode, sum(r["route"] == r["expected"] for r in group), len(group),
              "additional recoveries", {k: sum(r["follow"].get(k) == r["expected"] for r in group)
                                        for k in ("name", "with_course")},
              [(r["folder"], r["index"], r["route"]) for r in group if r["route"] != r["expected"]])
    warm = [r["ms"] for r in rows if r["cold"] is False]
    print("cold ms", [r["ms"] for r in rows if r["cold"]], "warm median ms",
          statistics.median(warm) if warm else None, "min free GiB",
          [min(r[key][i] for r in rows for key in ("before", "after")) for i in range(2)])
    if any(r["route"] != r["expected"] for r in rows):
        raise SystemExit("Unresolved probes")


if __name__ == "__main__":
    main()
