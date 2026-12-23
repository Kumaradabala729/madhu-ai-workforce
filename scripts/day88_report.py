"""Aggregate offline measurements without logging text, identities or waveforms."""
import json
import math
import statistics
from pathlib import Path

LAB = Path(__file__).resolve().parents[1] / "tmp/day88"


def stats(items):
    x = sorted(items)
    if not x:
        return {"n": 0}
    percentiles = {f"p{p}": x[math.ceil(p * len(x) / 100) - 1]
                   for p in (90, 95, 99) if p != 99 or len(x) >= 100}
    values = dict(min=min(x), mean=statistics.mean(x), median=statistics.median(x),
                  max=max(x), sd=statistics.pstdev(x), **percentiles)
    return dict(n=len(x), **{k: round(v, 4) for k, v in values.items()})


def group(rows):
    ok = [r for r in rows if r["ok"]]
    def rate(k):
        return round(k / len(rows), 5) if rows else None
    result = {
        "attempts": len(rows), "failure_rate": rate(len(rows)-len(ok)),
        "timeout_rate": rate(sum("timeout" in r.get("failure", "").lower() for r in rows)),
        "ms": stats(r["ms"] for r in ok), "rtf": stats(r["rtf"] for r in ok),
        "first_chunk_ms": stats(r["first_ms"] for r in ok if "first_ms" in r),
        "duration_s": stats(r["duration"] for r in ok),
        "peak_process_mib": max((r["peak_mib"] for r in rows if "peak_mib" in r), default=None),
        "cpu_percent": stats(r["cpu_pct"] for r in ok if "cpu_pct" in r),
    }
    if ok and "words" in ok[0]:
        def total(k):
            return sum(r[k] for r in ok)
        result.update(cer=round(total("edits")/total("characters"), 5),
                      wer=round(total("word_errors")/total("words"), 5),
                      phrase_hits=total("entity_hit"), phrase_trials=len(ok),
                      misses=[r["id"] for r in ok if not r["entity_hit"]])
    return result


def build():
    table = {}
    for path in sorted((LAB / "bench").glob("*/*.jsonl")):
        name = path.parent.name + "/" + path.stem
        rows = [json.loads(line) for line in path.read_text("utf8").splitlines()]
        table[name] = {"all": group(rows)}
        for cold in (True, False):
            table[name]["cold" if cold else "warm"] = group([r for r in rows if r["cold"] == cold])
        for speed in sorted({r["rate"] for r in rows}):
            table[name][str(speed)] = group([r for r in rows if r["rate"] == speed])
        for size, lo, hi in [("short",0,3),("medium",3,5),("long",5,math.inf)]:
            table[name][size] = group([r for r in rows if lo <= r.get("duration",-1) < hi])
    for model in ("venkatesh", "syspin", "satvik", "charvi"):
        for stage in ("tts", "stt"):
            files = [LAB / "bench" / model / f"{stage}-{lang}.jsonl" for lang in ("te", "mix")]
            if all(path.is_file() for path in files):
                matched = [r for path in files for r in map(json.loads, path.read_text("utf8").splitlines())
                           if r["rate"] in (1, .95)]
                table[f"matched/{model}/{stage}"] = group(matched)
    for path in LAB.glob("*-turns.json"):
        turns = json.loads(path.read_text("utf8"))
        table[path.stem] = {field: stats(turn[field] for turn in turns)
                            for field in ("intent", "context", "retrieval", "total")}
    edge = LAB / "edge-stability.json"
    if edge.exists():
        data = json.loads(edge.read_text("utf8"))
        ok = [r for r in data if r.get("ok")]
        table["browser"] = {"attempts":len(data), "completed":len(ok),
                            "elapsed_ms":data[-1]["elapsed"], "released":sum(r["released"] for r in ok)}
        for field in ("playback","detector","stopped"):
            table["browser"][field] = stats(float(r[field].split()[-2]) for r in ok)
    run = LAB / "warm-run.json"
    if run.exists():
        trial = json.loads(run.read_text("utf8"))
        for cold in (True, False):
            rows = [r for r in trial["records"] if r.get("cold") is cold]
            fields = ("onsetToDetectMs", "cancelMs", "onsetToStopCommandMs", "endpointDelayMs",
                      "sttMs", "intentMs", "contextAndRouteMs", "responseMs", "playEventMs",
                      "endToPlaybackMs", "onsetToPlaybackMs")
            table["prerecorded/" + ("cold" if cold else "warm")] = {
                "attempts": len(rows), "interrupted": sum(r["interrupted"] for r in rows),
                "failed": sum(bool(r.get("failed")) for r in rows),
                **{k: stats(r[k] for r in rows if k in r) for k in fields},
            }
    return table


if __name__ == "__main__":
    summary = build()
    (LAB / "summary.json").write_text(json.dumps(summary, indent=2), "utf8")
    for name, row in summary.items():
        print(name, row["warm"]["ms"] if "warm" in row else row)
