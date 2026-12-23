"""Package verified offline clips, or score a saved Day 88 listening review."""
import hashlib
import json
import re
import secrets
import sys
import wave
from pathlib import Path

from day88_telugu import CASES
from day87_score import summarize

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp/day88"


def package(followup=False):
    cases = CASES
    inputs = OUT
    if followup:
        from day88_followup import CASES as cases
        inputs = OUT / "followup"

    records = json.loads((inputs / "scores.json").read_text("utf8"))
    hashes = {r["key"]: r["sha"] for r in records}
    if len(records) != 24 or len(set(hashes.values())) != 24:
        raise ValueError("Expected 24 verified, unique clips")
    run = secrets.token_hex(5)
    folder = OUT / run
    folder.mkdir()
    order = {name: secrets.SystemRandom().sample("AAABBB", 6) for name in ("Male", "Female")}
    key = []
    for index, (topic, _, _, _) in enumerate(cases, 1):
        for name, model in (("Male", "venkatesh"), ("Female", "syspin")):
            label = order[name].pop()
            trial = len(key) + 1
            key.append(dict(id=trial, voice=name, topic=topic, original=label))
            for version in "AB":
                variant = "base" if version == label else "pace"
                stem = f"{index}-{variant}"
                source = inputs / "audio" / model / (stem + ".wav")
                data = source.read_bytes()
                if hashlib.sha256(data).hexdigest() != hashes[model + "-" + stem]:
                    raise ValueError("Source differs from scored audio")
                with wave.open(str(source)) as audio:
                    if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                        raise ValueError("Unexpected audio format")
                (folder / f"{trial}-{version}.wav").write_bytes(data)
    (folder / "key.json").write_text(json.dumps(key), "utf8")
    template = (ROOT / "docs/day-88-listen.html").read_text("utf8")
    player = (ROOT / "scripts/day88_playback.js").read_text("utf8")
    cases = json.dumps([case[:3] for case in cases]).replace("<", r"\u003c")
    page = template.replace("/*PLAYER*/", player).replace("/*CASES*/[]", cases)
    mic = (ROOT / "scripts/day88_microphone.js").read_text("utf8")
    page = page.replace("/*MIC*/", mic)
    filename = "Followup.html" if followup else "Listen.html"
    (OUT / filename).write_text(page.replace("RUN_ID", run), "utf8")
    print("Prepared 12 pairs", run)


def score(path):
    review = json.loads(path.read_text("utf-8-sig"))
    run = review["run"]
    if not isinstance(run, str) or not re.fullmatch("[a-f0-9]{10}", run):
        raise ValueError("Invalid run")
    key = json.loads((OUT / run / "key.json").read_text("utf8"))
    counts = summarize(key, review["picks"])
    for totals in counts.values():
        totals["adjusted pace"] = totals.pop("shortened", 0)
    return counts


if __name__ == "__main__":
    if sys.argv[1:] == ["package"]:
        package()
    elif sys.argv[1:] == ["followup"]:
        package(followup=True)
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        print(json.dumps(score(Path(sys.argv[2])), indent=2))
    else:
        raise SystemExit("Expected package, followup or score REVIEW.json")
