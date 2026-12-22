"""Offline listening study for the verified synthetic Day 86 Telugu clips."""
import ctypes
import hashlib
import io
import json
import secrets
import struct
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp/day86"
OUTPUT = ROOT / "tmp/day87"
BLOCK = 160  # 10 ms at 16 kHz
PEAK = 64


def guard():
    state = ctypes.create_string_buffer(64)
    state[0] = 64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(state):
        raise OSError("Cannot check available memory")
    values = struct.unpack("II7Q", state)
    ram, commit = (values[i] / 2**30 for i in (3, 5))
    if ram < 2.5 or commit < 5:
        raise SystemExit(f"Insufficient memory ({ram:.2f} RAM, {commit:.2f} commit GiB)")


def internal_gaps(samples):
    start = None
    heard = False
    for pos in range(0, len(samples) - BLOCK + 1, BLOCK):
        if max(map(abs, samples[pos:pos + BLOCK])) > PEAK:
            if start is not None and pos - start >= 30 * BLOCK:
                yield start, pos
            start = None
            heard = True
        elif heard and start is None:
            start = pos


def shorten(samples):
    """Leave at least 240 ms and cut no more than 120 ms per internal gap."""
    result, edits = [], []
    cursor = 0
    fade = 80
    for start, end in internal_gaps(samples):
        blocks = (end - start) // BLOCK
        cut = min(12, blocks - 24, blocks // 4) * BLOCK
        left = (start + end - cut - fade) // 2
        result.extend(samples[cursor:left])
        for j in range(fade):
            a, b = samples[left + j], samples[left + cut + j]
            result.append(round((a * (fade - 1 - j) + b * j) / (fade - 1)))
        cursor = left + cut + fade
        edits.append((start // 16, blocks * 10, cut // 16))
    result.extend(samples[cursor:])
    return result, edits


def read_audio(data):
    with wave.open(io.BytesIO(data)) as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            raise ValueError("Unexpected WAV format")
        count = wav.getnframes()
        return list(struct.unpack(f"<{count}h", wav.readframes(count)))


def render():
    guard()
    hashes = {name: digest for name, _, digest in json.loads(
        (SOURCE / "verified.json").read_text("utf8")
    )}
    run = OUTPUT / secrets.token_hex(5)
    run.mkdir(parents=True)
    trials = []
    rng = secrets.SystemRandom()
    for model, sex in [("venkatesh", "Male"), ("syspin", "Female")]:
        order = []
        for i in range(1, 11):
            guard()
            path = SOURCE / "audio" / model / f"te-{i}.wav"
            original = path.read_bytes()
            if hashlib.sha256(original).hexdigest() != hashes[path.relative_to(ROOT).as_posix()]:
                raise ValueError("Source hash mismatch")
            samples = read_audio(original)
            changed, edits = shorten(samples)
            if not edits:
                continue
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(struct.pack(f"<{len(changed)}h", *changed))
            candidate = buffer.getvalue()
            if read_audio(candidate) != changed or len(samples) - len(changed) != sum(
                e[2] * 16 for e in edits
            ):
                raise ValueError("Invalid candidate")
            versions = [original, candidate]
            # Balance presentation order within each voice in randomized blocks.
            if not order:
                order = rng.sample([0, 1], k=2)
            swap = order.pop()
            key = len(trials) + 1
            for index, label in enumerate("AB"):
                (run / f"{key}-{label}.wav").write_bytes(versions[index ^ swap])
            trials.append(dict(id=key, voice=sex, topic=i, edits=edits, original="AB"[swap]))
    if not trials:
        raise ValueError("No eligible clips")
    (run / "key.json").write_text(json.dumps(trials), "utf8")
    topics = ["Introduction", "Fees", "Course correction", "Clarification", "Schedule",
              "Weekend classes", "Tea break", "Complaint", "Refund", "Human assistance"]
    public = [[t["id"], t["voice"], topics[t["topic"] - 1]] for t in trials]
    template = (ROOT / "docs/day-87-listen.html").read_text("utf8")
    page = template.replace("/*TRIALS*/[]", json.dumps(public)).replace("RUN_ID", run.name)
    (OUTPUT / "Listen.html").write_text(page, "utf8")
    print(run.name, len(trials), "pairs", sum(len(t["edits"]) for t in trials), "edits")


if __name__ == "__main__":
    render()
