"""Guarded offline caller tests. Synthetic voice fixtures only."""
import asyncio
import os
from pathlib import Path
from random import Random
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day103_replay import Format, Progress, clip_bank, conversation, prior, warm_local


def background(frame, rng):
    values = struct.unpack("<%dh" % (len(frame)//2), frame)
    return struct.pack("<%dh" % len(values), *(
        min(32767, max(-32768, x + rng.randint(-80,80))) for x in values))


def main():
    import diagnostics as d
    os.chdir(prior.ROOT)
    os.environ["HF_HUB_OFFLINE"] = "1"
    d.flags()
    d.guard(True)
    worker = prior.lab.Recognizer(True)
    failures = 0
    try:
        print("Offline stop preflight ms", warm_local(worker,d.guard))
        for fmt in (Format.PCM8, Format.PCM16):
            d.guard(True)
            bank = clip_bank(fmt)
            requests = [prior.encode(audio, 16000, fmt) for _, audio in prior.caller_audio()]
            for condition in ("clean", "low_noise"):
                d.guard(True)
                rng = Random(105)
                inputs = requests if condition == "clean" else [
                    tuple(background(frame,rng) for frame in turn) for turn in requests]
                progress = Progress()
                try:
                    _, routes = asyncio.run(conversation(fmt, bank, inputs, worker, progress=progress))
                    if routes != ["python_fee","fee_unavailable","payment_concern","stop"]:
                        raise RuntimeError("Unexpected routes")
                except (TimeoutError, RuntimeError, ValueError, OSError) as exc:
                    failures += 1
                    print("FAILED", fmt.name, condition, type(exc).__name__, progress)
                else:
                    print("PASS", fmt.name, condition, progress)
    finally:
        worker.close()
        d.flags()
        d.guard(True)
    if failures:
        raise SystemExit(f"{failures} scenarios failed")


if __name__ == "__main__":
    main()
