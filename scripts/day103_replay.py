"""Offline WSS test with synthetic Telugu callers and verified Kavitha replies."""
import asyncio
import base64
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day103_wss import Caller, Format, loopback
from day103_exotel import Progress, session
import day101_replay as prior


def clip_bank(fmt):
    clips = prior.lab.kavitha_resources(prior.ROOT / "tmp/voice-study")
    return {name.removeprefix("clip/"): prior.encode(prior.raw(data, 24000), 24000, fmt)
            for name, data in clips.items()}


def warm_local(worker, guard):
    """Check the offline model on a verified synthetic fixture before opening a line."""
    if type(worker) is not prior.lab.Recognizer or worker.engine is not None:
        raise ValueError("Only the local recognizer can be warmed")
    guard(True)
    source = prior.fixtures.read_clip("syspin-stop", prior.fixtures.CASES["stop"][0])
    start = time.monotonic_ns()
    result = worker((prior.raw(source, 16000), "te", "unknown", 1))
    guard(True)
    if result.get("route") != "stop" or "failure" in result:
        raise RuntimeError("Local stop check failed")
    return (time.monotonic_ns() - start) // 1_000_000


async def conversation(fmt, bank, requests, worker, *, progress=None):
    caller = Caller("phone", fmt)
    caller.sid = "MZsynthetic103"
    caller.metadata = {"account_sid":"test_account", "call_sid":"CAsynthetic103"}
    report = {}
    routes = []

    def recognize(item):
        result = worker(item)
        routes.append(result.get("route", result.get("failure")))
        print("Detected turn", item[3], len(item[0])//32, "ms", routes[-1], flush=True)
        return result

    async def handler(ws):
        report.update(await session(ws, "test_account", fmt, bank, recognize, progress=progress))

    async with loopback(handler) as trial:
        async with trial.client() as ws:
            async def read():
                # Phone lines keep sending silence during recognition and playback.
                async with asyncio.timeout(16):
                    while True:
                        try:
                            msg = json.loads(await asyncio.wait_for(ws.recv(), .2))
                            break
                        except TimeoutError:
                            for _ in range(10):
                                await ws.send(caller.packet(bytes(fmt.frame_bytes)))
                if msg["stream_sid"] != caller.sid:
                    raise ValueError("Changed stream")
                return msg

            async def playback(key, interrupt=False):
                frames = bank[key]
                for i in range(0, len(frames), 5):
                    msg = await read()
                    if msg["event"] != "media" or base64.b64decode(
                            msg["media"]["payload"], validate=True) != b"".join(frames[i:i+5]):
                        raise RuntimeError("Unexpected reply audio")
                    mark = await read()
                    if mark["event"] != "mark":
                        raise RuntimeError("Playback marker missing")
                    if interrupt:
                        return mark
                    await ws.send(json.dumps(mark))

            await ws.send('{"event":"connected"}')
            await ws.send(caller.start())
            await playback("kavitha-welcome")
            delayed = None
            replies = ["kavitha-fee", "kavitha-repair", "kavitha-empathy", None]
            for i, (frames, reply) in enumerate(zip(requests, replies, strict=True)):
                silence = bytes(fmt.frame_bytes)
                for frame in (silence,)*10 + frames + (silence,)*22:
                    await ws.send(caller.packet(frame))
                if delayed:
                    if (await read())["event"] != "clear":
                        raise RuntimeError("Interruption missed")
                    await ws.send(json.dumps(delayed))
                if reply:
                    delayed = await playback(reply, interrupt=i == 2)
                else:
                    if (await read())["event"] != "stop":
                        raise RuntimeError("Spoken stop missed")
                    await ws.send(caller.stop())
            await asyncio.wait_for(ws.wait_closed(), 4)
            if ws.close_code != 1000 or report.get("turns") != 4 or report["clears"] != 1:
                raise RuntimeError("Call incomplete")
    return report, routes


def main():
    import diagnostics as d
    os.chdir(prior.ROOT)
    d.flags()
    d.guard(True)
    worker = prior.lab.Recognizer(True)
    try:
        for fmt in (Format.PCM8, Format.PCM16):
            d.guard(True)
            bank = clip_bank(fmt)
            requests = [prior.encode(audio, 16000, fmt) for _, audio in prior.caller_audio()]
            progress = Progress()
            report, routes = asyncio.run(conversation(fmt, bank, requests, worker, progress=progress))
            print("First/slowest reply ms", progress.first_reply_ms, progress.slowest_reply_ms)
            print(fmt.name, report, routes, flush=True)
            if routes != ["python_fee", "fee_unavailable", "payment_concern", "stop"]:
                raise RuntimeError("Unexpected speech route")
    finally:
        worker.close()
        d.flags()
        d.guard(True)


if __name__ == "__main__":
    main()
