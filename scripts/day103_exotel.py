"""Development-only Exotel session. No listener, dialer, credentials or default STT."""
import asyncio
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
import re
import secrets
import struct
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day102_stream import FixtureStream, Format
from day104_care import Care
from day105_audio import EchoWindow


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
        raise ValueError("Invalid identifier")
    return value


def indian_mobile(number):
    if not isinstance(number, str) or not re.fullmatch(r"(?:\+91|91|0)?[6-9][0-9]{9}", number):
        raise ValueError("Expected an Indian mobile")
    return number[-10:]


class ExotelStream(FixtureStream):
    """Authenticate the socket first. Bind one account, call and stream on start."""
    def __init__(self, account, fmt, *, permitted_caller=None):
        super().__init__("adapter", fmt)
        self.account = identifier(account)
        self.permitted = indian_mobile(permitted_caller) if permitted_caller is not None else None
        self.wire_sequence = 0
        self.packet = None
        self.echo = EchoWindow()

    def _event(self, data):
        self.packet = None
        event = data["event"]
        if self.phase == "connected" and event == "start":
            if self.permitted and not secrets.compare_digest(
                    self.permitted, indian_mobile(data["start"]["from"])):
                raise ValueError
            self.sid = identifier(data["stream_sid"])
            self.call_id = identifier(data["start"]["call_sid"])
        if event in ("start", "stop"):
            metadata = data[event]
            if metadata["account_sid"] != self.account:
                raise ValueError
            # Discard provider metadata before passing the event to the fixture validator.
            fields = ("call_sid", "stream_sid", "media_format") if event == "start" else ("call_sid", "reason")
            data[event] = {key: metadata[key] for key in fields}
            data[event]["account_sid"] = "mock-account"
        if event not in ("connected", "mark"):
            number = data["sequence_number"]
            if not re.fullmatch(r"[1-9][0-9]{0,9}", number):
                raise ValueError
            seq = int(number)
            if ((event == "start" and seq != 1) or seq < self.wire_sequence or
                    (seq == self.wire_sequence and event != "stop")):
                raise ValueError
            self.wire_sequence = seq
            # Provider gaps are legal. Preserve strict media chunk and timestamp checks.
            data["sequence_number"] = str(self.sequence + 1)
        super()._event(data)

    def _validated_packet(self, packet):
        self.packet = self.echo.filter(packet)
        super()._validated_packet(self.packet)

    def close(self):
        self.packet = None
        self.echo.clear()
        super().close()
        self.sid = self.call_id = self.account = self.permitted = None


class Detector:
    """Initial phone thresholds for controlled tests, pending live calibration."""
    def __init__(self):
        self.history = deque(maxlen=10)
        self.loud = self.quiet = self.length = 0

    def feed(self, stream):
        frame = stream.packet
        active = sum(x*x for x, in struct.iter_unpack("<h", frame)) >= 450**2 * (len(frame)//2)
        signals = ()
        if stream.call.state != "receiving":
            self.history.append(frame)
            self.loud = self.loud + 1 if active else 0
            if self.loud < 4:
                return signals, None
            signals = stream.speech_start()
            # Only the frames after onset are inserted by FixtureStream.accept.
            for chunk in self.history:
                stream.call.receive(stream._speech_frames, chunk)
                stream._speech_frames += 1
            self.length = len(self.history)
            self.history.clear()
            self.loud = self.quiet = 0
        else:
            self.length += 1
            self.quiet = 0 if active else self.quiet + 1
        if self.quiet >= 20 or self.length >= 400:
            return signals, stream.finish_turn()
        return signals, None


@dataclass(slots=True)
class Progress:
    """Local timings and counters only. Never keep messages or identifiers."""
    opened: bool = False
    connected: bool = False
    started: bool = False
    greeting_ms: int | None = None
    first_mark_ms: int | None = None
    frames: int = 0
    turns: int = 0
    clears: int = 0
    marks: int = 0
    handoff: str = "none"
    contact_refusal: bool = False
    clarifications: int = 0
    echo_frames: int = 0
    first_reply_ms: int | None = None
    slowest_reply_ms: int | None = None


async def session(ws, account, fmt, clips, worker, *, permitted_caller=None, progress=None):
    """Run on an already authenticated socket with preverified, preencoded clips."""
    if progress is None:
        progress = Progress()
    progress.opened = True
    stream = ExotelStream(account, fmt, permitted_caller=permitted_caller)
    detector = Detector()
    care, turns = Care(), 0
    reading = pending = None
    queued = deque()

    async def send(messages):
        for message in messages:
            await ws.send(message)
            if '"event":"media"' in message:
                stream.echo.remember(message, fmt.frame_bytes)

    try:
        async with asyncio.timeout(120):
            stream.accept(await asyncio.wait_for(ws.recv(), 3))
            progress.connected = True
            stream.accept(await asyncio.wait_for(ws.recv(), 3))
            if stream.phase != "active":
                raise ValueError("Missing start")
            progress.started = True
            started = time.monotonic_ns()
            stream.answer(clips["kavitha-welcome"])
            await send(stream.send_audio())
            progress.greeting_ms = (time.monotonic_ns() - started) // 1_000_000
            while stream.phase == "active":
                if reading is None:
                    reading = asyncio.create_task(ws.recv())
                tasks = [reading] if pending is None else [reading, pending]
                done, _ = await asyncio.wait(tasks, timeout=3, return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    raise TimeoutError
                if reading in done:
                    stream.accept(reading.result())
                    reading = None
                    if stream.confirmed and progress.first_mark_ms is None:
                        progress.first_mark_ms = (time.monotonic_ns() - started) // 1_000_000
                    if stream.phase == "closed":
                        break
                    if stream.packet is not None:
                        signals, turn = detector.feed(stream)
                        await send(signals)
                        if turn:
                            if turns >= 12:
                                raise ValueError("Trial limit")
                            turns += 1
                            queued.append((*turn, turns, time.monotonic_ns()))
                # Keep recognition ordered so a later turn cannot erase a stop.
                if pending in done:
                    result = pending.result()
                    pending = None
                    stale = bool(queued) or stream.call.state != "thinking"
                    if stale and result.get("failure") not in (None, "no_speech"):
                        raise RuntimeError("Recognition unavailable")
                    if not stale or result.get("route") == "stop":
                        name = care.choose(result)
                        if name is not None:
                            if name not in clips:
                                raise ValueError("Unapproved voice")
                            stream.reply(ticket, clips[name])
                            await send(stream.send_audio())
                            elapsed = (time.monotonic_ns() - detected_at) // 1_000_000
                            if progress.first_reply_ms is None:
                                progress.first_reply_ms = elapsed
                            progress.slowest_reply_ms = max(progress.slowest_reply_ms or 0, elapsed)
                        elif care.handoff == "requested":
                            care.finish_handoff()
                    if care.stopped:
                        # Validate and discard in-flight frames until the peer's stop.
                        stream.call.disconnect()
                        await ws.send(stream._send("stop"))
                        async with asyncio.timeout(3):
                            for _ in range(151):
                                stream.accept(await reading if reading is not None else await ws.recv())
                                reading = None
                                if stream.phase == "closed":
                                    break
                            else:
                                raise ValueError("Missing stop confirmation")
                        break
                if pending is None and queued:
                    ticket, pcm, index, detected_at = queued.popleft()
                    pending = asyncio.create_task(asyncio.to_thread(
                        worker, (pcm, "te", care.topic, index)))
                await send(stream.send_audio())
        return {"turns": turns, "clears": stream.clears, "confirmed": stream.confirmed}
    finally:
        queued.clear()
        progress.contact_refusal = care.opted_out
        progress.handoff = care.handoff
        progress.clarifications = care.clarifications
        progress.echo_frames = stream.echo.suppressed
        progress.frames = stream.chunks
        progress.turns = turns
        progress.clears = stream.clears
        progress.marks = stream.confirmed
        stream.close()
        detector.history.clear()
        for task in (reading, pending):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task
