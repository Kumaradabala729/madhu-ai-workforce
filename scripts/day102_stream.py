"""Offline Exotel-format fixtures only. No socket, credentials or account access."""
import base64
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day101_call import Format, Rehearsal


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("Duplicate field")
        result[name] = value
    return result


class FixtureStream:
    """One synthetic stream. The harness supplies speech boundaries and pacing."""

    def __init__(self, label, fmt=Format.PCM8):
        if fmt not in (Format.PCM8, Format.PCM16) or not re.fullmatch("[a-z0-9]{1,24}", label):
            raise ValueError("Unsupported fixture")
        self.sid = "mock-stream-" + label
        self.call_id = "mock-call-" + label
        self.call = Rehearsal(fmt)
        self.phase = "new"
        self.sequence = 0
        self.chunks = 0
        self.timestamp = None
        self._speech_frames = 0
        self._sent = 0
        self.pending = None
        self._mark_at = 0
        self.clears = 0
        self.confirmed = 0

    def close(self):
        self.pending = None
        self.call.disconnect()
        self.phase = "closed"

    def accept(self, raw):
        """Reject malformed frames without echoing payloads or caller metadata."""
        try:
            if type(raw) is not str or not 1 <= len(raw) <= 4096 or self.phase == "closed":
                raise ValueError
            data = json.loads(raw, object_pairs_hook=_unique)
            if type(data) is not dict:
                raise ValueError
            self._event(data)
        except (ValueError, KeyError, TypeError, RuntimeError):
            self.close()
            raise ValueError("Rejected stream event") from None

    def _event(self, data):
        event = data["event"]
        if self.phase == "new":
            if data != {"event":"connected"}:
                raise ValueError
            self.phase = "connected"
            return
        if data["stream_sid"] != self.sid:
            raise ValueError
        if event == "mark":
            if self.phase != "active" or "sequence_number" in data:
                raise ValueError
            name = data["mark"]["name"]
            if not isinstance(name, str) or not re.fullmatch(r"play-[1-9][0-9]{0,5}", name):
                raise ValueError
            # A delayed echo after clear must never confirm newer audio.
            if name == self.pending:
                self.pending = None
                self.confirmed += 1
            return
        if data["sequence_number"] != str(self.sequence+1) or self.sequence >= 16000:
            raise ValueError
        self.sequence += 1
        if self.phase == "connected":
            if event != "start":
                raise ValueError
            start = data["start"]
            fmt = start["media_format"]
            if (start["stream_sid"] != self.sid or start["call_sid"] != self.call_id
                    or start["account_sid"] != "mock-account" or fmt["encoding"] != "base64"
                    or fmt["sample_rate"] != str(self.call.fmt.value[0])
                    or fmt["bit_rate"] != "128kbps"):
                raise ValueError
            self.phase = "active"
            return
        if event == "stop":
            stop = data["stop"]
            if (stop["call_sid"] != self.call_id or stop["account_sid"] != "mock-account"
                    or type(stop["reason"]) is not str):
                raise ValueError
            self.close()
            return
        if self.phase != "active":
            raise ValueError
        if event == "dtmf":
            # Ignore keypad information entirely, including the digit.
            if type(data["dtmf"]) is not dict:
                raise ValueError
            return
        if event != "media":
            raise ValueError
        media = data["media"]
        if (self.chunks >= 15000 or media["chunk"] != str(self.chunks + 1)
                or not re.fullmatch(r"[0-9]{1,9}", media["timestamp"])):
            raise ValueError
        timestamp = int(media["timestamp"])
        if self.timestamp is not None and timestamp != self.timestamp+20:
            raise ValueError
        payload = media["payload"]
        packet = base64.b64decode(payload, validate=True)
        if len(packet) != self.call.fmt.frame_bytes or base64.b64encode(packet).decode() != payload:
            raise ValueError
        self.timestamp = timestamp
        self.chunks += 1
        # A rehearsal watchdog based on incoming media time, not wall time.
        if self.pending and self.chunks - self._mark_at >= 100:
            raise ValueError
        self._validated_packet(packet)

    def _validated_packet(self, packet):
        if self.call.state == "receiving":
            self.call.receive(self._speech_frames, packet)
            self._speech_frames += 1

    def _send(self, event, **fields):
        return json.dumps(dict(event=event, stream_sid=self.sid, **fields), separators=(",",":"))

    def _active(self):
        if self.phase != "active":
            raise RuntimeError("Inactive stream")

    def answer(self, frames):
        self._active()
        self.call.answer(frames)

    def send_audio(self):
        """Offer up to 100 ms per tick. At most one unconfirmed chunk."""
        self._active()
        if self.pending or self.call.state != "playing":
            return ()
        frames = []
        while self.call.state == "playing" and len(frames) < 5:
            frames.append(self.call.play())
        self._sent += 1
        self.pending = "play-" + str(self._sent)
        self._mark_at = self.chunks
        payload = base64.b64encode(b"".join(frames)).decode("ascii")
        return (self._send("media", media={"payload":payload}),
                self._send("mark", mark={"name":self.pending}))

    def speech_start(self):
        self._active()
        self.call.speech_start()
        if self.pending:
            self.pending = None
            self.clears += 1
            return (self._send("clear"),)
        return ()

    def finish_turn(self):
        self._active()
        try:
            return self.call.finish_turn()
        except Exception:
            self.close()
            raise

    def reply(self, ticket, frames):
        self._active()
        self.call.reply(ticket, frames)

    def stop(self):
        self._active()
        self.pending = None
        self.call.disconnect()
        self.phase = "stopping"
        return self._send("stop")
