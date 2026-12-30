"""In-memory phone media rehearsal. No network, dialer, caller data or disk I/O."""
from collections import deque
from enum import Enum
from secrets import token_hex
import sys


class Format(Enum):
    PCM16 = (16000, 2)
    PCM8 = (8000, 2)
    MULAW = (8000, 1)

    @property
    def frame_bytes(self):
        rate, width = self.value
        return rate * width // 50  # 20 ms


def _audio(pcm, rate):
    import av
    frame = av.AudioFrame("s16", "mono", len(pcm)//2)
    frame.sample_rate = rate
    frame.planes[0].update(pcm)
    return frame


def _resample(pcm, rate, target):
    if rate == target:
        return pcm
    import av
    resampler = av.AudioResampler(format="s16", layout="mono", rate=target)
    frames = resampler.resample(_audio(pcm, rate)) + resampler.resample(None)
    # FFmpeg may pad a plane for alignment. Never send those extra bytes.
    return b"".join(bytes(f.planes[0])[:2*f.samples] for f in frames)


def encode(pcm, rate, fmt):
    """One finite fixture or verified reply. Pad only its final 20 ms frame."""
    if (sys.byteorder != "little" or not isinstance(fmt, Format) or type(rate) is not int
            or rate not in (16000, 24000) or type(pcm) is not bytes or len(pcm)%2
            or not rate//25 <= len(pcm) <= 2*rate*30):
        raise ValueError("Invalid mono PCM")
    data = _resample(pcm, rate, fmt.value[0])
    size = fmt.value[0] * 2 // 50
    data += bytes(-len(data) % size)
    if fmt is Format.MULAW:
        import av
        codec = av.CodecContext.create("pcm_mulaw", "w")
        codec.sample_rate, codec.layout, codec.format = 8000, "mono", "s16"
        packets = codec.encode(_audio(data, 8000)) + codec.encode(None)
        data = b"".join(bytes(packet) for packet in packets)
    step = fmt.frame_bytes
    if not data or len(data) % step:
        raise ValueError("Incomplete phone audio")
    return tuple(data[pos:pos+step] for pos in range(0, len(data), step))


def _decode(data, fmt):
    if fmt is Format.MULAW:
        import av
        decoder = av.CodecContext.create("pcm_mulaw", "r")
        decoder.sample_rate, decoder.layout = 8000, "mono"
        frames = decoder.decode(av.Packet(data)) + decoder.decode(None)
        data = b"".join(bytes(f.planes[0])[:2*f.samples] for f in frames)
    return _resample(data, fmt.value[0], 16000)


class Rehearsal:
    """One synthetic call. Turn boundaries and speech onset come from the harness."""
    def __init__(self, fmt):
        if not isinstance(fmt, Format):
            raise ValueError("Unsupported phone format")
        self.fmt = fmt
        self.state = "new"
        self._next = 0
        self._incoming = bytearray()
        self._outgoing = deque()
        self._ticket = None
        self.interruptions = 0

    def _require(self, *states):
        if self.state not in states:
            raise RuntimeError("Invalid call transition")

    def answer(self, introduction):
        self._require("new")
        self._queue(introduction)

    def _queue(self, frames):
        if (type(frames) is not tuple or not 1 <= len(frames) <= 1500 or
                not all(type(b) is bytes and len(b) == self.fmt.frame_bytes for b in frames)):
            raise ValueError("Invalid playback frames")
        self._outgoing.extend(frames)
        self.state = "playing"

    def play(self):
        self._require("playing")
        frame = self._outgoing.popleft()
        if not self._outgoing:
            self.state = "listening"
        return frame

    def speech_start(self):
        self._require("listening", "playing", "thinking")
        if self.state == "playing":
            self.interruptions += 1
        self._outgoing.clear()
        self._ticket = None
        self.state = "receiving"

    def receive(self, sequence, packet):
        self._require("receiving")
        size = self.fmt.frame_bytes
        if (type(sequence) is not int or sequence != self._next or self._next >= 15000
                or type(packet) is not bytes or len(packet) != size
                or len(self._incoming) >= 400*size):
            self.disconnect()
            raise ValueError("Broken or oversized media stream")
        self._incoming.extend(packet)
        self._next += 1

    def finish_turn(self):
        self._require("receiving")
        count = len(self._incoming)//self.fmt.frame_bytes
        try:
            if count < 13:
                raise ValueError("Short input")
            pcm = _decode(bytes(self._incoming), self.fmt)
            if len(pcm) != count*640:
                raise ValueError("Unexpected sample count")
        except Exception:
            self.disconnect()
            raise
        self._incoming.clear()
        self._ticket = token_hex(16)
        self.state = "thinking"
        return self._ticket, pcm

    def reply(self, ticket, frames):
        self._require("thinking")
        if ticket != self._ticket or type(ticket) is not str:
            raise ValueError("Stale reply")
        self._queue(frames)
        self._ticket = None

    def disconnect(self):
        self._incoming.clear()
        self._outgoing.clear()
        self._ticket = None
        self.state = "ended"
