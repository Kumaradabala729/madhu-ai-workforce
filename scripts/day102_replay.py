"""Replay a synthetic bidirectional telephone conversation through JSON messages."""
import base64
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day101_replay as prior
from day101_call import Format, encode
from day102_stream import FixtureStream


class Caller:
    """Local fixture generator. The sequence counters are independent of the receiver."""
    def __init__(self, label, fmt):
        self.sid = "mock-stream-" + label
        self.metadata = {"account_sid":"mock-account", "call_sid":"mock-call-" + label}
        self.seq = self.chunks = 0
        self.fmt = fmt

    def event(self, name, **fields):
        self.seq += 1
        return json.dumps(dict(event=name, sequence_number=str(self.seq), stream_sid=self.sid, **fields))

    def start(self):
        media = dict(encoding="base64", bit_rate="128kbps", sample_rate=str(self.fmt.value[0]))
        return self.event("start", start=dict(self.metadata, stream_sid=self.sid, media_format=media))

    def packet(self, data):
        self.chunks += 1
        return self.event("media", media=dict(chunk=str(self.chunks), timestamp=str(20*self.chunks),
                                              payload=base64.b64encode(data).decode("ascii")))

    def stop(self):
        return self.event("stop", stop=dict(self.metadata, reason="fixture complete"))


def playback(stream, frames, interrupt=False):
    heard = bytearray()
    while messages := stream.send_audio():
        audio, mark = messages
        info = json.loads(audio)
        assert info["stream_sid"] == stream.sid and info["event"] == "media"
        packet = base64.b64decode(info["media"]["payload"], validate=True)
        assert len(packet) in [stream.call.fmt.frame_bytes*i for i in range(1, 6)]
        heard.extend(packet)
        if interrupt:
            assert bytes(heard) == b"".join(frames[:5])
            return mark
        stream.accept(mark)
    assert bytes(heard) == b"".join(frames)
    return None


def simulate(fmt, worker, clips, guard):
    caller = Caller("telugu",fmt)
    stream = FixtureStream("telugu",fmt)
    routes = []
    expected = ("python_fee","fee_unavailable","payment_concern","stop")
    try:
        stream.accept('{"event":"connected"}')
        stream.accept(caller.start())
        greeting = encode(prior.raw(clips["clip/kavitha-welcome"],24000),24000,fmt)
        stream.answer(greeting)
        playback(stream,greeting)
        previous = "unknown"
        delayed = None
        for turn, (key,source) in enumerate(prior.caller_audio(),1):
            guard(True)
            # Exercise continuous idle media outside the harness's known speech boundaries.
            stream.accept(caller.packet(bytes(fmt.frame_bytes)))
            signals = stream.speech_start()
            if delayed:
                assert [json.loads(msg)["event"] for msg in signals] == ["clear"]
                before = stream.confirmed
                stream.accept(delayed)
                assert stream.confirmed == before and not stream.send_audio()
            else:
                assert not signals
            for frame in encode(source,16000,fmt):
                stream.accept(caller.packet(frame))
            ticket,pcm = stream.finish_turn()
            result = prior.recognize(pcm,worker,previous,turn)
            route = result["route"]
            routes.append(route)
            if route != expected[turn-1]:
                raise RuntimeError(f"Unexpected route at turn {turn}: {route}")
            if route == "stop":
                assert json.loads(stream.stop())["event"] == "stop"
                stream.accept(caller.stop())
                break
            previous = prior.lab.JAVA_FEE_UNAVAILABLE if route=="fee_unavailable" else result["topic"]
            frames = encode(prior.raw(clips["clip/"+result["clip"]],24000),24000,fmt)
            stream.reply(ticket,frames)
            delayed = playback(stream,frames,interrupt=key=="budget")
        assert stream.phase == "closed" and stream.clears == 1 and tuple(routes)==expected
        print(fmt.name, routes, "frames",stream.chunks,"marks",stream.confirmed,"clears",stream.clears)
    finally:
        stream.close()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.chdir(prior.ROOT)
    import diagnostics as d
    d.flags()
    d.guard(True)
    clips = prior.lab.kavitha_resources(prior.ROOT / "tmp/voice-study")
    worker = prior.lab.Recognizer(True)
    try:
        for fmt in (Format.PCM8, Format.PCM16):
            simulate(fmt,worker,clips,d.guard)
    finally:
        worker.close()
    d.flags()
    d.guard(True)
