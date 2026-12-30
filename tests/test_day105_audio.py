"""Test echo, double talk, loss and disconnect recovery using only generated frames."""
import base64
import json
from pathlib import Path
from random import Random
import runpy
import struct

import pytest

lab = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/day105_rehearsal.py"))
from day103_exotel import Detector, ExotelStream
from day102_replay import Caller, Format
from day105_audio import EchoWindow


def signal(fmt, seed):
    rng = Random(seed)
    return [2*rng.randint(-3500,3500) for _ in range(fmt.frame_bytes//2)]


def pack(values):
    return struct.pack("<%dh" % len(values), *values)


def reference(window, frame):
    window.remember(json.dumps({"media":{"payload":base64.b64encode(frame).decode()}}),len(frame))


@pytest.mark.parametrize("fmt", [Format.PCM8, Format.PCM16])
@pytest.mark.parametrize("age", [0, 5, 24])
def test_aligned_echo_and_double_talk(fmt,age):
    source = signal(fmt, 41)
    echo = pack([x//2 for x in source])
    mixed = pack([a//2+b for a,b in zip(source,signal(fmt,88))])
    window = EchoWindow()
    reference(window,pack(source))
    silence = bytes(fmt.frame_bytes)
    for _ in range(age):
        assert window.filter(silence) == silence
    assert window.filter(lab["background"](echo,Random(9))) == silence
    assert window.suppressed == 1
    reference(window,pack(source))
    assert window.filter(mixed) == mixed
    assert window.suppressed == 1
    for _ in range(25):
        window.filter(silence)
    assert window.filter(echo) == echo


@pytest.mark.parametrize("fmt",[Format.PCM8,Format.PCM16])
def test_echo_cannot_interrupt_but_caller_can(fmt):
    caller = Caller("echo",fmt)
    stream = ExotelStream("mock-account",fmt)
    stream.accept('{"event":"connected"}')
    stream.accept(caller.start())
    detector = Detector()
    frames = [signal(fmt,i) for i in range(5)]
    stream.answer(tuple(map(pack,frames)))
    audio, mark = stream.send_audio()
    stream.echo.remember(audio,fmt.frame_bytes)
    for ref in frames:
        stream.accept(caller.packet(pack([x//2 for x in ref])))
        assert detector.feed(stream) == ((),None)
    assert stream.echo.suppressed == 5 and stream.clears == 0
    for i in range(4):
        stream.accept(caller.packet(pack(signal(fmt, 10+i))))
        signals, _ = detector.feed(stream)
    assert json.loads(signals[0])["event"] == "clear"
    stream.accept(mark)
    assert stream.confirmed == 0
    stream.close()
    assert not stream.echo.reference


@pytest.mark.parametrize("failure",["missing_mark","loss","wrong_stream"])
def test_failure_releases_session_and_fresh_call_has_no_context(failure):
    fmt = Format.PCM16
    peer = Caller("recovery",fmt)
    def open_call():
        stream = ExotelStream("mock-account",fmt)
        stream.accept('{"event":"connected"}')
        stream.accept(peer.start())
        stream.answer((pack(signal(fmt,1)),))
        stream.echo.remember(stream.send_audio()[0],fmt.frame_bytes)
        return stream
    stream = open_call()
    frame = bytes(fmt.frame_bytes)
    with pytest.raises(ValueError,match="Rejected stream event"):
        if failure == "missing_mark":
            for _ in range(100):
                stream.accept(peer.packet(frame))
        else:
            stream.accept(peer.packet(frame))
            data = json.loads(peer.packet(frame))
            if failure == "loss":
                data["media"]["timestamp"] = "100"
            else:
                data["stream_sid"] = "different"
            stream.accept(json.dumps(data))
    assert stream.phase == "closed" and stream.call.state == "ended"
    assert stream.sid is None and stream.pending is None and not stream.echo.reference
    peer = Caller("new",fmt)
    fresh = open_call()
    assert fresh.phase == "active" and fresh.confirmed == fresh.chunks == 0
    fresh.close()


def test_warmup_rejects_unapproved_worker():
    from day103_replay import warm_local
    with pytest.raises(ValueError):
        warm_local(lambda x: pytest.fail("No provider access"), lambda _: None)
