"""No real identifiers, network providers, microphones or credentials."""
import asyncio
import json
from pathlib import Path
import runpy
import threading

import pytest

lab = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/day103_replay.py"))
from day103_exotel import ExotelStream, Detector, session
from day102_replay import Caller, Format

FMT = Format.PCM16
SILENCE = bytes(640)
SPEECH = b"\x00\x08"*320


def peer():
    caller = Caller("test", FMT)
    caller.metadata = {"account_sid":"lab123", "call_sid":"CAcase"}
    caller.sid = "MZcase"
    return caller


def setup():
    caller = peer()
    stream = ExotelStream("lab123", FMT)
    stream.accept('{"event":"connected"}')
    return stream, caller


@pytest.mark.parametrize("field", ["account_sid", "stream_sid", "call_sid", "sample_rate", "sequence_number"])
def test_start_binding(field):
    stream, caller = setup()
    data = json.loads(caller.start())
    if field == "sequence_number":
        data[field] = "2"
    elif field == "sample_rate":
        data["start"]["media_format"][field] = "24000"
    else:
        data["start"][field] = "bad/name" if field == "call_sid" else "different"
    with pytest.raises(ValueError, match="Rejected stream event"):
        stream.accept(json.dumps(data))
    assert stream.phase == "closed" and stream.call_id is None


@pytest.mark.parametrize("field", ["stream_sid","sequence_number","payload","timestamp","chunk"])
def test_media_rejection(field):
    stream, caller = setup()
    stream.accept(caller.start())
    stream.accept(caller.packet(SPEECH))
    data = json.loads(caller.packet(SPEECH))
    if field in data:
        data[field] = "2"
    else:
        data["media"][field] = "1"
    with pytest.raises(ValueError):
        stream.accept(json.dumps(data))
    assert stream.phase == "closed" and stream.packet is None


def test_sequence_gap_and_repeated_final_counter():
    stream, caller = setup()
    stream.accept(caller.start())
    caller.seq += 3
    stream.accept(caller.packet(SILENCE))
    caller.seq -= 1
    stream.accept(caller.stop())
    assert stream.phase == "closed"


def test_short_noise_ignored_and_early_audio_preserved():
    stream, caller = setup()
    stream.accept(caller.start())
    stream.answer((SPEECH,)*10)
    stream.send_audio()
    d = Detector()
    for frame in [SPEECH]*3 + [SILENCE]*10 + [SPEECH]*3:
        stream.accept(caller.packet(frame))
        assert d.feed(stream) == ((), None)
    stream.accept(caller.packet(SPEECH))
    assert json.loads(d.feed(stream)[0][0])["event"] == "clear"
    for _ in range(20):
        stream.accept(caller.packet(SILENCE))
        _, turn = d.feed(stream)
    assert turn[1] == SILENCE*6 + SPEECH*4 + SILENCE*20


def test_authenticated_conversation_and_late_playback_mark():
    keys = ["welcome", "fee", "repair", "empathy"]
    bank = {"kavitha-"+key: (bytes([i])*640,)*8 for i,key in enumerate(keys,1)}
    answers = iter([("python_fee","fee","Python"), ("fee_unavailable","repair","Java"),
                    ("payment_concern","empathy","unknown"), ("stop",None,"unknown")])
    contexts = []
    def worker(item):
        contexts.append(item[2])
        route, key, topic = next(answers)
        return dict(route=route, clip="kavitha-"+str(key), topic=topic)
    report, routes = asyncio.run(lab["conversation"](FMT, bank, [(SPEECH,)*12]*4, worker))
    assert report == {"turns":4,"clears":1,"confirmed":6}
    assert contexts == ["unknown","Python","java_fee_unavailable","unknown"]
    assert routes == ["python_fee","fee_unavailable","payment_concern","stop"]


def test_new_question_supersedes_slow_result_and_stop_drains_media():
    async def run():
        caller = peer()
        messages = asyncio.Queue()
        release = threading.Event()
        outputs = []
        turns = []

        class Socket:
            async def recv(self):
                if messages.empty():
                    release.set()
                return await messages.get()

            async def send(self, raw):
                event = json.loads(raw)["event"]
                outputs.append(event)
                if event == "stop":
                    messages.put_nowait(caller.packet(SILENCE))
                    messages.put_nowait(caller.stop())

        def worker(item):
            turns.append(item[3])
            if len(turns) == 1:
                assert release.wait(2)
                return dict(route="python_fee",clip="kavitha-fee",topic="Python")
            return {"route":"stop"}

        messages.put_nowait('{"event":"connected"}')
        messages.put_nowait(caller.start())
        for frame in ([SPEECH]*12+[SILENCE]*20)*2:
            messages.put_nowait(caller.packet(frame))
        bank = {"kavitha-welcome":(SPEECH,), "kavitha-fee":(SPEECH,)}
        report = await asyncio.wait_for(session(Socket(), "lab123", FMT, bank, worker), 5)
        assert turns == [1,2] and report["turns"] == 2
        assert outputs == ["media","mark","clear","stop"]
    asyncio.run(run())
