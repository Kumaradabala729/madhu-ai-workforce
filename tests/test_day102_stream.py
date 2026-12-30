"""Synthetic JSON frame contract tests. No network, cloud accounts or recordings."""
import base64
import json
from pathlib import Path
import runpy

import pytest

mod = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/day102_replay.py"))
Caller, Stream, Format = mod["Caller"], mod["FixtureStream"], mod["Format"]
CONNECTED = '{"event":"connected"}'
FRAME = bytes(640)


def session(label="one"):
    tx = Caller(label,Format.PCM16)
    rx = Stream(label,Format.PCM16)
    rx.accept(CONNECTED)
    rx.accept(tx.start())
    rx.answer((FRAME,)*7)
    return tx,rx


def reject(rx, event):
    with pytest.raises(ValueError, match="Rejected stream event"):
        rx.accept(event)
    assert rx.phase == "closed" and rx.call.state == "ended"
    assert rx.pending is None
    with pytest.raises(RuntimeError):
        rx.send_audio()


@pytest.mark.parametrize("event",[
    "", None, "[]", "null", "{}", b"binary", '{"event":"connected","event":"connected"}',
    " "*4097, '{"event":"start"}', '{"event":"connected","extra":"no"}', "["*1300 + "]"*1300,
])
def test_reject_bad_opening(event):
    reject(Stream("one"),event)


@pytest.mark.parametrize("field,value",[
    ("call_sid","other"),("stream_sid","other"),("account_sid","other"),
    ("media_format",None),("media_format",{"sample_rate":"16000","encoding":"invalid","bit_rate":"128kbps"}),
])
def test_validate_start(field,value):
    rx=Stream("one")
    rx.accept(CONNECTED)
    data=json.loads(Caller("one",Format.PCM8).start())
    data["start"][field]=value
    reject(rx,json.dumps(data))


def test_rate_and_encoding_are_not_inferred():
    rx=Stream("one")
    rx.accept(CONNECTED)
    reject(rx,Caller("one",Format.PCM16).start())
    with pytest.raises(ValueError):
        Stream("one",Format.MULAW)


@pytest.mark.parametrize("field,value",[
    ("chunk","2"),("chunk",1),("timestamp","-1"),("timestamp",20),
    ("payload",None),("payload","not audio"),("payload",""),("payload","YQ=="),
])
def test_bad_media(field,value):
    tx,rx=session()
    data=json.loads(tx.packet(FRAME))
    data["media"][field]=value
    reject(rx,json.dumps(data))


@pytest.mark.parametrize("field,value",[("sequence_number","3"),("sequence_number",2),
                                         ("stream_sid","other"),("event","unknown")])
def test_reject_gaps_and_wrong_stream(field,value):
    tx,rx=session()
    data=json.loads(tx.packet(FRAME))
    data[field]=value
    reject(rx,json.dumps(data))


def test_duplicate_frame_and_timestamp_gap_end_call():
    tx,rx=session()
    event=tx.packet(FRAME)
    rx.accept(event)
    reject(rx,event)
    tx,rx=session()
    rx.accept(tx.packet(FRAME))
    data=json.loads(tx.packet(FRAME))
    data["media"]["timestamp"]="60"
    reject(rx,json.dumps(data))


def test_mark_paces_output_and_tail_remains_until_acknowledged():
    tx,rx=session()
    media,mark=rx.send_audio()
    assert len(base64.b64decode(json.loads(media)["media"]["payload"]))==3200
    assert not rx.send_audio()
    rx.accept(mark)
    media,last=rx.send_audio()
    assert len(base64.b64decode(json.loads(media)["media"]["payload"]))==1280
    assert rx.call.state=="listening"
    assert [json.loads(x)["event"] for x in rx.speech_start()]==["clear"]
    for _ in range(13):
        rx.accept(tx.packet(FRAME))
    ticket,pcm=rx.finish_turn()
    assert pcm==FRAME*13
    rx.reply(ticket,(FRAME,))
    _,current=rx.send_audio()
    rx.accept(last)
    assert rx.confirmed==1 and rx.pending
    rx.accept(current)
    rx.accept(current)
    assert rx.confirmed==2 and not rx.pending


def test_missing_mark_ends_stream_after_two_seconds_of_incoming_audio():
    tx,rx=session()
    rx.send_audio()
    for _ in range(99):
        rx.accept(tx.packet(FRAME))
    assert not rx.send_audio()
    reject(rx,tx.packet(FRAME))


def test_idle_frames_and_keypad_never_become_speech():
    tx,rx=session()
    rx.accept(tx.packet(b"a"*640))
    rx.accept(tx.event("dtmf",dtmf={"digit":"private","duration":"40"}))
    assert "private" not in repr(vars(rx))
    assert not rx.speech_start()
    for _ in range(13):
        rx.accept(tx.packet(FRAME))
    _,pcm=rx.finish_turn()
    assert pcm==FRAME*13 and rx.chunks==14


def test_cross_stream_mark_rejected():
    _,one=session()
    _,two=session("two")
    _,mark=one.send_audio()
    two.send_audio()
    reject(two,mark)
    assert one.phase=="active" and one.pending


def test_hangup_clears_queued_audio_and_partial_capture():
    tx,rx=session()
    rx.send_audio()
    rx.accept(tx.stop())
    assert rx.phase=="closed" and not rx.pending
    reject(rx,tx.packet(FRAME))
    tx,rx=session()
    rx.speech_start()
    rx.accept(tx.packet(FRAME))
    rx.close()
    with pytest.raises(RuntimeError):
        rx.finish_turn()


def test_local_stop_prevents_further_playback():
    tx,rx=session()
    assert json.loads(rx.stop())=={"event":"stop","stream_sid":rx.sid}
    with pytest.raises(RuntimeError):
        rx.send_audio()
    rx.accept(tx.stop())
    assert rx.phase=="closed"


def test_invalid_stop_cannot_be_treated_as_a_clean_hangup():
    tx,rx=session()
    event=json.loads(tx.stop())
    event["stop"]["call_sid"]="wrong"
    reject(rx,json.dumps(event))
