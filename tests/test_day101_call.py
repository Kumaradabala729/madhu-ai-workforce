"""Offline state and PCM checks for the phone rehearsal. No provider or credentials."""
import runpy
from pathlib import Path

import pytest

module = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/day101_call.py"))
Format, Rehearsal, encode = (module[name] for name in ("Format","Rehearsal","encode"))
PCM = bytes(640)
WELCOME = (PCM, PCM, PCM)


def test_telephone_budget_variant_needs_context_and_cannot_quote_or_override():
    reply = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/day88_live.py"))["kavitha_reply"]
    phrase = "ఒకేసారి అంత కట్టడం కష్టం అంది"
    fallback = ("clarify", "te-clarify", "unknown")
    assert reply(phrase,"unknown",*fallback) == fallback
    assert reply(phrase,"Java",*fallback) == fallback
    assert reply(phrase,"Java",*fallback,after_java_fee=True) == (
        "payment_concern", "kavitha-empathy", "unknown")
    assert reply(phrase,"Python",*fallback) == ("installments","kavitha-empathy","Python")
    for suffix in (" వద్దు", " refund", " Python"):
        assert reply(phrase+suffix,"Java",*fallback,after_java_fee=True) == fallback
    for action in ("stop","complaint","human_escalation"):
        assert reply(phrase,"Java",action,None,"unknown",after_java_fee=True)[0] == action


def begin():
    call = Rehearsal(Format.PCM16)
    call.answer(WELCOME)
    call.speech_start()
    return call


def listen(call, start):
    for i in range(13):
        call.receive(start+i, PCM)
    ticket, pcm = call.finish_turn()
    assert pcm == PCM*13
    return ticket


def test_interruption_drops_every_queued_frame():
    call = begin()
    ticket = listen(call,0)
    call.reply(ticket, (b"a"*640,b"b"*640))
    assert call.play() == b"a"*640
    call.speech_start()
    assert call.interruptions == 2
    with pytest.raises(RuntimeError):
        call.play()
    call.reply(listen(call,13), (b"c"*640,))
    assert call.play() == b"c"*640
    assert call.state == "listening"


def test_late_cross_call_and_duplicate_replies_rejected():
    one,two = begin(),begin()
    stale = listen(one,0)
    other = listen(two,0)
    one.speech_start()
    current = listen(one,13)
    for token in (stale, other, None):
        with pytest.raises(ValueError):
            one.reply(token,WELCOME)
    one.reply(current,WELCOME)
    with pytest.raises(RuntimeError):
        one.reply(current,WELCOME)
    two.disconnect()
    with pytest.raises(RuntimeError):
        two.reply(other,WELCOME)


@pytest.mark.parametrize("number,frame",[(1,PCM),(-1,PCM),(False,PCM),(0,b""),
                                          (0,PCM[:-1]),(0,PCM+b"x"),(0,bytearray(PCM))])
def test_bad_media_ends_call(number,frame):
    call=begin()
    with pytest.raises(ValueError):
        call.receive(number,frame)
    assert call.state=="ended"
    with pytest.raises(RuntimeError):
        call.answer(WELCOME)


@pytest.mark.parametrize("seq",[0,2])
def test_duplicate_or_missing_packets_do_not_splice_speech(seq):
    call=begin()
    call.receive(0,PCM)
    with pytest.raises(ValueError):
        call.receive(seq,PCM)
    assert call.state=="ended"


def test_duration_limits():
    call=begin()
    for i in range(12):
        call.receive(i,PCM)
    with pytest.raises(ValueError):
        call.finish_turn()
    call=begin()
    for i in range(400):
        call.receive(i,PCM)
    with pytest.raises(ValueError):
        call.receive(400,PCM)
    assert call.state=="ended"


def test_no_media_before_answer_or_after_disconnect():
    call=Rehearsal(Format.PCM16)
    with pytest.raises(RuntimeError):
        call.speech_start()
    call.answer(WELCOME)
    call.disconnect()
    call.disconnect()
    for action in (call.play, call.finish_turn, call.speech_start):
        with pytest.raises(RuntimeError):
            action()
    assert call.state=="ended"


@pytest.mark.parametrize("fmt",list(Format))
def test_playback_alignment(fmt):
    call=Rehearsal(fmt)
    valid=bytes(fmt.frame_bytes)
    for invalid in ((), (valid[:-1],), (valid,)*1501, [valid]):
        with pytest.raises(ValueError):
            call.answer(invalid)
    call.answer((valid,))
    assert call.play()==valid


def test_final_packet_padding():
    data = PCM + b"ab"
    assert encode(data,16000,Format.PCM16)==(PCM,b"ab"+bytes(638))


@pytest.mark.parametrize("pcm,rate",[(b"",16000),(PCM[:-1],16000),(PCM,8000),
                                      (PCM*1501,16000),(PCM,16000.0)])
def test_invalid_sources(pcm,rate):
    with pytest.raises(ValueError):
        encode(pcm,rate,Format.PCM16)
