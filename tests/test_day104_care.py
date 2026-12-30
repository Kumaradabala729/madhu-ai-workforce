"""Synthetic customer care. No dialer, database, provider or secrets."""
import asyncio
from pathlib import Path
import runpy
import threading

import pytest

runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/day103_replay.py"))
from day104_care import Care
from day103_exotel import Progress, session
from day102_replay import Caller, Format
from day88_live import PENDING_FEE, REFUSALS, refuses_contact, normalize_direct_fee


@pytest.mark.parametrize("text", sorted(REFUSALS))
def test_contact_refusal(text):
    assert refuses_contact("  " + text + "! ")
    assert not refuses_contact(text + " అని ఎవరు చెప్పారు")
    policy = Care(topic="Python")
    assert policy.choose(dict(route="stop", refuses_contact=True)) is None
    assert policy.opted_out and policy.stopped and policy.topic == "unknown"
    with pytest.raises(RuntimeError):
        policy.choose(dict(route="ack"))


@pytest.mark.parametrize("route", ["complaint", "human_escalation"])
@pytest.mark.parametrize("consent,available,expected", [
    (True,True,"simulated"),(False,True,"declined"),("yes",True,"declined"),
    (True,False,"unavailable"),(True,"yes","unavailable")])
def test_consent_and_availability(route,consent,available,expected):
    policy = Care()
    assert policy.choose(dict(route=route,clip="te-agent")) is None
    assert policy.finish_handoff(simulated=True,consent=consent,available=available) == expected
    with pytest.raises(RuntimeError):
        policy.finish_handoff()


def test_no_automatic_transfer_or_callback():
    policy = Care()
    policy.choose(dict(route="human_escalation"))
    assert policy.finish_handoff(consent=True,available=True) == "unavailable"
    policy = Care()
    policy.choose(dict(route="complaint"))
    policy.choose(dict(route="stop"))
    assert policy.handoff == "cancelled"
    with pytest.raises(RuntimeError):
        policy.finish_handoff(simulated=True,consent=True,available=True)


def test_clarification_ack_and_language():
    policy = Care()
    assert policy.choose(dict(route="clarify",metrics={"clarification":"course_unresolved"})) == "kavitha-listen"
    assert policy.topic == PENDING_FEE
    assert normalize_direct_fee("పైథాన్","te",policy.topic) == "Python course fee"
    assert policy.choose(dict(route="python_fee",clip="kavitha-fee",topic="Python")) == "kavitha-fee"
    assert policy.choose(dict(route="ack",clip=None)) == "kavitha-listen"
    assert policy.topic == "Python"
    with pytest.raises(ValueError):
        policy.choose(dict(route="python_fee",clip="kavitha-fee",topic="Java"))
    with pytest.raises(ValueError):
        policy.choose(dict(route="identity",clip="kavitha-fee"))


def test_stop_wins_even_if_another_complete_turn_arrived():
    async def run():
        caller = Caller("stop", Format.PCM16)
        incoming = asyncio.Queue()
        release = threading.Event()
        seen = []
        class Socket:
            async def recv(self):
                if incoming.empty():
                    release.set()
                return await incoming.get()
            async def send(self, raw):
                if '"event":"stop"' in raw:
                    incoming.put_nowait(caller.stop())
        def worker(item):
            seen.append(item[3])
            assert release.wait(2)
            return dict(route="stop",refuses_contact=True)
        incoming.put_nowait('{"event":"connected"}')
        incoming.put_nowait(caller.start())
        for frame in ([b"\x00\x08"*320]*15+[bytes(640)]*20)*3:
            incoming.put_nowait(caller.packet(frame))
        progress = Progress()
        await asyncio.wait_for(session(Socket(),"mock-account",Format.PCM16,
                               {"kavitha-welcome":(bytes(640),)},worker,progress=progress),5)
        assert progress.turns == 3 and seen == [1] and progress.contact_refusal
    asyncio.run(run())
