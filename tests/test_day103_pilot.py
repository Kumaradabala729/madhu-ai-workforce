"""Test the one-use pilot handler without starting an agent or contacting Exotel."""
import asyncio
import base64
import json
from pathlib import Path
import runpy
from urllib.parse import urlsplit

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import InvalidStatus

pilot = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/day103_pilot.py"))
from day102_replay import Caller, Format


@pytest.mark.parametrize("validator,valid", [("identifier","example_123"), ("indian_mobile","9000000000")])
def test_private_retry(monkeypatch, capsys, validator, valid):
    inputs = iter(["", "  ", "invalid/value", "  " + valid + " "])
    ask = pilot["ask_private"]
    monkeypatch.setitem(ask.__globals__, "masked_input", lambda _: next(inputs))
    assert ask("private", pilot[validator], "Try again") == valid
    output = capsys.readouterr().out
    assert output.count("Nothing entered") == 2 and "Try again" in output
    assert valid not in output and "invalid/value" not in output


def test_masked_editing(monkeypatch, capsys):
    msvcrt = pytest.importorskip("msvcrt")
    keys = iter("secret\x1bexampleX\b1\r")
    monkeypatch.setattr(msvcrt, "getwch", lambda: next(keys))
    assert pilot["masked_input"]("SID: ") == "example1"
    out = capsys.readouterr().out
    assert "*" in out and "example" not in out and "secret" not in out


@pytest.mark.parametrize("source,account,accepted", [
    ("+919000000000", "test", True),
    ("09000000000", "test", True),
    ("9000000001", "test", False),
    ("9000000000", "other", False),
    (None, "test", False),
    ("+9909000000000", "test", False),
])
def test_one_owner_only(source, account, accepted):
    async def run():
        bank = {"kavitha-welcome":(bytes(320),)}
        trial = pilot["OwnerTrial"]("test","9000000000",bank,lambda _: pytest.fail("STT"))
        async with serve(trial.handle,"127.0.0.1",0,process_request=trial.gate.check) as srv:
            trial.gate.host = "127.0.0.1:" + str(srv.sockets[0].getsockname()[1])
            endpoint = urlsplit(trial.endpoint())
            assert endpoint.scheme == "wss"
            auth = "Basic " + base64.b64encode(
                (endpoint.username+":"+endpoint.password).encode()).decode()
            def client(proto):
                return connect("ws://"+trial.gate.host+endpoint.path, proxy=None,
                               additional_headers={"Authorization":auth,"X-Forwarded-Proto":proto})
            with pytest.raises(InvalidStatus) as denied:
                async with client("http"):
                    pytest.fail("Insecure handshake")
            assert denied.value.response.status_code == 403
            caller = Caller("owner",Format.PCM8)
            caller.metadata["account_sid"] = account
            if source:
                caller.metadata["from"] = source
            async with client("https") as ws:
                await ws.send('{"event":"connected"}')
                await ws.send(caller.start())
                if accepted:
                    assert json.loads(await ws.recv())["event"] == "media"
                    await ws.send(await ws.recv())
                    await ws.send(caller.stop())
                await ws.wait_closed()
                assert ws.close_code == (1000 if accepted else 1008)
            await trial.done.wait()
            assert (trial.report is not None) == accepted
            summary = trial.summary()
            assert summary["rejected"] == 1
            if accepted:
                assert summary["stage"] == "playback acknowledged"
                assert summary["outcome"] == "stop received"
                assert 0 <= summary["greeting_ms"] <= summary["first_mark_ms"]
            else:
                assert summary["stage"] == "no valid call start"
                assert summary["greeting_ms"] is None
            for private in (account, "9000000000", endpoint.password, trial.gate.host, caller.sid):
                assert private not in str(summary)
            with pytest.raises(RuntimeError):
                trial.endpoint()
            with pytest.raises(InvalidStatus) as denied:
                async with client("https"):
                    pytest.fail("Repeated access")
            assert denied.value.response.status_code == 403
    asyncio.run(asyncio.wait_for(run(), 6))


@pytest.mark.parametrize("early_exit", [True, False])
def test_no_handshake_distinguishes_tunnel_exit_from_expiration(early_exit):
    async def run():
        trial = pilot["OwnerTrial"]("example","9000000000",{},None)
        stopped = asyncio.Event()
        if early_exit:
            stopped.set()
        with pytest.raises(RuntimeError):
            await pilot["wait_for_trial"](trial, stopped, 1 if early_exit else 0)
        result = trial.summary()
        assert result["stage"] == "no handshake observed"
        assert result["outcome"] == ("tunnel exited" if early_exit else "trial expired")
        assert not trial.done.is_set()
        trial.gate.rejected = 1
        assert trial.summary()["stage"] == "handshake rejected"
    asyncio.run(run())


def test_remote_stop_before_playback_mark():
    async def run():
        caller = Caller("owner", Format.PCM8)
        caller.metadata["from"] = "9000000000"
        frames = iter(['{"event":"connected"}', caller.start(), caller.stop()])
        class Socket:
            async def recv(self):
                return next(frames)
            async def send(self, raw):
                assert json.loads(raw)["event"] in ("media", "mark")
        trial = pilot["OwnerTrial"]("mock-account","9000000000",
                                    {"kavitha-welcome":(bytes(320),)},None)
        await trial.handle(Socket())
        assert trial.done.is_set()
        summary = trial.summary()
        assert summary["stage"] == "greeting sent, no playback acknowledgment"
        assert summary["first_mark_ms"] is None
        assert summary["marks"] == 0
        assert summary["outcome"] == "stop received"
    asyncio.run(run())
