"""Real loopback TLS with fake identifiers, audio and short-lived trust."""
import asyncio
from pathlib import Path
import runpy
import ssl

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

lab = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/day103_wss.py"))


@pytest.mark.parametrize("fmt", [lab["Format"].PCM8, lab["Format"].PCM16])
def test_wss_verified_audio_and_delayed_mark(fmt):
    if fmt == lab["Format"].PCM8:
        pytest.importorskip("av", reason="8 kHz resampling requires the voice environment", exc_type=ModuleNotFoundError)
    frame = b"\x01\x00" * (fmt.frame_bytes // 2)
    result = asyncio.run(lab["roundtrip"](fmt,(frame,)*12,(frame,)*20))
    assert result == {"frames":20, "confirmed":1, "clears":1}


def test_unauthorized_requests_never_enter_session():
    async def test():
        opened = []
        async def handler(ws):
            opened.append(True)
            await ws.send("ready")
        async with lab["loopback"](handler) as trial:
            uri = "wss://" + trial.host + lab["PATH"]
            assert trial.client_tls.check_hostname
            assert trial.client_tls.verify_mode == ssl.CERT_REQUIRED
            auth = ("Authorization",trial.authorization)
            for suffix,headers in [("",[]),("",[("Authorization","Basic invalid")]),
                                   ("",[auth,auth]),("?token=invalid",[auth]),
                                   ("/other",[auth]),("",[auth,("Origin","https://example.invalid")])]:
                with pytest.raises(InvalidStatus) as err:
                    async with connect(uri+suffix,proxy=None,ssl=trial.client_tls,
                                       additional_headers=headers,open_timeout=3):
                        pytest.fail("Unapproved connection")
                assert err.value.response.status_code == 403
            assert not opened
            async with trial.client() as ws:
                assert await ws.recv() == "ready"
                assert ws.transport.get_extra_info("ssl_object").version() in ("TLSv1.2","TLSv1.3")
            with pytest.raises(InvalidStatus) as err:
                async with trial.client():
                    pytest.fail("Credentials reused")
            assert err.value.response.status_code == 403
            assert opened == [True]
    asyncio.run(test())


def test_untrusted_server_certificate_is_rejected():
    async def test():
        async def handler(ws):
            pytest.fail("Untrusted certificate accepted")
        async with lab["loopback"](handler) as trial:
            with pytest.raises(ssl.SSLCertVerificationError):
                async with connect("wss://"+trial.host+lab["PATH"],proxy=None,
                                   ssl=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT),open_timeout=3):
                    pytest.fail("Untrusted connection")
            assert not trial.used
    asyncio.run(test())


@pytest.mark.parametrize("message,code",[(b"binary",1008),("{}",1008),("x"*4097,1009)])
def test_malformed_or_oversized_message_closes_session(message,code):
    async def test():
        async def handler(ws):
            stream = lab["FixtureStream"](lab["LABEL"])
            stream.accept(await lab["receive"](ws))
        async with lab["loopback"](handler) as trial:
            async with trial.client() as ws:
                await ws.send(message)
                await asyncio.wait_for(ws.wait_closed(),3)
                assert ws.close_code == code
    asyncio.run(test())
