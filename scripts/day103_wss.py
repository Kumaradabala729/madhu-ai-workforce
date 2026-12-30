"""One-use WSS rehearsal on IPv4 loopback only. No public URL or real provider."""
import asyncio
import base64
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import ipaddress
import json
from pathlib import Path
import secrets
import ssl
import sys
import tempfile

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day102_replay import Caller, FixtureStream, Format

HOST = "127.0.0.1"
PATH = "/lab/voice"
LABEL = "local103"


def contexts():
    """Trust a fresh short-lived certificate only inside the test client."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "MADHU loopback lab")])
    now = datetime.now(timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now-timedelta(minutes=1)).not_valid_after(now+timedelta(minutes=10))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(HOST))]), False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), True)
            .add_extension(x509.ExtendedKeyUsage([x509.ExtendedKeyUsageOID.SERVER_AUTH]), False)
            .sign(key, hashes.SHA256()))
    pem = cert.public_bytes(serialization.Encoding.PEM)
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client.load_verify_locations(cadata=pem.decode("ascii"))
    server.minimum_version = client.minimum_version = ssl.TLSVersion.TLSv1_2
    password = secrets.token_hex(32).encode()
    with tempfile.TemporaryDirectory() as folder:
        chain = Path(folder)/"test.pem"
        chain.write_bytes(pem + key.private_bytes(serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8, serialization.BestAvailableEncryption(password)))
        server.load_cert_chain(chain, password=password)
    return server, client


class LocalTrial:
    def __init__(self):
        token = ("lab:" + secrets.token_urlsafe(32)).encode()
        self.authorization = "Basic " + base64.b64encode(token).decode()
        self.used = False
        self.host = None

    def authorize(self, ws, request):
        headers = request.headers
        creds = headers.get_all("Authorization")
        if (request.path != PATH or self.host is None or headers.get_all("Host") != [self.host]
                or "Origin" in headers or len(creds) != 1 or not creds[0].isascii()
                or not secrets.compare_digest(creds[0], self.authorization) or self.used):
            return ws.respond(403, "Trial unavailable")
        self.used = True

    def client(self, **kwargs):
        # The simulated phone receives 100 ms of PCM16 per message (five frames).
        outbound_limit = len(base64.b64encode(bytes(5 * Format.PCM16.frame_bytes))) + 76
        return connect("wss://" + self.host + PATH, ssl=self.client_tls, proxy=None,
                       compression=None, close_timeout=2, open_timeout=3, max_size=outbound_limit,
                       additional_headers={"Authorization":self.authorization}, **kwargs)


@asynccontextmanager
async def loopback(handler):
    trial = LocalTrial()
    tls, trial.client_tls = contexts()

    async def bounded(ws):
        try:
            async with asyncio.timeout(45):
                await handler(ws)
        except ConnectionClosed:
            return
        except TimeoutError:
            await ws.close(1008, "Trial expired")
        except (ValueError, RuntimeError, KeyError, TypeError):
            await ws.close(1008, "Invalid trial")
    async with serve(bounded, HOST, 0, process_request=trial.authorize, ssl=tls,
                     compression=None, max_size=4096, max_queue=8, close_timeout=2,
                     open_timeout=3, ssl_handshake_timeout=3) as server:
        trial.host = HOST + ":" + str(server.sockets[0].getsockname()[1])
        yield trial


async def receive(ws):
    return await asyncio.wait_for(ws.recv(), 3)


async def roundtrip(fmt, greeting, caller_frames):
    """Known fixture boundary. Verify every input packet before decoding the turn."""
    peer = Caller(LABEL, fmt)
    stream = FixtureStream(LABEL, fmt)
    report = {}

    async def handler(ws):
        try:
            stream.accept(await receive(ws))
            stream.accept(await receive(ws))
            stream.answer(greeting)
            for message in stream.send_audio():
                await ws.send(message)
            stream.accept(await receive(ws))
            if stream.confirmed != 1:
                raise ValueError
            for message in stream.send_audio():
                await ws.send(message)
            for i, expected in enumerate(caller_frames):
                msg = await receive(ws)
                if i == 0:
                    for signal in stream.speech_start():
                        await ws.send(signal)
                stream.accept(msg)
                if stream.chunks != i+1 or json.loads(msg)["media"]["payload"] != base64.b64encode(expected).decode():
                    raise ValueError
            _, pcm = stream.finish_turn()
            if len(pcm) != 640*len(caller_frames):
                raise ValueError
            stream.accept(await receive(ws))  # delayed mark after clearing the greeting
            if stream.confirmed != 1 or stream.clears != 1:
                raise ValueError
            await ws.send(stream.stop())
            stream.accept(await receive(ws))
            if stream.phase != "closed":
                raise ValueError
            report.update(frames=stream.chunks, confirmed=stream.confirmed, clears=stream.clears)
        finally:
            stream.close()

    async with loopback(handler) as trial:
        async with trial.client() as ws:
            await ws.send('{"event":"connected"}')
            await ws.send(peer.start())
            for offset in (0,5):
                data = json.loads(await receive(ws))
                if (data["event"] != "media" or data["stream_sid"] != peer.sid or
                        base64.b64decode(data["media"]["payload"], validate=True) != b"".join(greeting[offset:offset+5])):
                    raise RuntimeError("Changed outbound audio")
                mark = await receive(ws)
                if offset == 0:
                    await ws.send(mark)
            for i, frame in enumerate(caller_frames):
                await ws.send(peer.packet(frame))
                if i == 0 and json.loads(await receive(ws)) != {"event":"clear","stream_sid":peer.sid}:
                    raise RuntimeError("Playback not cleared")
            await ws.send(mark)
            if json.loads(await receive(ws)) != {"event":"stop","stream_sid":peer.sid}:
                raise RuntimeError("Missing stop")
            await ws.send(peer.stop())
            await asyncio.wait_for(ws.wait_closed(), 3)
            if ws.close_code != 1000 or not report:
                raise RuntimeError("Incomplete trial")
    return report


if __name__ == "__main__":
    import day101_replay as prior
    import diagnostics as d
    d.flags()
    d.guard(True)
    welcome = prior.lab.kavitha_resources(prior.ROOT/"tmp/voice-study")["clip/kavitha-welcome"]
    stop = prior.fixtures.read_clip("syspin-stop", prior.fixtures.CASES["stop"][0])
    for fmt in (Format.PCM8, Format.PCM16):
        d.guard(True)
        intro = prior.encode(prior.raw(welcome,24000),24000,fmt)
        frames = prior.encode(prior.raw(stop,16000),16000,fmt)
        print(fmt.name, asyncio.run(roundtrip(fmt,intro,frames)))
    d.flags()
