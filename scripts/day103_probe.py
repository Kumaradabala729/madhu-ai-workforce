"""Short-lived connectivity probe. No MADHU application, audio or call handling."""
import asyncio
import base64
import hashlib
import json
import socket
import ssl
import urllib.request
import logging
import os
from pathlib import Path
import re
import secrets
import sys

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import InvalidStatus

BIN = Path(__file__).resolve().parents[1] / "tmp/day103/cloudflared.exe"
DIGEST = "6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264"
LOCAL = "127.0.0.1"
ROUTE = "/probe"


class Gate:
    def __init__(self):
        self.host = None
        self.used = False
        self.rejected = 0
        key = ("probe:" + secrets.token_urlsafe(32)).encode()
        self.auth = "Basic " + base64.b64encode(key).decode()

    def check(self, ws, request):
        h = request.headers
        auth = h.get_all("Authorization")
        if (self.used or not self.host or request.path != ROUTE
                or h.get_all("Host") != [self.host] or "Origin" in h
                or len(auth) != 1 or not auth[0].isascii()
                or not secrets.compare_digest(auth[0], self.auth)):
            self.rejected += 1
            return ws.respond(403, "Denied")
        self.used = True


async def probe(ws):
    await ws.send("ready")
    await ws.close()


def dns_status(host, tls):
    url = "https://cloudflare-dns.com/dns-query?type=A&name=" + host
    req = urllib.request.Request(url, headers={"Accept": "application/dns-json"})
    try:
        with urllib.request.urlopen(req, timeout=5, context=tls) as response:
            result = json.loads(response.read(16384))
        print("Public DNS status", result["Status"], "A records",
              sum(a["type"] == 1 for a in result.get("Answer", [])), flush=True)
    except (OSError, ValueError, KeyError) as exc:
        print("DNS diagnostic unavailable", type(exc).__name__, flush=True)


async def verify(gate, public, tls=None):
    url = ("wss://" if public else "ws://") + gate.host + ROUTE

    def client(headers):
        return connect(url, proxy=None, ssl=tls, open_timeout=5, close_timeout=2,
                       additional_headers=headers, compression=None, max_size=128)

    async def deny(headers):
        before = gate.rejected
        try:
            async with client(headers):
                raise RuntimeError("Unexpected access")
        except InvalidStatus as exc:
            if exc.response.status_code != 403 or gate.rejected <= before:
                raise

    await deny([])
    await deny([("Authorization", "Basic invalid")])
    valid = [("Authorization", gate.auth)]
    async with client(valid) as ws:
        if await asyncio.wait_for(ws.recv(), 4) != "ready" or not gate.used:
            raise RuntimeError("Invalid probe")
    await deny(valid)


def tunnel_command(address, ngrok):
    if ngrok:
        agent = Path(os.environ["LOCALAPPDATA"]) / "Microsoft/WindowsApps/ngrok.exe"
        return [str(agent), "http", "http://" + address, "--inspect=false",
                "--log=stdout", "--log-format=json"]
    with BIN.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise RuntimeError("Client verification failed")
    return [str(BIN), "tunnel", "--no-autoupdate", "--protocol", "http2",
            "--metrics", LOCAL + ":0", "--url", "http://" + address]


def ngrok_host(line):
    error = re.search(rb"ERR_NGROK_[0-9]+", line)
    if error:
        print(error.group().decode())
        raise RuntimeError("Agent rejected")
    try:
        event = json.loads(line)
    except ValueError:
        return None
    if isinstance(event, dict) and event.get("msg") == "started tunnel":
        match = re.fullmatch(r"https://([a-z0-9-]+[.]ngrok-free[.](?:app|dev))", str(event.get("url")))
        if not match:
            raise RuntimeError("Unexpected hostname")
        return match[1]


async def run(public=False, *, ngrok=False):
    gate = Gate()
    logger = logging.getLogger("madhu.probe")
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    async with serve(probe, LOCAL, 0, process_request=gate.check, logger=logger,
                     open_timeout=3, close_timeout=2, compression=None,
                     max_size=128, max_queue=1) as srv:
        address = LOCAL + ":" + str(srv.sockets[0].getsockname()[1])
        if not public:
            gate.host = address
            await verify(gate, False)
            print("Local access checks passed", flush=True)
            return
        import certifi
        tls = ssl.create_default_context(cafile=certifi.where())
        proc = await asyncio.create_subprocess_exec(
            *tunnel_command(address, ngrok),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        try:
            async with asyncio.timeout(75):
                while line := await proc.stdout.readline():
                    if ngrok:
                        gate.host = ngrok_host(line)
                        if gate.host:
                            break
                        continue
                    match = re.search(rb"https://([a-z0-9-]+[.]trycloudflare[.]com)\s", line)
                    if match:
                        gate.host = match[1].decode("ascii")
                    if b"Registered tunnel connection" in line and gate.host:
                        break
                else:
                    raise RuntimeError("Tunnel unavailable")
                print("Tunnel registered", flush=True)
                for attempt in range(12):
                    try:
                        await verify(gate, True, tls)
                        print("Public TLS, rejection, single use and replay checks passed")
                        return
                    except (OSError, InvalidStatus, TimeoutError) as exc:
                        if not ngrok and isinstance(exc, socket.gaierror) and attempt in (1, 7):
                            await asyncio.to_thread(dns_status, gate.host, tls)
                        print("Retry check", type(exc).__name__, getattr(exc, "errno", None), flush=True)
                        if gate.used or attempt == 11:
                            raise
                        await asyncio.sleep(5)
        finally:
            if proc.returncode is None:
                proc.terminate()
            await proc.wait()
            print("Tunnel stopped")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--public-probe"], ["--ngrok-probe"]):
        raise SystemExit("Use no arguments for local checks, --public-probe or --ngrok-probe")
    try:
        asyncio.run(run())
        if sys.argv[1:]:
            asyncio.run(run(True, ngrok=sys.argv[1] == "--ngrok-probe"))
    except Exception as error:
        print("Probe failed", type(error).__name__, getattr(getattr(error, "response", None), "status_code", ""))
        raise SystemExit(1)
