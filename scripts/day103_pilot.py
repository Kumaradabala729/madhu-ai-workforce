"""One inbound owner-only development call. No outbound API or cloud STT."""
import asyncio
import base64
from getpass import getpass
import logging
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed
from day103_exotel import Progress, identifier, indian_mobile, session
from day103_probe import Gate, LOCAL, ROUTE, ngrok_host, tunnel_command
from day103_replay import Format, clip_bank, prior, warm_local


def masked_input(prompt):
    if os.name != "nt":
        return getpass(prompt)
    import msvcrt
    print(prompt, end="", flush=True)
    chars = []
    while True:
        key = msvcrt.getwch()
        if key in ("\r", "\n"):
            print()
            return "".join(chars)
        if key in ("\x00", "\xe0"):
            msvcrt.getwch()
            continue
        if key == "\x03":
            raise KeyboardInterrupt
        if key in ("\b", "\x1b"):
            count = len(chars) if key == "\x1b" else min(len(chars), 1)
            if count:
                del chars[-count:]
                print("\b \b" * count, end="", flush=True)
        elif key == "\x16":
            print("\nUse right-click to paste, or type manually. Input cleared.")
            chars.clear()
            print(prompt, end="", flush=True)
        elif key.isprintable():
            if len(chars) >= 256:
                raise SystemExit("Input too long. Cancelled.")
            chars.append(key)
            print("*", end="", flush=True)


def ask_private(label, validate, hint):
    while True:
        value = masked_input(label + ": ").strip()
        if not value:
            print("Nothing entered. Type until you see stars, then press Enter.")
            continue
        try:
            return validate(value)
        except ValueError:
            print(hint)


class SecureGate(Gate):
    def check(self, ws, request):
        if request.headers.get_all("X-Forwarded-Proto") != ["https"]:
            self.rejected += 1
            return ws.respond(403, "Denied")
        return super().check(ws, request)


class OwnerTrial:
    def __init__(self, account, mobile, clips, worker):
        self.account = identifier(account)
        self.mobile = indian_mobile(mobile)
        self.clips = clips
        self.worker = worker
        self.gate = SecureGate()
        self.done = asyncio.Event()
        self.report = None
        self.progress = Progress()
        self.outcome = "setup"
        self.shutdown_reason = None

    def summary(self):
        p = self.progress
        if not p.opened:
            if self.gate.used:
                stage = "upgrade incomplete"
            elif self.gate.rejected:
                stage = "handshake rejected"
            else:
                stage = "no handshake observed"
        elif not p.connected:
            stage = "socket opened, no valid connected event"
        elif not p.started:
            stage = "no valid call start"
        elif p.greeting_ms is None:
            stage = "start accepted, greeting send incomplete"
        elif p.first_mark_ms is None:
            stage = "greeting sent, no playback acknowledgment"
        else:
            stage = "playback acknowledged"
        return dict(outcome=self.shutdown_reason or self.outcome, stage=stage, rejected=self.gate.rejected,
                    greeting_ms=p.greeting_ms, first_mark_ms=p.first_mark_ms,
                    frames=p.frames, turns=p.turns, clears=p.clears, marks=p.marks,
                    contact_refusal=p.contact_refusal, handoff=p.handoff,
                    clarifications=p.clarifications, echo_frames=p.echo_frames,
                    first_reply_ms=p.first_reply_ms, slowest_reply_ms=p.slowest_reply_ms)

    def endpoint(self):
        if not self.gate.host or self.gate.used or self.done.is_set():
            raise RuntimeError("Inactive trial")
        userinfo = base64.b64decode(self.gate.auth.split()[1]).decode("ascii")
        return "wss://" + userinfo + "@" + self.gate.host + ROUTE

    async def handle(self, ws):
        self.outcome = "session interrupted"
        try:
            self.report = await session(ws, self.account, Format.PCM8, self.clips,
                                        self.worker, permitted_caller=self.mobile,
                                        progress=self.progress)
            self.outcome = "stop received"
        except ConnectionClosed:
            self.outcome = "socket disconnected"
        except TimeoutError:
            self.outcome = "session timeout"
            await ws.close(1008, "Trial unavailable")
        except Exception:
            self.outcome = "session rejected or failed"
            await ws.close(1008, "Trial unavailable")
        finally:
            self.done.set()


async def wait_for_trial(trial, process, seconds=300):
    complete = asyncio.create_task(trial.done.wait())
    exited = asyncio.create_task(process.wait())
    try:
        ready, _ = await asyncio.wait((complete, exited), timeout=seconds,
                                      return_when=asyncio.FIRST_COMPLETED)
        if complete in ready:
            return
        trial.shutdown_reason = "tunnel exited" if exited in ready else "trial expired"
        raise RuntimeError("Trial closed")
    finally:
        for task in (complete, exited):
            task.cancel()
        await asyncio.gather(complete, exited, return_exceptions=True)


async def pilot(trial, present):
    logger = logging.getLogger("madhu.owner.trial")
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    async with serve(trial.handle, LOCAL, 0, process_request=trial.gate.check, logger=logger,
                     open_timeout=3, close_timeout=2, compression=None,
                     max_size=4096, max_queue=8) as server:
        address = LOCAL + ":" + str(server.sockets[0].getsockname()[1])
        process = await asyncio.create_subprocess_exec(
            *tunnel_command(address, True), stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT)
        try:
            async with asyncio.timeout(30):
                while line := await process.stdout.readline():
                    trial.gate.host = ngrok_host(line)
                    if trial.gate.host:
                        break
                else:
                    raise RuntimeError("Agent unavailable")
            trial.outcome = "waiting"
            present(trial.endpoint())
            await wait_for_trial(trial, process)
            if trial.report is None:
                raise RuntimeError("Trial failed")
            return trial.report
        finally:
            trial.gate.host = None
            if process.returncode is None:
                process.terminate()
            await process.wait()


def main():
    if sys.argv[1:] != ["--approved-owner-call"] or not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit("Requires a private interactive terminal and explicit owner approval.")
    import diagnostics as d
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    d.flags()
    d.guard(True)
    print("MADHU private trial | Type or paste. Esc clears the field. Ctrl+C cancels.")
    print("Use only the Account SID value. Never enter an API key or token.")
    account = ask_private("Exotel Account SID", identifier,
                          "Use just the SID without a label, spaces or web address.")
    mobile = ask_private("Registered mobile", indian_mobile,
                         "Enter your 10-digit Indian mobile without spaces.")
    if input("Confirm owner consent, trial costs checked and recording OFF. Type APPROVE: ") != "APPROVE":
        raise SystemExit("Cancelled")
    d.guard(True)
    bank = clip_bank(Format.PCM8)
    d.guard(True)
    worker = prior.lab.Recognizer(True)
    try:
        print("Checking local speech before starting the timer...", flush=True)
        print("Local speech preparation ms", warm_local(worker, d.guard))
        trial = OwnerTrial(account, mobile, bank, worker)
        def present(url):
            print("Private single-use Voicebot URL. Do not share or screenshot. Remove after testing.")
            print(url, flush=True)
        try:
            asyncio.run(pilot(trial, present))
        finally:
            print("Local diagnostic summary", trial.summary(), flush=True)
    finally:
        worker.close()
        d.flags()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit("Pilot closed: " + type(error).__name__) from None
