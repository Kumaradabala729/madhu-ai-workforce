"""Compare local recognition of the same 26 synthetic fee replies over three media paths."""
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import day88_live as lab
import day91_recovery as fixtures
from day101_call import Format, Rehearsal, encode


def raw(data, rate):
    with wave.open(io.BytesIO(data)) as source:
        if source.getparams()[:3] != (1, 2, rate):
            raise ValueError("Unexpected fixture format")
        pcm = source.readframes(source.getnframes())
        if len(pcm) != 2*source.getnframes():
            raise ValueError("Incomplete fixture")
        return pcm


def drain(call):
    count = 0
    while call.state == "playing":
        if len(call.play()) != call.fmt.frame_bytes:
            raise RuntimeError("Playback error")
        count += 1
    return count


def exchange(call, source, sequence, worker, previous, turn):
    call.speech_start()
    for packet in encode(source, 16000, call.fmt):
        call.receive(sequence, packet)
        sequence += 1
    ticket, decoded = call.finish_turn()
    return ticket, sequence, recognize(decoded, worker, previous, turn)


def recognize(decoded, worker, previous, turn):
    segment = subprocess.run(["node", "scripts/day90_probe.cjs", "clean"],
                             input=decoded, stdout=subprocess.PIPE, check=True, timeout=10).stdout
    if not segment:
        return {"route": "segmentation"}
    result = worker((segment, "te", previous, turn))
    if result.get("failure") == "no_speech":
        return {"route": "no_speech"}
    if "failure" in result:
        raise RuntimeError(result["failure"])
    return result


def play_result(call, ticket, result, encoded):
    if result["route"] == "stop":
        call.disconnect()
        return
    if result["route"] in ("clarify", "segmentation", "no_speech"):
        name = "clip/kavitha-listen"
    else:
        name = "clip/" + result["clip"]
    call.reply(ticket, encoded[name])


def caller_audio():
    budget = (ROOT/"tmp/voice-study/conversation/budget.wav").read_bytes()
    if hashlib.sha256(budget).hexdigest() != "8b589682b2a8de97c99afae4d202f83a1da4a0f46b8f71a4bde618d30e5ffaf8":
        raise ValueError("Unexpected synthetic payment fixture")
    for key in ("python_course_full", "java_full", "budget", "stop"):
        data = budget if key == "budget" else fixtures.read_clip(
            "syspin-" + key, fixtures.CASES[key][0])
        yield key, raw(data, 16000)


def conversation(fmt, worker, encoded, guard):
    call = Rehearsal(fmt)
    routes = []
    previous, sequence = "unknown", 0
    try:
        call.answer(encoded["clip/kavitha-welcome"])
        drain(call)
        for index, (key, source) in enumerate(caller_audio(), 1):
            guard(True)
            ticket, sequence, result = exchange(call, source, sequence, worker, previous, index)
            route = result["route"]
            routes.append(route)
            if route == "python_fee" and index != 1:
                raise RuntimeError("Stale price")
            play_result(call, ticket, result, encoded)
            if call.state == "ended":
                break
            if route == "fee_unavailable" and result.get("clip") == "kavitha-repair":
                previous = lab.JAVA_FEE_UNAVAILABLE
            elif route == "python_fee":
                previous = "Python"
            elif result.get("metrics", {}).get("clarification") == "course_unresolved":
                previous = lab.PENDING_FEE
            else:
                previous = "unknown"
            if key == "budget":
                call.play()  # Simulate stop beginning during the first audio packet.
            else:
                drain(call)
        print(fmt.name, "continuous", routes, "interruptions", call.interruptions, flush=True)
    finally:
        call.disconnect()


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    os.chdir(ROOT)
    import diagnostics as d
    d.flags()
    d.guard(True)
    replies = lab.kavitha_resources(ROOT / "tmp/voice-study")
    worker = lab.Recognizer(True)
    turn = 0
    baseline = {}
    try:
        for fmt in Format:
            encoded = {name: encode(raw(wav, 24000), 24000, fmt) for name, wav in replies.items()}
            outcomes = {}
            for voice in ("syspin", "venkatesh"):
                for key, (text, expected) in fixtures.CASES.items():
                    d.guard(True)
                    turn += 1
                    source = raw(fixtures.read_clip(voice+"-"+key, text), 16000)
                    call = Rehearsal(fmt)
                    try:
                        call.answer(encoded["clip/kavitha-welcome"])
                        drain(call)
                        # Day 91 fixtures answer an already pending fee clarification.
                        ticket, _, result = exchange(call, source, 0, worker, lab.PENDING_FEE, turn)
                        route = result["route"]
                        if route == "python_fee" and expected != "python_fee":
                            raise RuntimeError("Wrong course price")
                        play_result(call, ticket, result, encoded)
                        drain(call)
                        outcomes[(voice,key)] = (route,expected)
                    finally:
                        call.disconnect()
            if fmt is Format.PCM16:
                baseline = outcomes
            print(fmt.name, "correct", sum(a==b for a,b in outcomes.values()), "/", len(outcomes),
                  "changed from baseline", sum(v!=baseline[k] for k,v in outcomes.items()), flush=True)
            for expected in sorted({b for a,b in outcomes.values()}):
                rows = [a for a,b in outcomes.values() if b==expected]
                print(expected, rows.count(expected), "/", len(rows),
                      "misses", [a for a in rows if a!=expected], flush=True)
            conversation(fmt, worker, encoded, d.guard)
    finally:
        worker.close()
    d.flags()
    d.guard(True)


if __name__ == "__main__":
    main()
