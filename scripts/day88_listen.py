"""Local anonymous review copy with no model labels in the HTML."""
import hashlib
import json
import secrets
from pathlib import Path

from day88_cases import trials

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "tmp/day88"
rng = secrets.SystemRandom()


def build():
    run = secrets.token_hex(6)
    folder = OUT / run
    folder.mkdir()
    refs = {k: t for lang in ("te","mix","hi","en") for k,t,_,_ in trials(lang)}
    key, playlist = {}, {}
    for name in ("charvi","venkatesh","satvik","syspin"):
        root = OUT / "bench" / name
        for table in sorted(root.glob("tts-*.jsonl")):
            for row in map(json.loads, table.read_text().splitlines()):
                if not row["ok"]:
                    continue
                k = row["id"]
                data = (root / (k + ".wav")).read_bytes()
                if hashlib.sha256(data).hexdigest() != row["sha"]:
                    raise ValueError("Mismatched clip")
                clip = secrets.token_hex(7)
                (folder / (clip+".wav")).write_bytes(data)
                key[clip] = [name,k]
                playlist.setdefault(k.rsplit("-",1)[0],[]).append([clip,refs[k]])
    if len(key) != 290:
        raise ValueError("Missing benchmark assets")
    for topic, entries in playlist.items():
        normal = [r for r in entries if key[r[0]][1].endswith("-100")]
        rng.shuffle(normal)
        # Start with a matched, normal-speed blind comparison.
        rest = [r for r in entries if r not in normal]
        rng.shuffle(rest)
        playlist[topic] = normal + rest
    (folder/"key.json").write_text(json.dumps(key))
    page = (BASE/"docs/day-88-ratings.html").read_text("utf8")
    page = page.replace("/*LIST*/{}",json.dumps(playlist).replace("<",r"\u003c")).replace("RUN_ID",run)
    (OUT/"Rate.html").write_text(page,"utf8")
    print(run,len(key),len(playlist))


if __name__ == "__main__":
    build()
