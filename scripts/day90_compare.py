"""Compare matched local recordings and prepare a blind review without uploading audio."""
import base64
import hashlib
import json
from pathlib import Path
import secrets
import statistics

ROOT = Path(__file__).resolve().parents[1] / "tmp"
VOICES = ("syspin", "venkatesh", "charvi", "satvik")
TOPICS = {"te-handoff-100": "Human assistance", "te-objection-100": "Reassurance",
          "mix-callback-100": "Telugu and English"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect():
    acoustic = json.loads((ROOT / "day88/acoustics.json").read_bytes())
    audio = {}
    for voice in VOICES:
        folder = ROOT / "day88/bench" / voice
        audio[voice] = {}
        for lang in ("te", "mix"):
            rows = []
            failed = set()
            for line in (folder / f"stt-{lang}.jsonl").read_text("utf8").splitlines():
                row = json.loads(line)
                if row["rate"] != 1:
                    continue
                key = row["id"]
                if row["voice"] != voice or not key.startswith(lang+"-"):
                    raise ValueError("Unusable trial")
                if not key.replace("-", "").isalnum() or key in audio[voice]:
                    raise ValueError("Invalid clip ID")
                data = (folder / (key+".wav")).read_bytes()
                if digest(data) != row["sha"]:
                    raise ValueError("Mismatched clip")
                if not row["ok"]:
                    failed.add(key)
                    print(voice, key, "failed attempt", row["failure"])
                    continue
                failed.discard(key)
                rows.append(row)
                audio[voice][key] = data
            if failed or len(rows) != {"te": 12, "mix": 8}[lang]:
                raise ValueError("Incomplete comparison")
            gaps = [gap for r in rows for gap in acoustic[voice+"/"+r["id"]]["quiet_gaps_ms"]]
            print(voice, lang, len(rows), "edits", sum(r["edits"] for r in rows),
                  "chars", sum(r["characters"] for r in rows), "hits",
                  sum(bool(r["entity_hit"]) for r in rows), "median quiet gap ms",
                  statistics.median(gaps) if gaps else None)
    if any(set(records) != set(audio[VOICES[0]]) for records in audio.values()):
        raise ValueError("Unmatched prompts")
    regional = json.loads((ROOT / "day85/run22/regional.json").read_bytes())
    for voice in ("female", "male"):
        cases = {r["key"]: r for r in regional}
        group = [cases[f"{voice}-{i:02d}"] for i in range(2, 14)]
        print(voice, "regional edits", sum(r["edits"] for r in group),
              "chars", sum(r["length"] for r in group),
              "place misses", [r["key"] for r in group if not r["term_hits"][0]])
    return audio


def main():
    audio = collect()
    voices = list(VOICES)
    secrets.SystemRandom().shuffle(voices)
    cards, manifest = [], {}
    for i, (key, topic) in enumerate(TOPICS.items()):
        controls = []
        for label, voice in zip("ABCD", voices[i:]+voices[:i], strict=True):
            data = audio[voice][key]
            ident = str(i+1) + label
            manifest[ident] = dict(voice=voice, prompt=key, sha256=digest(data))
            controls.append(f'<label>{label} <audio controls preload="none" src="data:audio/wav;base64,{base64.b64encode(data).decode()}"></audio> <input name="{ident}" type="number" min="1" max="10" required> /10</label>')
        cards.append(f"<article><h2>{i+1} · {topic}</h2>"+"".join(controls)+"</article>")
    raw = json.dumps(manifest, sort_keys=True).encode()
    batch = digest(raw)[:12]
    folder = ROOT / "day90" / batch
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_bytes(raw)
    page = """<!doctype html><html lang="te"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MADHU · Telugu voice review</title><style>
body{background:#edf4f5;color:#163145;max-width:720px;margin:auto;padding:20px;font:18px/1.5 system-ui}
article{background:white;border-radius:16px;padding:12px 22px;margin:18px 0}
label{display:flex;align-items:center;gap:10px;margin:14px 0}audio{flex:1;min-width:90px}
input,button{font:inherit;border-radius:8px;padding:8px;border:1px solid #789}
input{width:55px}button{background:#15594c;color:white}</style>
<h1>MADHU · Day 90</h1><p>Four synthetic voices · Offline · No microphone</p>
<p>ప్రతి క్లిప్ విని, మాటలు, విరామాలు, భావం ఎంత సహజంగా ఉన్నాయో పది మార్కుల్లో చెప్పండి.</p>
<p>Voice order changes in each group. Rate each clip from 1 to 10.</p>
<form>""" + "".join(cards) + """
<button>Save ratings locally</button></form>
<script>
document.addEventListener('play',e=>{for(const a of document.querySelectorAll('audio'))if(a!==e.target)a.pause()},true);
document.querySelector('form').onsubmit=e=>{
 e.preventDefault();
 const data=Object.fromEntries(new FormData(e.target));
 data.batch='""" + batch + """';
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
 a.download='madhu-day90-voices-'+data.batch+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
</script></html>"""
    (folder / "Listen.html").write_text(page, "utf8")
    print(batch)


if __name__ == "__main__":
    main()
