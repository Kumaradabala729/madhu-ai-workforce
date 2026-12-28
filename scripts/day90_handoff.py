"""Blind offline review of Telugu handoff wording. No changes to live replies."""
import base64
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tmp/day90"
VARIANTS = {
    "direct": "నేను ఏఐని. కాల్ కలపలేనండి. ఆఫీసుకి నేరుగా ఫోన్ చేయండి.",
    "warm": "నేను ఏఐ సహాయకురాలిని. కాల్ కలపలేను కానీ, మీరు మా ఆఫీసుకి ఫోన్ చేయొచ్చండి.",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def page(clips, batch):
    cards = []
    for label, audio in clips.items():
        encoded = base64.b64encode(audio).decode("ascii")
        cards.append(f"""<article><strong>{label}</strong>
<audio controls preload="metadata" aria-label="{label}" src="data:audio/wav;base64,{encoded}"></audio>
<label>Naturalness <input name="{label}" required type="number" min="1" max="10"> / 10</label></article>""")
    return """<!doctype html><html lang="te"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MADHU · Day 90</title><style>
body{background:#edf4f5;color:#153044;margin:32px auto;padding:0 16px;max-width:780px;font:18px/1.6 system-ui}
article{display:flex;align-items:center;gap:16px;flex-wrap:wrap;padding:20px;background:white;margin:14px 0;border-radius:18px}
audio{flex:1;min-width:210px}input,button,select{font:inherit;padding:9px;border:1px solid #678;border-radius:10px}
button{background:#125956;color:white}input{width:60px}
</style><h1>MADHU · Day 90</h1><p>AI voice · Offline · No microphone</p>
<h2>మీ టీమ్‌తో మాట్లాడాలండి.</h2>
<p>మూడు సమాధానాలు వినండి. మాటలు, విరామాలు ఎంత సహజంగా ఉన్నాయో ఒక్కో దానికి పది మార్కుల్లో చెప్పండి.</p>
<form>""" + "".join(cards) + """
<select required name="preferred" aria-label="Preferred reply"><option value="">Choose a reply</option>
<option>A</option><option>B</option><option>C</option><option>Same</option><option>All need work</option></select>
<button>Save ratings locally</button></form><script>
document.addEventListener('play',e=>{for(const a of document.querySelectorAll('audio'))if(a!==e.target)a.pause()},true);
document.querySelector('form').onsubmit=e=>{
 e.preventDefault();
 const data=Object.fromEntries(new FormData(e.target));
 data.batch='""" + batch + """';
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
 a.download='madhu-day90-'+data.batch+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
</script></html>"""


def main():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "tmp/day85/run22"))
    import diagnostics as d
    d.flags()
    d.guard(True)
    prior = ROOT / "tmp/day89"
    raw = (prior / "manifest.json").read_bytes()
    if not digest(raw).startswith("7a209dc1501a"):
        raise ValueError("Expected the reviewed Day 89 baseline")
    row = json.loads(raw)["5A"]
    audio = (prior / "5A.wav").read_bytes()
    if digest(audio) != row["sha256"] or row["rate"] != 1.0:
        raise ValueError("Invalid baseline")
    cfg = d.Settings.model_validate(dict(d.settings.model_dump(),
        voice_enabled=True, voice_tts_enabled=True))
    provider = d.create_tts_provider(cfg, builder=d.build_syspin_provider)
    items = [("baseline", row["text"], audio)]
    for name, text in VARIANTS.items():
        d.guard()
        audio = provider.synthesize(d.TTSRequest(
            language="te", text=text, speaking_rate=1.0)).audio_data
        d.guard()
        items.append((name, text, audio))
    secrets.SystemRandom().shuffle(items)
    clips, manifest = {}, {}
    for label, (name, text, audio) in zip("ABC", items, strict=True):
        meta = d.validate_wav_audio(audio, configuration=cfg)
        manifest[label] = dict(variant=name, text=text, rate=1.0,
                               seconds=meta.duration_seconds, sha256=digest(audio))
        clips[label] = audio
    if len(set(clips.values())) != 3:
        raise ValueError("Duplicate clip")
    d.flags()
    raw = json.dumps(manifest, sort_keys=True).encode()
    batch = digest(raw)[:12]
    folder = OUTPUT / batch
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_bytes(raw)
    (folder / "Listen.html").write_text(page(clips, batch), "utf8")
    print(batch, sorted(round(item["seconds"], 2) for item in manifest.values()))


if __name__ == "__main__":
    main()
