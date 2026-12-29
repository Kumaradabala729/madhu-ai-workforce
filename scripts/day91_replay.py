"""Prepare an offline, level-matched repeat of the first two Day 90 trials."""
import array
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import re
import secrets
import sys
import wave

ROOT = Path(__file__).resolve().parents[1] / "tmp"
SOURCE = ROOT / "day90/26b48f588b48"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def match_level(data):
    """Match whole-file RMS at -24 dBFS without limiting or increasing peaks above 90%."""
    with wave.open(io.BytesIO(data)) as src:
        if src.getparams()[:3] != (1, 2, 16000) or not 1600 <= src.getnframes() <= 160000:
            raise ValueError("Unexpected audio format or length")
        samples = array.array("h", src.readframes(src.getnframes()))
        if len(samples) != src.getnframes():
            raise ValueError("Truncated audio")
    if sys.byteorder != "little":
        samples.byteswap()
    rms = math.sqrt(sum(x*x for x in samples) / len(samples))
    if rms < 32:
        raise ValueError("Insufficient signal")
    gain = 32768 * 10**(-24/20) / rms
    if max(map(abs, samples))*gain > .9*32768:
        raise ValueError("Insufficient peak headroom")
    scaled = array.array("h", (round(x*gain) for x in samples))
    if sys.byteorder != "little":
        scaled.byteswap()
    output = io.BytesIO()
    with wave.open(output, "wb") as dst:
        dst.setparams((1, 2, 16000, 0, "NONE", ""))
        dst.writeframes(scaled.tobytes())
    return output.getvalue(), round(20*math.log10(gain), 3)


def order():
    # Each recording moves and each voice occupies two different slots.
    from itertools import permutations
    options = [p for p in permutations("ABCD") if all(a != b for a,b in zip(p, "ABCD"))]
    pairs = [(p, q) for p in options for q in options
             if p.index("D") != q.index("D")
             and all("ABCD".index(a) != ("ABCD".index(b)+1)%4 for a,b in zip(p,q))]
    return secrets.choice(pairs)


def main():
    raw = (SOURCE/"manifest.json").read_bytes()
    if digest(raw)[:12] != SOURCE.name:
        raise ValueError("Wrong source batch")
    records = json.loads(raw)
    html = (SOURCE/"Listen.html").read_text("utf8")
    matches = re.findall(r'base64,([A-Za-z0-9+/=]+)"></audio> <input name="([123][ABCD])"', html)
    if len(matches) != 12 or {k for _, k in matches} != set(records):
        raise ValueError("Incomplete source")
    clips = {}
    for encoded, key in matches:
        audio = base64.b64decode(encoded, validate=True)
        if digest(audio) != records[key]["sha256"]:
            raise ValueError("Wrong audio")
        clips[key] = audio
    manifest, cards = {}, []
    for n, positions in enumerate(order(), 1):
        controls = []
        for label, old in zip("ABCD", positions):
            key, original = str(n)+label, str(n)+old
            data, gain = match_level(clips[original])
            manifest[key] = dict(source=original, gain_db=gain, sha256=digest(data))
            encoded = base64.b64encode(data).decode("ascii")
            choices = "".join(f"<option>{i}</option>" for i in range(1, 11))
            controls.append(f"""<div><b>{key}</b>
<audio aria-label="Play {key}" controls preload="metadata" src="data:audio/wav;base64,{encoded}"></audio>
<select required aria-label="Score {key}" name="{key}"><option value="">Rate / 10</option>
{choices}<option value="fault">Playback problem</option></select></div>""")
        title = "Speaking to staff" if n == 1 else "Giving someone time"
        cards.append(f"<section><h2>{title}</h2>{''.join(controls)}</section>")
    raw = json.dumps(manifest, sort_keys=True).encode()
    batch = digest(raw)[:12]
    folder = ROOT / "day91" / batch
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"manifest.json").write_bytes(raw)
    page = """<!doctype html><html lang="te"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MADHU · Day 91</title><style>
body{background:#eff5f5;color:#112e40;max-width:800px;margin:auto;padding:20px;font:18px/1.55 system-ui}
section{background:white;border-radius:16px;padding:12px 24px;margin:20px 0}
div{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:12px 0}
audio{flex:1;min-width:195px}select,button{font:inherit;border-radius:10px;padding:9px;border:1px solid #789}
button{background:#13554b;color:white}</style>
<h1>MADHU · Day 91</h1><p>AI voices · Offline · No microphone</p>
<p>ఒక్కో క్లిప్ విని మాటలు ఎంత సహజంగా ఉన్నాయో పది మార్కుల్లో చెప్పండి. ఆడియో సరిగ్గా వినిపించకపోతే Playback problem ఎంచుకోండి.</p>
<p>Keep your volume steady. Choose 1–10 for voice quality or Playback problem if the clip failed.</p>
<form>""" + "".join(cards) + """
<button>Save ratings locally</button> <output></output></form><script>
const form=document.querySelector('form');
document.addEventListener('play',e=>{for(const a of document.querySelectorAll('audio'))if(a!==e.target)a.pause()},true);
form.onsubmit=e=>{
 e.preventDefault();
 const data=Object.fromEntries(new FormData(form));
 data.batch='""" + batch + """';
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
 a.download='madhu-day91-'+data.batch+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
 document.querySelector('output').textContent='Check Downloads for '+a.download;
};
</script></html>"""
    (folder/"Listen.html").write_text(page, "utf8")
    print(batch)


if __name__ == "__main__":
    main()
