"""Offline paired Telugu listening lab on the prepared Day 85 laptop."""
import base64
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tmp/day89"


def scenarios():
    from app.services.course_guidance import customer_guidance
    from app.services.llm_service import PLAYFUL_OPENERS
    for question in ("ఏ కోర్సు తీసుకోవాలి", "ఫీజు ఎక్కువ అండి", "డెమో క్లాస్ కావాలి",
                     "ఆలోచించి చెప్తాను", "మీ టీమ్ తో మాట్లాడాలి"):
        reply = customer_guidance(question, "te", (), ())
        if not reply:
            raise ValueError("Missing reviewed response")
        yield question, reply
    opener = "హలో, నీకు కూడా హోంవర్క్ ఉంటుందా"
    yield opener, PLAYFUL_OPENERS[opener]


def page(cards, batch):
    return """<!doctype html><html lang="te"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MADHU • Day 89</title><style>
body{background:#f2f5fa;color:#122845;max-width:800px;margin:auto;padding:20px;font:18px/1.6 system-ui}
article{background:white;padding:20px;border-radius:18px;margin:20px 0}
audio{width:90%;vertical-align:middle;margin:6px}
select,button,input{padding:12px;font:inherit;border:1px solid #668;border-radius:10px}
button{color:white;background:#125956} h2{font-size:1.15em} input{width:70px}
</style><h1>MADHU · Day 89</h1>
<p>AI voice • Local playback only • No microphone</p>
<p>ప్రతి జంటలో ఏది సహజంగా అనిపించిందో ఎంచుకోండి. మాటల వేగం, విరామాలు, ఉచ్చారణ గమనించండి.</p>
<form>""" + "".join(cards) + """
<label>Overall naturalness (1–10) <input name="overall" type="number" required min="1" max="10"></label>
<button>Save ratings locally</button></form>
<script>
document.addEventListener('play',e=>{for(const a of document.querySelectorAll('audio'))if(a!==e.target)a.pause()},true);
document.querySelector('form').onsubmit=e=>{
 e.preventDefault();
 const data=Object.fromEntries(new FormData(e.target));
 data.batch='""" + batch + """';
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify(data)],{type:'application/json'}));
 a.download='madhu-day89-'+data.batch+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
</script></html>"""


def main(check):
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "tmp/day85/run22"))
    import diagnostics as d
    d.flags()
    d.guard(True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if check:
        model, cfg = d.stt("te")
        manifest = json.loads((OUTPUT / "manifest.json").read_text("utf8"))
    else:
        cfg = d.Settings.model_validate(dict(d.settings.model_dump(),
            voice_enabled=True, voice_tts_enabled=True))
        model = d.create_tts_provider(cfg, builder=d.build_syspin_provider)
        manifest = {}
    cards, scores = [], []
    for i, (question, reply) in enumerate(scenarios(), 1):
        card = f"<article><h2>{i}. {html.escape(question)}</h2>"
        for label, rate in zip("AB", (1.0, 1.06) if i % 2 else (1.06, 1.0)):
            key = f"{i}{label}"
            path = OUTPUT / (key + ".wav")
            d.flags()
            d.guard()
            if check:
                audio = path.read_bytes()
                row = manifest[key]
                if (hashlib.sha256(audio).hexdigest() != row["sha256"]
                        or reply != row["text"] or rate != row["rate"]):
                    raise ValueError("Changed sample")
                scores.append(d.score(model, cfg, "te", key, audio, reply))
            else:
                start = time.perf_counter()
                audio = model.synthesize(d.TTSRequest(
                    language="te", text=reply, speaking_rate=rate)).audio_data
                elapsed = round(time.perf_counter() - start, 3)
                meta = d.validate_wav_audio(audio, configuration=cfg)
                path.write_bytes(audio)
                manifest[key] = dict(text=reply, rate=rate, seconds=elapsed,
                                     duration=meta.duration_seconds,
                                     sha256=hashlib.sha256(audio).hexdigest())
                encoded = base64.b64encode(audio).decode("ascii")
                card += f'<div>{label}<audio controls preload="metadata" src="data:audio/wav;base64,{encoded}"></audio></div>'
                print(key, elapsed, meta.duration_seconds, flush=True)
            d.guard()
        cards.append(card + f"""<p>{html.escape(reply)}</p><select required name="pair{i}">
<option value="">Choose one</option><option>A</option><option>B</option>
<option>Same</option><option>Both need work</option></select></article>""")
    d.flags()
    if check:
        if any("failure" in score for score in scores):
            raise ValueError("Transcription failed")
        (OUTPUT / "scores.json").write_text(json.dumps(scores), "utf8")
    else:
        raw = json.dumps(manifest, sort_keys=True)
        batch = hashlib.sha256(raw.encode()).hexdigest()[:12]
        (OUTPUT / "manifest.json").write_text(raw, "utf8")
        (OUTPUT / "Listen.html").write_text(page(cards, batch), "utf8")


if __name__ == "__main__":
    main(sys.argv[1:] == ["--check"])
