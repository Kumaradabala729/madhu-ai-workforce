"""Make a private, offline listening panel from synthetic experiment files."""
import base64
import hashlib
import io
import json
import math
from pathlib import Path
import secrets
import wave
import array
import sys

OUT = Path(__file__).resolve().parents[1]/"tmp/voice-study"
DIMENSIONS = ("Naturalness", "Pronunciation", "Expression", "Intonation", "Rhythm",
              "Speed", "Telugu fluency", "English fluency", "Switching", "Comfort",
              "Professionalism", "Continuity")
TOPICS = ("clarify", "budget", "closing", "fee", "switch", "en-repair",
          "greeting", "callback", "technical", "emi", "handoff", "demo", "en-help")


def match(data):
    with wave.open(io.BytesIO(data)) as w:
        if w.getparams()[:3] != (1, 2, 16000):
            raise ValueError("Format")
        samples = array.array("h", w.readframes(w.getnframes()))
        if len(samples) != w.getnframes() or not samples:
            raise ValueError("Length")
    if sys.byteorder != "little":
        samples.byteswap()
    rms = math.sqrt(sum(x*x for x in samples)/len(samples))
    if rms < 32:
        raise ValueError("Low level")
    return samples, rms, max(map(abs, samples))


def build():
    rows = {}
    for name in ("syspin", "venkatesh"):
        for line in (OUT/name/"metrics.jsonl").read_text().splitlines():
            r = json.loads(line)
            data = (OUT/name/(r["key"]+".wav")).read_bytes()
            if hashlib.sha256(data).hexdigest()!=r["sha"] or name!=r["voice"]:
                raise ValueError("Mismatch")
            rows.setdefault(r["key"].rsplit("-",1)[0], []).append((r, data, match(data)))
    cards, key = [], {}
    rng = secrets.SystemRandom()
    for index, topic in enumerate(TOPICS, 1):
        group = rows[topic]
        if len(group) != (2 if topic.startswith("en-") else 4):
            raise ValueError("Incomplete topic")
        rng.shuffle(group)
        target = min([32768*10**(-24/20)] + [.88*32768*rms/peak for _,_,(_,rms,peak) in group])
        controls=[]
        for j,(r, raw, (samples, rms, peak)) in enumerate(group):
            label = str(index)+chr(65+j)
            gain = target/rms
            scaled = array.array("h", (round(x*gain) for x in samples))
            if sys.byteorder != "little":
                scaled.byteswap()
            b=io.BytesIO()
            with wave.open(b,"wb") as w:
                w.setparams((1,2,16000,0,"NONE",""))
                w.writeframes(scaled.tobytes())
            data=b.getvalue()
            key[label]=dict(voice=r["voice"], trial=r["key"],gain=gain, original=r["sha"],
                             pcm=hashlib.sha256(data[44:]).hexdigest())
            encoded=base64.b64encode(data).decode("ascii")
            opts='<option value="">—</option>'+''.join(f'<option>{i}</option>' for i in range(1,11))
            fields=''.join(f'<label>{title}<select name="{label}-{k}">{opts}</select></label>'
                           for k,title in enumerate(DIMENSIONS))
            controls.append(f"""<section><b>{label}</b><audio controls preload="none"
 src="data:audio/wav;base64,{encoded}"></audio><label>Overall
 <select name="{label}">{opts}<option value="fault">Audio fault</option></select></label>
 <details><summary>Detailed ratings</summary><div>{fields}</div></details></section>""")
        cards.append(f'<article><h2>{index} · {topic.replace("-"," ").title()}</h2>{"".join(controls)}</article>')
    render(cards, key)


def render(cards, key):
    raw=json.dumps(key,sort_keys=True).encode()
    batch=hashlib.sha256(raw).hexdigest()[:12]
    folder=OUT/batch
    folder.mkdir(exist_ok=True)
    (folder/"blind.json").write_bytes(raw)
    page="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MADHU · Listening study</title><style>
body{font:17px/1.5 system-ui;background:#eef4f4;color:#142c42;max-width:850px;margin:auto;padding:16px}
article,footer{background:white;padding:14px 22px;border-radius:16px;margin:16px 0}h2{margin:5px 0}
section{padding:14px 0;border-top:1px solid #ccd}audio{width:61%;vertical-align:middle;margin:5px}
select,button{font:inherit;padding:7px;border-radius:8px;border:1px solid #699;margin-left:5px}
summary{cursor:pointer;color:#126258}div{display:grid;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));gap:9px}
footer{position:sticky;bottom:0;background:#10364a;color:white}button{background:#bff3de;color:#123}
@media(max-width:620px){audio{width:85%}body{padding:7px}}</style>
<h1>MADHU · Voice study</h1><p>Offline synthetic speech · Fictional information · No microphone</p>
<p lang="te">ముందు మొదటి మూడు గ్రూపులు వినండి. సహజంగా అనిపించిన తీరుకి పది మార్కుల్లో చెప్పండి.</p>
<p>Use the same volume throughout. Listen to each version before scoring. Rate 1 (poor) to 10 (excellent). Leave inapplicable items blank. Save before closing. A saved file can be reloaded on this page.</p>
<form>"""+"".join(cards)+"""<footer><output></output> <button>Save locally</button> <label>Resume <input type=file accept=".json"></label></footer></form>
<script>
const batch='"""+batch+"""', form=document.querySelector('form'), fields=[...form.querySelectorAll('select')];
const overall=fields.filter(x=>!x.name.includes('-'));
const progress=()=>document.querySelector('output').textContent=overall.filter(x=>x.value).length+' / '+overall.length+' overall';
document.addEventListener('play',e=>{for(const a of document.querySelectorAll('audio'))if(a!==e.target)a.pause()},true);
progress();form.addEventListener('change',progress);
form.querySelector('input').onchange=async e=>{
 const file=e.target.files[0];if(!file)return;
 try{if(file.size>64000)throw Error();const data=JSON.parse(await file.text());
 if(data.batch!==batch||!data.scores||!fields.every(f=>!(f.name in data.scores)||[...f.options].some(o=>o.value===data.scores[f.name])))throw Error();
 for(const f of fields)f.value=data.scores[f.name]||'';progress()}catch{alert('Invalid review or different batch')}
};
form.onsubmit=e=>{e.preventDefault();
 const scores=Object.fromEntries(fields.filter(f=>f.value).map(f=>[f.name,f.value]));
 if(!Object.keys(scores).length){alert('Rate a clip first');return}
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([JSON.stringify({batch,scores})],{type:'application/json'}));
 a.download='madhu-review-'+batch+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)};
</script></html>"""
    (folder/"Listen.html").write_text(page,"utf8")
    print(batch)
    return folder


if __name__=="__main__":
    build()
