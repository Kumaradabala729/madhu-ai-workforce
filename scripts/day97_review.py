"""Render a local paired listening study from previously approved synthetic WAVs."""
import base64
import hashlib
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import day88_live as live
import voice_panel as panel

# Hashes of paired recordings of the same six scripts. No remote fallback.
MALE = {
    "welcome": "e3e480b4f4bf987a5088c70bb5dbed53825a5fa66e1964c1f651dec317080a85",
    "fee": "dc4e3367b70dfe2cfd5aa2310d53e5f04c076ddb90d6794a8c01a50c2958de39",
    "empathy": "f88affd5438e60e5fd35afe44184c67ee95b6a4b04385e47e08a2160bc3f2750",
    "mixed": "2ab3ed8fc41be369337a14d7717e75610553b8c40c48ed810b2624d4c6921437",
    "schedule": "a53e36c509dceb7966fb545e7d2baa8f1234eb8c0b3cda2a1c979fe36cb6c4b1",
    "joke": "9d62cf736b94782cfb8be153892e4586f83321a45387e89bd8dc71ed9cc1f6aa",
}
DIMENSIONS = ["ఆంధ్ర తెలుగు సహజత్వం", "ఉచ్చారణ", "భావం", "విరామాలు", "Telugu + English",
              "Clarity", "Listening comfort"]
LABELS = ["పరిచయం", "ఫీజు", "వాయిదాలు", "కోడింగ్ కొత్త", "పేరు, తేదీ, సమయం", "సరదా మాట"]


def checked(topic, voice, digest):
    batch = "sarvam1" if topic == "fee" else "sarvam2"
    raw = (panel.OUT / batch / f"{topic}-{voice}.wav").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Voice fixture mismatch")
    return live.level_voice(raw)


def build():
    clips = live.kavitha_resources(panel.OUT)
    clips["clip/kavitha-schedule"] = checked("schedule", "kavitha_te_conversation",
        "422b34996bd5d6d3531eeb9d2d3231d778a2d29b2d04ab6cb02381e29534e83a")
    first = set(secrets.SystemRandom().sample(list(MALE), 3))
    cards, key = [], {}
    options = '<option value="">—</option>' + ''.join(f"<option>{i}</option>" for i in range(1,11))
    for index, (topic, heading) in enumerate(zip(MALE, LABELS, strict=True), 1):
        pair = [("Kavitha", clips["clip/kavitha-" + topic]),
                ("Srinath", checked(topic, "srinath_te_customer", MALE[topic]))]
        if topic in first:
            pair.reverse()
        parts = []
        for letter, (voice, data) in zip("AB", pair, strict=True):
            label = f"{index}{letter}"
            key[label] = dict(topic=topic, voice=voice, wav=hashlib.sha256(data).hexdigest())
            fields = "".join(f'<label>{title}<select name="{label}-{k}">{options}</select></label>'
                             for k, title in enumerate(DIMENSIONS))
            encoded = base64.b64encode(data).decode("ascii")
            parts.append(f"""<section><b>{label}</b>
<audio controls preload="none" src="data:audio/wav;base64,{encoded}"></audio>
<label>Overall<select name="{label}">{options}<option value="fault">Audio fault</option></select></label>
<details><summary>Detailed ratings</summary><div>{fields}</div></details></section>""")
        cards.append(f'<article><h2>{index} · {heading}</h2>{"".join(parts)}</article>')
    return panel.render(cards, key)


if __name__ == "__main__":
    print(build() / "Listen.html")
