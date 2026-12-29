"""Synthetic offline factorial study. Never reads the private call. Run one voice at a time."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import wave
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tmp/voice-study"
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tmp/day85/run22")]

# Customer intent, earlier fixture or service wording, proposed spoken wording.
# Amounts and courses are fictional. No action is executed.
PAIRS = {
    "greeting": ("హలో", "నమస్కారమండి. నేను మాయ, మీ ఏఐ సహాయకురాలిని.",
                 "హలో అండి, నేను మాయ. మీ ఏఐ అసిస్టెంట్. ఏం తెలుసుకోవాలండి?"),
    "fee": ("కోర్సు ఫీజు ఎంత?", "కోర్సు ఫీజు ఎనిమిది వేల రూపాయలు. వాయిదాల వివరాలు కావాలా?",
            "ఫీజు ఎనిమిది వేల రూపాయలండి. వాయిదాల గురించి కూడా చెప్పనా?"),
    "budget": ("ఫీజు ఎక్కువ అండి", "అర్థమైందండి. బడ్జెట్ దాటితే ఇబ్బందే. వాయిదాల అవకాశం ఉందేమో మా బృందాన్ని అడగాలనుకుంటున్నారా?",
               "అర్థమైందండి, బడ్జెట్ దాటితే ఇబ్బందే. వాయిదాలు ఉన్నాయో మా టీముని అడగొచ్చు."),
    "emi": ("వాయిదాల్లో కట్టొచ్చా?", "వాయిదాల వివరాలు నేను నిర్ధారించలేనండి. మొత్తం ఖర్చు, అదనపు ఛార్జీల గురించి కూడా మా బృందాన్ని అడగండి.",
            "ఈఎంఐ ఉందో నాకు ఖచ్చితంగా తెలియదండి. మొత్తం ఖర్చు, అదనపు ఛార్జీలు మా టీముని అడగండి."),
    "clarify": ("నేను అడిగింది అది కాదు", "క్షమించండి, మీ మాట తప్పుగా అర్థం చేసుకున్నాను. మీరు ఏ విషయం గురించి అడిగారు?",
                "క్షమించండి. మీ ప్రశ్న ఇంకోసారి చెప్తారా?"),
    "technical": ("టెక్నికల్ కోర్సులు", "ఆర్టిఫిషియల్ ఇంటెలిజెన్స్ కోర్సు మీద ఆసక్తి ఉందా?",
                  "మీకు ఆర్టిఫిషియల్ ఇంటెలిజెన్స్ నేర్చుకోవాలని ఉందా?"),
    "callback": ("నాకు కాల్ రాలేదు", "కాల్ కోసం ఎదురుచూశారు కదా, సారీ అండి. మళ్ళీ ఎప్పుడు మాట్లాడితే మీకు వీలవుతుంది?",
                 "సారీ అండి, మీరు కాల్ కోసం చూశారు కదా. ఎప్పుడు మాట్లాడితే మీకు వీలు?"),
    "handoff": ("మీ టీమ్ తో మాట్లాడాలి", "నేను ఏఐ సహాయకురాలిని. ఇక్కడి నుంచి కాల్ కలపలేనండి. దయచేసి ఆఫీసుని నేరుగా సంప్రదించండి.",
                "నేను ఏఐ అసిస్టెంట్. ఇక్కడి నుంచి కాల్ కలపలేనండి. ఆఫీసుకి నేరుగా ఫోన్ చేయండి."),
    "closing": ("నాకు ఆసక్తి లేదు", "సరేనండి. మీ సమయానికి ధన్యవాదాలు.", "సరేనండి, మీ సమయానికి ధన్యవాదాలు."),
    "demo": ("డెమో కావాలి", "డెమోకి మీకు ఏ సమయం వీలవుతుందండి? ఖాళీ ఉందో లేదో మా బృందం చెప్పాలి.",
             "డెమోకి ఎప్పుడు వీలండి? ఆ టైముకి ఖాళీ ఉందో మా టీమ్ చెప్పాలి."),
    "switch": ("తెలుగులో మాట్లాడతారా?", "అవునండి. తప్పకుండా.", "అవునండి, తప్పకుండా."),
    "en-help": ("Hello", "How can I help you today?", "How can I help you today?"),
    "en-repair": ("Can you repeat that?", "Could you please clarify which course or service you are asking about?",
                  "Sure. Which course did you mean?"),
}


def main(voice):
    os.chdir(ROOT)
    import diagnostics as d
    from day88_bench import resource_peak, piper
    from app.services.voice_providers import syspin_provider as sy
    import numpy as np
    d.flags()
    d.guard(True)
    folder = OUT / voice
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cfg = d.Settings.model_validate(dict(d.settings.model_dump(), voice_enabled=True, voice_tts_enabled=True))
    if voice == "syspin":
        provider = d.create_tts_provider(cfg, builder=d.build_syspin_provider)
    elif voice == "venkatesh":
        render = piper(d)
        from piper_tts import PiperVoice
    else:
        raise ValueError("Unknown voice")
    setup = time.perf_counter()-started
    previous = None
    with (folder/"metrics.jsonl").open("w", encoding="utf8") as log:
        for index, (topic, texts) in enumerate(PAIRS.items()):
            lang = "en" if topic.startswith("en-") else "te"
            if lang == "en" and voice == "venkatesh":
                continue
            for variant in ((1, 2) if index % 2 == 0 else (2, 1)):
                free = d.guard(True)
                key = topic+"-"+str(variant)
                blocks, times = [], []
                text = texts[variant]
                start, cpu = time.perf_counter(), time.process_time()
                if voice == "syspin":
                    original = sy._convert

                    def capture(samples, rate):
                        times.append(time.perf_counter()-start)
                        blocks.append(samples.copy())
                        return original(samples, rate)

                    with patch.object(sy, "_convert", capture):
                        audio = provider.synthesize(d.TTSRequest(
                            language=lang, text=text, speaking_rate=1.0)).audio_data
                    source_rate = sy._SOURCE_RATE
                else:
                    original = PiperVoice.synthesize

                    def capture(self, *args, **kwargs):
                        for chunk in original(self, *args, **kwargs):
                            times.append(time.perf_counter()-start)
                            blocks.append(np.frombuffer(chunk.audio_int16_bytes, "<i2").copy())
                            yield chunk

                    with patch.object(PiperVoice, "synthesize", capture):
                        audio = render(text, 1.0)
                    source_rate = 22050
                elapsed = time.perf_counter()-start
                cpu = time.process_time()-cpu
                d.guard()
                meta = d.validate_wav_audio(audio, configuration=cfg)
                if not blocks:
                    raise RuntimeError("Missing raw output")
                np.savez(folder/(key+".npz"), *blocks)
                (folder/(key+".wav")).write_bytes(audio)
                row = dict(voice=voice, key=key, input=texts[0], text=text, lang=lang,
                           setup_s=setup, cold=previous!=lang, chunk_s=times, complete_s=elapsed,
                           raw_rate=source_rate, raw_samples=[int(b.size) for b in blocks],
                           duration=meta.duration_seconds, sha=hashlib.sha256(audio).hexdigest(),
                           cpu_pct=100*cpu/elapsed/os.cpu_count(), peak_mib=resource_peak(), free=free)
                print(json.dumps(row), file=log, flush=True)
                previous = lang
                print(key, round(elapsed, 2), flush=True)
                d.flags()


if __name__ == "__main__":
    main(sys.argv[1])
