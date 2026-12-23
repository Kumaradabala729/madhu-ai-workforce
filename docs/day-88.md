# Day 88 — Maya voice and interruption study

## Current Day 88 evidence — Maya, 23 December 2026

Day 88 development checkpoint approved for publication. Voice acceptance remains open during Day 89. The latest regression supersedes the historical study below. Production voice and retention workers remain disabled. No paid services, training or provider changes.

### Carryover into Day 89

* Verify complete speech recognition during interruptions, recovery, echo, disconnects, noise and session continuity on real devices. Keep missed attempts in the denominator for the 95% target.
* Measure cold and warm response, physical playback stop, generated replies and combined resource usage. Keep the memory guards in place.
* Complete native review across Andhra and Telangana, confirm the four language and mixed-speech rate settings, and improve expression and comfort before any voice selection. Keep licensing, privacy and listener approval as release gates.
* Rerun regression after changes, with isolated PostgreSQL and all production switches disabled. Keep models, audio, raw reviews, keys and local benchmark exports outside Git.

### Human review and next listening test

One reviewer scored the earlier set 4/5 and then gave 6/10 on the new scale, selecting “Both need work” on 12/12 repeated pairs. Same set, same listener, different scales. No independent evidence of improvement or valid trend. The 9/10 goal is unmet. Reported concerns include artificial pauses, excessive breath and male timbre. Keep the recordings clean for comparisons. Do not mask defects with office noise or add unlicensed recordings.

Open **tmp/day88/Rate.html** locally. For te-fee and mix-correction, listen to items 1–4 in order with headphones at the same volume. These are shuffled 1.00× voices per topic. Rate before revealing the text. Score overall, regional authenticity, pronunciation, pauses, comfort and emotion from 1 to 10. Skip inapplicable fields. Note any change to ₹8,000 or reversal of the course correction. Download ratings before closing. Share only the exported JSON. Repeat with other topics in short sessions. The page does not restore previous responses. Retain the private run key separately.

Use 1.00× provisionally for Telugu, Telugu-English, Hindi and English. Test 0.95× for dense amounts and dates with listener approval. The original male default and female +5% greeting, +4% correction and −5% callback suggestions remain unconfirmed. Followup.html holds the separate 24-clip legacy comparison. The Maya study uses 0.85–1.15× in 0.05 steps on five scenarios per language for SYSPIN, and Telugu and mixed for Piper, plus ten single-rate probes per applicable voice. Mithi uses 1.00 and 0.95 on the core Telugu and mixed prompts and 1.00 on probes. The matched welcome uses feminine wording even with male voices. Recheck with gender-neutral phrasing before selection.

Recruit consenting native reviewers from Visakhapatnam, Srikakulam, East and West Godavari, Vijayawada, Guntur, Nellore and Rayalaseema, plus Hyderabad, Warangal, Karimnagar and other Telangana areas. No verified district labels or independent regional panel yet. Record region voluntarily and separately from identity. Require ≥9/10 for naturalness, pronunciation, mixed fluency, continuity and comfort, ≥8.5 for expression and individual review of every critical error.

### Laptop and resource limits

Windows 11 Home Single Language x64 build 26300, i5-1335U, 10 cores / 12 logical CPUs. 16 GB installed, 15.69 GiB usable. Snapshot 7.20 GiB available RAM and 5.02 GiB remaining commit of 16.69 GiB, later 8.37 and 7.20. C drive approximately 346 GiB free. Keep the 5 GiB commit guard and 2.5 GiB available RAM startup / 1.5 GiB running checks. Close idle apps before model tests. Run serially. Intel Iris Xe driver 32.0.101.6737, reported adapter memory about 2 GiB does not establish dedicated capacity. No CUDA or DirectML runtime observed. ONNX Runtime CPU and Azure providers available. No GPU benchmark, GPU utilization or peak VRAM evidence.

System Python 3.14.3, project API and voice CPython 3.14.11, Node 24.14.0, Git 2.56.1, PostgreSQL 17. Voice stack includes NumPy 2.4.6, ONNX Runtime 1.32.0, CTranslate2 4.9.3, faster-whisper 1.2.1 and local Piper 1.9.2. Approximate disk sizes in MiB are 61 for Venkatesh, 109 per SYSPIN voice, 188 per Telugu/Hindi IndicConformer and 138 for Whisper base. No local LLM weights located. No TTFT or full generation figures. Simultaneous model resource use, combined full pipeline peaks, sustained microphone memory and leak freedom remain unverified.

### Matched Telugu and mixed benchmark

30 matched prompts/rates per voice, 16 kHz mono recognition copies, same text and local Telugu recognizer. Timings in ms, cold calls included where available. Browser model was internally warmed. Exact phrase hits and round-trip character/word errors combine synthesis and recognition errors. They cannot establish pronunciation, correctness, empathy or a preferred voice.

| Voice | Full TTS median / p95 | First chunk median | Median RTF | Mean CPU % / peak MiB | CER / WER % | Exact hits |
|---|---:|---:|---:|---:|---:|---:|
| Piper Venkatesh | 164 / 247 | unmeasured | .045 | 81.6 / 432 | 4.35 / 22.22 | 22/30 |
| SYSPIN female | 1493 / 3469 | unmeasured | .415 | 16.3 / 511 | 3.24 / 11.62 | 26/30 |
| Mithi Satvik | 1821 / 2795 | 1159 | .518 | unmeasured | 4.82 / 16.67 | 19/30 |
| Mithi Charvi | 2055 / 3174 | 1342 | .518 | unmeasured | 7.04 / 19.19 | 22/30 |

CPU is process CPU time divided by elapsed time and 12 logical processors. Peak is Windows process working set. Matched STT peak 337–346 MiB, mean CPU 16–17%. Real-time factor is processing seconds per audio second. Median clip pitch / median within-clip IQR in Hz and total quiet gaps were 144/40 and 30, 229/53 and 46, 170/57 and 31, 226/66 and 40 respectively. Autocorrelation on 40 ms windows and gaps ≥100 ms are descriptive only. Wider pitch range does not establish better emotion.

### Per-language latency

SYSPIN output and local recognition in ms. Columns give first call, then warm median / p95. Imports can precede cold timing. No independent cold-start distribution. Mixed input uses the Telugu recognizer.

| Input | Warm n | TTS cold | Warm TTS | STT cold | Warm STT |
|---|---:|---:|---:|---:|---:|
| Telugu | 41 | 3469 | 2293 / 3352 | 970 | 199 / 265 |
| Mixed | 37 | 2127 | 1480 / 2490 | 867 | 164 / 297 |
| Hindi | 34 | 2676 | 1744 / 2596 | 1043 | 185 / 272 |
| English | 34 | 2267 | 1441 / 2055 | 1852 | 654 / 919 |

290 completed syntheses and 290 successful recognition checks in 291 logged attempts, no logged timeouts. An STT scoring failure used a reference without the Telugu place suffix. Corrected the reference to the full inflected word and reran it. A separate Windows process-counter preflight failed before valid timing and was fixed. Earlier low-memory exits produced no usable trials. Original exact misses retained. Separate fee checks found Hindi spelling variants in 7/7 and English numeric 8000 in 7/7 with one CPU thread. A matching numeral alone cannot rule out negation, other spoken amounts or a wrong course.

See tmp/day88/summary.json for min, mean, median, nearest-rank p90 and p95, max, population SD, counts, failure and timeout rates, CPU, RTF and available memory peaks. No p99 for groups below 100. Short <3 s, medium 3 to <5 s and long ≥5 s use rendered duration as a proxy. Small subgroups are exploratory. Source logs, acoustics.json, fee checks, keys and audio remain local.

### Model and deployment decision

* Keep [SYSPIN](https://huggingface.co/SYSPIN/vits_Telugu_Female) female as the offline quality reference and [Venkatesh](https://huggingface.co/rhasspy/piper-voices/tree/97f2183611472245675bc257b5849a85ad0e853e/te/te_IN/venkatesh/medium) as the CPU speed reference. Review SYSPIN MIT and CC BY 4.0 attribution materials and Piper runtime terms independently. The IndicVoices_R data attribution alone cannot grant deployment or speaker rights.
* [Mithi Tiny](https://huggingface.co/Oomni/mithi-tiny) Satvik and Charvi ran locally in Edge WASM. Model card declares Apache 2.0. Twelve model files, 12,780,115 bytes at b56ed156bbcbd059bc70985542c01c16ed1d06ef, checked against repository metadata. The [pinned demo](https://huggingface.co/spaces/Oomni/mithi-tiny-demo/tree/3638bcfb4a32ba0c0953e0fae7bfbfcb48b8c587) and browser dependencies used 30,332,908 bytes within the 60 MB approval. Hash inventory in tmp/day88/mithi/runtime.log. Pyodide 0.26.4 and ORT Web 1.20.1 served locally with restricted network policy. Setup to ready took 3172 ms before internal warm-up. Chunk measurements exclude browser output, serialization and conversion from 24 kHz. Both exceeded the 500 ms first-audio goal. Review bundled code, dependency licenses and speaker provenance separately.
* [Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts) offers descriptive speaker control. Gated access, data sharing and CPU/GPU sizing pending. No terms accepted. [Svara](https://huggingface.co/kenpath/svara-tts-v1) remains a research candidate pending runtime, memory, voice-rights and streaming checks. Neither was installed.
* If approved later, evaluate [Sarvam Bulbul](https://docs.sarvam.ai/api/api-guides-tutorials/models/bulbul) versus [Azure Telugu voices](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=tts) Shruti and Mohan on the same fictional prompts. Sarvam lists [₹3 per thousand characters](https://docs.sarvam.ai/api/getting-started/pricing) for v3 pay as you go. Confirm [commercial conditions](https://docs.sarvam.ai/api/getting-started/commercial-licensing), retention, geography, consent, quotas, latency, cost and outage behavior before any trial. No vendor received speech or customer data.

For local development use a single warm recognizer with validated, pre-rendered fictional replies. For production keep the existing provider disabled until native review, rights review, real acoustic measurements, grounding, recovery and load tests pass. Test approved streaming synthesis with bounded cancellation and verified local fallback before considering a provider change. No fine-tuning without documented consent covering training, synthesis, commercial scope, compensation and withdrawal. No scraped call recordings. No evidence that pitch control, emotional range, accent, scalability or production cost targets are met.

### Live test and boundaries

Run from the repository root with headphones and fictional details. The launcher opens a random loopback URL valid for 15 minutes. Do not share the URL. The browser requests input only on **Start microphone**. Stay quiet one second and select **Play introduction**. Try “ఫీజు ఎంత?”, “పైథాన్ కోర్సు ఫీజు ఎంత?”, “వద్దు”, “డెమో కావాలి” and “మనిషితో మాట్లాడాలి”. Interrupt at the start, middle and end. Check for silence after stop, a relevant clarification without a course and no stale audio after corrections. Try silence, short acknowledgements, background noise, double interruptions, reconnect, switching tabs and Escape. End and restart in English and Hindi with “What is the Python course fee?” and “पाइथन की फीस कितनी है?” Use **End session** then **Save numeric results**. Attach maya-live-metrics.json and count attempted, correctly handled, missed and false stops separately. Include missed attempts even if the detector produced no row. Verify audible timing independently with a consented acoustic loopback. Target ≥95% correct interruptions and zero duplicate actions.

The lab uses a 16 kHz worklet, 20 ms frames, 300 ms pre-roll buffer, 80–120 ms onset, 440–600 ms silence, eight-second cap and five-minute capture limit. Overlong turns discard the remaining speech until quiet. Stale results cannot play over newer turns. A browser abort may leave bounded recognition running until completion or the 12-second worker timeout. Random capability path, host/origin checks, bounded input, hash-checked clips and no business writer. No raw microphone files or transcript logs. Energy detection can stop on noise or acknowledgements and cannot reliably separate speakers. No automatic resumption, full-duplex semantic filtering, free-form LLM, continuous multilingual switching or real handoff. The demo uses a fictional Python fee only. Physical disconnects, live echo, genuine interruptions, customer perception and end-to-end business execution remain open.

### Quiet speech and interruption retest

The live page now offers **Prepare voice**. This uses the selected language's synthetic fee clip through the existing isolated recognizer before requesting microphone access. Preparation timings are exported separately. The worker unloads after 90 seconds without requests. Two earlier test recognizers were still resident during the memory recheck. Releasing only those children restored headroom from roughly 5.1 to 6.5 GiB. Existing guard thresholds are unchanged. Browser stop commands now clear the course context when the spoken request is classified as stop.

Wear headphones. Prepare the voice, start within 90 seconds, wait for calibration and ask “పైథాన్ కోర్సు ఫీజు ఎంత?” once without playback. Check the span against the time spent speaking. Then try the same question during the introduction, then “డెమో కావాలి”, “వద్దు” and a silent control. For each introduction select what actually happened before starting another. Exports include missed and false stops through these optional listener observations. Unrated trials remain unknown. Record external observations separately for interruptions of subsequent replies. Stop and save once. Do not use private names or customer information.

Run `node scripts/day88_capture_check.cjs` from the prepared repository root. The comparison uses 42 hash-checked SYSPIN Telugu clips repeated under four conditions. Each 20 ms frame has seeded additive uniform noise. The span check requires exactly one bounded turn with the onset no more than 220 ms after the first source frame above 0.012 RMS and the endpoint no more than 220 ms before the last such frame. This is an energy proxy without word alignment. Results are development measurements on the same set used for tuning.

| Amplitude / noise RMS | Split before → after | Span check before → after |
|---|---:|---:|
| 100% / .001 | 2 → 0 | 38 → 40 |
| 5% / .001 | 27 → 0 | 15 → 40 |
| 2.5% / .0005 | 0 → 1 | 0 → 35 |
| 10% / .003 | 15 → 0 | 27 → 40 |

At 2.5% the earlier detector missed 21 clips entirely. All 168 revised trials detected an onset. Five ten-second steady noise controls had no starts. No claim about real office noise or genuine interruption reliability. Standard onset still takes four frames. Quiet onset needs six frames with changing energy. A lower continuation threshold retains soft syllables. For phrases with ≥580 ms detected span the endpoint waits 600 ms, trading 160 ms of extra silence for fewer splits. Short turns retain 440 ms. The eight-second limit remains. Unit checks cover a 500 ms pause, soft endings, a hum with clicks, idle cleanup, preparation and missed-attempt reporting.

A second model held out from detector tuning used 42 Venkatesh recordings of the same scripts and the same four conditions (`--holdout`). Its span checks improved from 50/168 to 157/168 and splits fell from 94 to 11. Across both models, 130/336 → 312/336 span checks and 138 → 12 splits. The 336 replays reuse 84 recordings and do not represent independent people. See tmp/day88/capture-results.json. Use `--baseline` only with the original local snapshot tmp/day88/before-quiet.js.

In the first Edge replay of the revised detector, the same Telugu fee clip interrupted playback 30 times, ten each at 100%, 5% and 2.5% gain. Synthetic preparation took 2200 ms. All 30 reached clarification. Median / p95 onset to stop command 84 / 125 ms, STT 247 / 284 ms and speech end to browser playing event 868 / 906 ms. A subsequent change required two modulated frames for quiet onset to reject a click over low hum. A final smoke check at the three levels again reached clarification 3/3, with 2075 ms preparation, stop commands at 85, 81 and 125 ms and playback at 895, 880 and 847 ms. Results in tmp/day88/quiet-run-stats.json and quiet-final-stats.json. These measurements use pre-rendered replies and a synthetic input, without live acoustic or semantic validation.


### Live microphone exports — first review

The shorter export's three rows exactly match the start of the four-row export. Count four unique turns. The original page assigned a fresh identifier on every save. All four rows have interrupted=false. The listener was unsure whether speech overlapped playback. No confirmed attempts, so no interruption success percentage or acoustic stop time can be calculated. The 80–84 ms values measure detection. The old page also logged stop-command timing while idle.

Three warm responses reached the browser playing event 597.0, 597.7 and 686.6 ms after estimated speech end (median 597.7 ms). Median recognition was 135.4 ms. Two routes requested clarification and one selected a human escalation clip. No actual transfer occurred. One earlier turn was discarded for an unknown reason. The exports cannot establish whether recognition or routing matched the intended words.

The revised page keeps one ID across cumulative downloads, numbers microphone captures and logs stop-command latency only for active playback observed at detection and started by estimated onset. Near-end overlaps can still be missed. Browser events do not establish audible silence. All 20 Node tests passed after the change, including two new export and playback checks. Reopen the lab, interrupt during “Maya speaking” and record attempts independently. Save once after ending the session.

### Live microphone exports — interruption retry

Three cumulative saves from one capture contained one, two and three turns. Merge by page ID, capture and turn, using the latest snapshot to include late updates. Of three unique turns, one was discarded outside playback. Two overlapped playback. Both took 84.1 ms to detect and issued stop commands at 84.6 and 85.0 ms after estimated onset. Neither returned a response. This is 0/2 completed interruption responses, with no measured acoustic stop time or denominator for missed attempts. Do not pool with the previous three successful replies or with synthetic trials.

The old failed flag cannot identify the underlying error. A later memory check after imports showed 5.21 GiB remaining commit against a 5 GiB guard. This is a risk, not proof of the cause. Updated the isolated worker and browser to report bounded error categories, HTTP status when available and failed request duration. No exception text, raw speech or transcripts are exported. 21 browser tests and 29 focused Python tests passed with loopback access. Repeat live validation before accepting interruption handling.

After memory recovered, three prerecorded Telugu probes returned clarification with recognition times 1282, 322 and 369 ms. A separate cold Edge replay of the prerecorded clip issued the stop command in 80.8 ms and played clarification 3110 ms after estimated speech end. Cold delay remains above target. Live recovery is unconfirmed.

### Live microphone review — next capture

The fifth numbered download was a new page with two turns outside playback. Estimated onset-to-endpoint spans were 160 and 224 ms. The first request returned HTTP 503 recognition_error after 2432 ms. The second was cold and reached a clarification playback event after 2307 ms from estimated speech end, including 893 ms of recognition. No new interruption trial or validation of intended meaning. The generic error cannot identify the original cause.

A separate recovery test exposed the need to preserve the worker after a valid no-speech rejection. The lab now reports HTTP 422 no_speech for that specific provider exception, asks for repetition and skips intent routing. All other failure and memory safeguards remain. A synthetic 160 ms tone triggered that rejection, followed by two prerecorded Telugu clips on the same warm worker (217 and 196 ms recognition). This does not identify the content of the microphone turns. 31 focused Python and 21 browser tests passed. Live interruption recovery remains open.

### Live microphone review — sixth numbered download

A distinct page recorded three onsets in one capture. One overlapped playback. Detection took 80.3 ms, the stop command completed at 80.5 ms, and the detector estimated a 139 ms span. Cold recognition took 1045 ms. A clarification began playing 2733 ms after estimated speech end, above target. The next turn began outside playback, spanned 219 ms and reached another clarification in 547 ms with warm recognition at 70 ms. The last onset has no endpoint or outcome. No explicit errors in this snapshot. The listener was unsure what triggered the interruption. These data cannot establish a full question, audible stop, successful answer or recovery after a no-speech rejection.

Across the supplied live downloads so far, three unique detections overlapped playback. Two failed and one reached a clarification playing event. Genuine attempt count and correctness remain unknown. Keep the 95% gate open. The updated page shows a local peak-level meter, the estimated span and unfinished turns on export. No samples or transcript added to the export. All 22 browser tests passed. For the next check, first speak a complete sentence in quiet and compare the displayed span with speaking time. Only then repeat during playback. Record missed attempts separately.

### Python fee review — exports 7 and 8

The second download contains the same nine rows plus two more. It updates the earlier empty observation to wrong. Count eleven unique onsets, ten with endpoints and one unfinished. One listener-confirmed interruption stopped playback but returned clarification instead of answering the Python course fee question. Stop command 124.9 ms, cold end to playing event 2670.8 ms, no recorded successful preparation. A second playback overlap issued a stop command in 116.8 ms and returned no_speech. Do not treat this as another confirmed human attempt. The next request stayed warm. Seven warm playback events had a median 720 ms (526–928 ms). Across all turns there were seven clarifications, one demo question, one silent stop, one no-speech result and one incomplete input. No Python fee response.

The lab reproduced a failure to resolve Python with the polite ending అండి, although the exports cannot establish the original transcription. The isolated lab now normalizes complete Telugu fee questions with a named course before intent and context resolution. It does not infer a course from ambiguous name fragments. In a local replay of four Python prompts and two Java controls per voice, Piper Venkatesh matched 2/4 Python prompts and SYSPIN female matched 3/4. Both handled the polite prompt. The remaining three Python recordings prompted clarification. All four Java or correction controls avoided the Python price. The spoken ₹8,000 is a fictional lab fixture. No production pricing logic changed. 46 focused Python tests passed after this change. The previous full regression predates it. A real listener must still confirm the corrected response.

### Python fee review — export 9

Two complete turns both asked for clarification. The first overlapped playback, issued a stop command at 120.9 ms and reached playback in 2602.8 ms after estimated speech end. No recorded preparation or listener selection. The second spanned 1480 ms and reached playback in 770.8 ms. The listener confirmed repeating the full Python fee question. No transcript is available to establish why the name or intent was missed.

On the same synthetic probes run through the detector, the recognizer sometimes dropped the first word. The lab now bounds near-silence trimming to the edges of Telugu input (absolute PCM ≤32, preserving 10 ms before and 20 ms after, retaining original input if shorter than 250 ms after trimming). It recognizes the additional course spelling కోస్ only within an otherwise complete, named fee question. Exports include trim duration and a fixed clarification category. No actual speech or transcript is exported.

With the same revised grammar and detector output, 1/8 synthetic Python requests selected the fee without trimming and 6/8 with trimming. All four Java controls avoided the Python price. Local reproduction uses tmp/day88/segment-fees.cjs and the voice environment with tmp/day88/fee-untrimmed.py and tmp/day88/fee-live-seg.py on the prepared fixtures. Two browser runs hit the unchanged memory guard on one turn each. In a temporary headless Edge profile with GPU and extensions disabled, both polite Python prompts selected the fee in 735 and 716 ms and the Java prompt selected clarification in 754 ms after a separate 2198 ms preparation. These are synthetic playing events. Final focused tests passed 50 Python and 29 Node. Full regression predates these edits. Real microphone correctness remains open.

### Live fee review — export 10

Four complete turns, no recorded introduction, preparation or playback interruption. The listener confirmed hearing ₹8,000 clearly for the first Python question (2660.5 ms cold). The listener confirmed the second question was about Java. The lab selected fee_unavailable as the clarification reason and withheld the Python price (743.1 ms). The original clip asked for the course again. Two other turns were unresolved at 710.6 and 502.8 ms. Their intended meanings are unknown. Warm median 710.6 ms across three playback starts. No genuine interruption evidence from this file.

The lab now gives a separate Telugu response for an explicitly named, resolved Java or Data Analytics price enquiry. It says the fee details are unavailable and offers the team without initiating a transfer. Unknown subjects still prompt clarification. Regenerate the local clip with the voice interpreter using -I -B -X utf8 scripts/day88_live_reply.py before launching on a new installation. Hash and script checked on load. Local synthetic replay returned the Python fee on 6/8 Python probes. One of four Java or correction controls reached the new unavailable reply and three required clarification. No incorrect Python prices on those controls. 54 focused Python and 29 Node tests passed. Full regression and listener approval of the new response remain open.

### Live fee review — export 11

Four complete turns, with no introduction, preparation or detected interruption. The listener said the course names were supplied only after Maya asked. Both course clarifications were appropriate. Python fee playback started on turn 2. The listener confirmed that the fourth turn clearly explained that the Java fee was unavailable and offered help from the team. No transfer was performed. Speech end to browser playback was 2673.5 ms cold and 770.0, 744.8 and 772.7 ms warm (median 770.0 ms). No server errors. This is evidence of fee handling with clarification. It does not measure barge-in.

Follow-up change in the isolated Telugu lab: after an unresolved course fee prompt, a named course alone or followed by “కోర్సు” can answer the prompt on the next turn. A fresh introduction or session, a stop or a subsequent submitted turn clears the pending question. No business data or previous price carries over. Synthetic speech checks on four short replies selected the Python fee for “పైథాన్ కోర్సు” and the unavailable reply for “జావా”. Two other short answers were misrecognized and triggered clarification. This is a limitation requiring more listening tests. The updated UI counts rated introductions, including missed and false stops, and provides three spoken tests and a silent control. No unrated attempt is counted as successful.

### Live interruption review — export 12

Two introductions, five detected turns, no recorded warm-up, no incomplete turns and no server errors. The two observation fields were blank. Listener feedback obtained separately confirms the first interruption was a full Python fee question. The stop command completed in 121.7 ms, but the request was unresolved and a clarification started after 2703.1 ms from estimated speech end. Score this as one failed genuine attempt. The listener stayed silent during the second introduction and confirmed that Maya finished. Count this as a separate successful silence control. Do not add it to genuine attempts.

Outside introduction playback, the next four routes were course clarification, Python fee, unavailable price and stop. The three warm playback starts were 772.6, 768.5 and 749.3 ms from estimated speech end (median 768.5 ms). Stop intentionally produced no clip. No transcript or independent acoustic measurement was collected. Later responses do not make the first interruption successful. The primary unresolved issue is understanding the initial request while speaking. The logged category cannot distinguish a recognition miss from a routing miss.

The rating page in the live lab now allows reviewing prior introductions after ending the session. Each introduction has a separate browser playback completion flag. Unrated entries remain blank and are counted at export. A playback end event does not establish listener perception. All 31 Node tests passed after this UI change. No production code or Python behavior changed in this review.

### Interruption evidence and regression

* Legacy detector in headless Edge, 60/60 synthetic stops, releases and replay recoveries over 906.169 seconds with interruptions 60, 900 and 1750 ms into playback. Median / p95 detector 101 / 101 ms, stop routine 0.4 / 0.8 ms, playback 9.35 / 12.3 ms. Synthetic tones only.
* New loopback flow with one repeated prerecorded Telugu fee clip injected into the browser audio graph. All 31 trials interrupted playback and played a clarification. One cold speech-end to playing event took 2742 ms, earlier standalone smoke 2486 ms. Both exceed target. No claim of answer accuracy on varied input.
* 30 warm repetitions, median / p95 in ms. Onset detection 80.1 / 84.1, cancellation routine 0.6 / 1.4, onset to stop command 81.1 / 85.4, endpoint delay 440 / 444, STT 426 / 501, intent 1.89 / 2.52, context and routing 0.30 / 0.37, total HTTP response 434 / 515, playback request to playing event 10.5 / 12.2. End of speech to playing 887 / 969, onset through the entire utterance to new playback 5096 / 5169. Endpoint silence and recognition dominate. STT p95 slightly exceeds 500 ms. Browser events cannot establish physical silence or hearing. No generated TTS or database query in this path.
* Two separate 60-turn PostgreSQL sequences with repeated multilingual course corrections and conflicting tenant fixtures passed intent, subject, fee and organization checks. Median / p95 combined intent, context, retrieval and filtering 2.78 / 4.95 ms API and 3.22 / 4.59 ms voice. No action writer in these probes. Live duplicate prevention remains unverified.
* Latest regression (tmp/day88/fee-follow-full.log) CPython API 8883 passed in 43.52 s, voice 8883 passed in 44.46 s. Each recorded zero failed, zero skipped and one existing Starlette TestClient deprecation warning. Same suite in two environments. Node 31/31 passed including overlong speech tail rejection, quiet onset, preparation and observation checks. Web ESLint exit 0. Both dependency checks, six disabled switches, disposable PostgreSQL migrations up/down/up and backup/restore checks succeeded. Server stopped. Lab measurements and reporting helpers were also exercised independently. No claim of real provider outage or physical hardware recovery testing.

### Local reproduction

Run PowerShell from madhu on this prepared laptop. The verified Day 85 diagnostics, private environment overlay, audio manifests, model assets and temporary runners are local prerequisites. A clean checkout alone cannot render this study. Preserve the review key and existing results. Serial bench commands verify and resume completed jobs. Do not regenerate the listening page during a review.

```powershell
$voice = 'apps/api/.venv314-voice/Scripts/python.exe'
$py = 'apps/api/.python314/tools/python.exe'
& $voice -I -B -X utf8 scripts/day88_live.py
```

Run other checks separately with the live lab closed. Use the isolated test runner only with the prepared disposable database settings. The browser trial injects synthetic audio and requires no microphone permission.

```powershell
node --test --test-isolation=none tests/test_day88_live_metrics.cjs tests/test_day88_turns.cjs tests/test_day88_playback.cjs tests/test_day88_microphone.cjs
$env:MADHU_DAY88_METRICS = '1'
$env:TEMP = (New-Item -ItemType Directory -Path ("tmp/"+[guid]::NewGuid())).FullName
$env:TMP = $env:TEMP
& $py -I tmp/validate.py full
& $voice -I -B -X utf8 scripts/day88_bench.py tts syspin te
& $voice -I -B -X utf8 scripts/day88_bench.py stt syspin te
& $voice -I -B -X utf8 tmp/day88/warm-run.py
& $py -B scripts/day88_report.py
```

Repeat each stage serially for syspin mix, hi, en and venkatesh te, mix. For fresh Mithi trials only, use the prepared local tmp/day88/mithi/test-local.py followed by scripts/day88_mithi_audio.py with the voice interpreter and -B, then the stt stage for satvik and charvi te and mix. Run scripts/day88_acoustics.py with the voice interpreter and -B. Keep tmp/day88 local. Preserve original failure rows. Production deployment requires separate approval.

Day 88 builds on main at 462d5fc. Source files are under docs/day-88*, scripts/day88_* and tests/test_day88_*. They include listening and live templates, render, evaluation, analysis, measurement and playback code plus Python and JavaScript tests. The outstanding gates are human quality and speed choices, live acoustics, hardware recovery, full generated response latency and production rights.

---

# Historical first study

## Scope

The Day 87 review favored keeping the original wording. This experiment keeps the words fixed within each pair. It compares two independent syntheses of each of six scripted replies per voice. The voices are Piper Venkatesh male and SYSPIN Telugu female. Neither has a verified district accent. No voice was trained, cloned or deployed.

The local models expose speaking speed. A speed control cannot establish empathy or reproduce a regional accent. Indic Parler-TTS remains subject to access conditions. No model terms were accepted, cloud API called or production setting changed.

## Local listening

Open `tmp/day88/Mic.html` on the evaluation laptop for the original set with optional microphone controls. The earlier `tmp/day88/Listen.html` remains available without microphone controls. The page in docs is the empty template. Start with Course correction, Missed callback and Refund. Check that Python is the rejected course and Java is the replacement. Listen for natural English loanwords, friendliness and a clear change of tone between the complaint and tea joke.

Press Stop or Escape during a clip, switch to another reply or hide the tab. The player releases the old audio element. A late result, late media event or rejected playback promise cannot take over a newer turn. Elapsed time on the page measures browser events and stop command handling. These timings exclude speaker hardware delay. The optional test measures sustained sound energy. It does not classify speech or cancel a running inference.

Download the review before closing. From the repository root, use `apps/api/.python314/tools/python.exe -B scripts/day88_review.py score "<downloaded review path>"`. The matching run key stays local. Use `package` in place of `score` and its argument to rebuild the page with a new randomized key from the existing 24 scored files. Keep the run folders for previous votes. Each voice has three original clips on side A and three on side B.

## Inputs and controls

The display text preserves the English terms. The preview script expands approved words into Telugu script for the Telugu-only engines. It rejects unknown English words, mixed-script tokens, digits and unsupported punctuation. This is a pronunciation aid for authored scripts. It does not establish arbitrary English code switching or transform stored messages. The production provider still validates its own input.

| Scenario | Alternate rate relative to default |
| --- | ---: |
| Opening | 1.05 |
| Course correction | 1.04 |
| Data Analytics enquiry | 1.06 |
| Missed callback | 0.95 |
| Refund | 0.94 |
| Tea break | 1.08 |

The local render used the existing Day 85 model checks and memory limits. The local helpers in `tmp/day88` prepared the scripts, rendered one voice at a time and measured recognition against the spoken Telugu forms. All 24 WAVs were distinct and checked for format, frame count, signal level and clipping. Audio, individual scores and model files stay outside Git. A clean checkout needs the local evaluation assets to rebuild the player.

## Evidence

| Voice | Default character edits | Alternate character edits | Median subsequent render time |
| --- | ---: | ---: | ---: |
| SYSPIN female | 13 / 328 | 5 / 328 | 2.163 s |
| Venkatesh male | 12 / 328 | 18 / 328 | 0.194 s |

Each column of edit counts compares six replies against their normalized reference scripts using the same local IndicConformer recognizer. The largest male regressions were the opening and correction. The female correction went from four edits to zero. A single take per condition cannot isolate speed from synthesis variation. Some faster settings even produced longer clips. Keep the original defaults pending repeated measurements and listener feedback.

Times include rendering and validation after the first clip, with 11 samples per engine. Model loading occurs at different stages. These measurements do not predict time to first audible audio in a call. No live service latency claim is made.

## Verification

Run `node --test --test-isolation=none tests/test_day88_playback.cjs` and the Python test file `tests/test_day88_telugu.py`. The JavaScript tests execute the browser code with simulated media objects. Local checks also exercised 24 audio paths, a synthetic rating download, preference decoding and Escape. Independent native listening and live interruption testing remain open.

## Listener decisions and follow-up

Retain the original male rate. For the female voice, compare a 5% increase in greetings, a 4% increase in corrections and a 5% decrease in missed-callback apologies. The listening review found no difference on the other three scenarios. No production rate has been changed.

The follow-up uses two unseen fictional calls per category in `scripts/day88_followup.py`. They include a reversal of the original Java/Python correction and a change from Saturday to Sunday. Keep the spoken wording fixed across each pair. Use the original male rate as the reference in both the analysis and any later pilot. The alternative male version is a comparison only. The command `apps/api/.python314/tools/python.exe -B scripts/day88_review.py followup` expects 24 verified follow-up recordings and their recognition scores under `tmp/day88/followup`. It writes `tmp/day88/Followup.html` with a separate key and preserves the first review.

## Optional interruption test

Wear headphones. Expand **Optional microphone interruption test**, click **Enable microphone**, grant access if desired and stay quiet through the one-second calibration. When ready, play a reply and say “ఒక్క నిమిషం”. The detector looks for at least 90 ms above the calibrated level. Loud background sounds or speaker feedback can trigger it too. It runs in the page without a recording or upload. Stop, Escape, hiding the page, a detected interruption, disconnection or the one-minute test limit releases the input. Microphone permissions are managed by the browser.

One headless Edge run with a synthetic Web Audio stream measured 17.2 ms from selection to the playing event for a previously rendered opening clip, 101 ms from the first loud sample frame to the stop command completing, and 0.5 ms within the stop command. The track ended and the next clip played. This is a browser smoke test, not a measurement of physical microphone latency, speaker silence or live call turnaround. The real device test still requires an opt-in listener.

## Alternative voice screening

The [Mithi Tiny model card](https://huggingface.co/Oomni/mithi-tiny) lists Telugu for Satvik and Charvi and declares Apache 2.0. The local screening checked all 12 published ONNX assets against Git blob IDs or LFS SHA-256 values at revision `b56ed156bbcbd059bc70985542c01c16ed1d06ef`. The [browser demo](https://huggingface.co/spaces/Oomni/mithi-tiny-demo/tree/3638bcfb4a32ba0c0953e0fae7bfbfcb48b8c587) references additional Pyodide and ONNX Runtime Web resources. File validation alone does not establish voice rights for a deployment, runtime safety, expressive quality or regional fit. No remote model code was executed or speech sent to that demo.

## Regression results

The API and voice suites each passed 8,808 tests, with one existing Starlette TestClient warning per suite. All 29 focused Python tests and all 13 JavaScript tests passed. Dependency, disposable database migration and backup restore checks passed. The temporary database stopped. All six production switches remained disabled. The follow-up render stopped at the 5 GiB commit guard before producing any new recordings.
