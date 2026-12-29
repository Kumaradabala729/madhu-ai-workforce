# Day 88 — Maya voice and interruption study

## Offline routing replay and speech comparison · 29 December 2026

The lab compared local Telugu IndicConformer int8 with Saaras v4 (te-IN, codemix)
on the same 37 synthetic WAVs (55.81 seconds, 16 kHz mono). Only fictional
test clips went to Saaras. The live lab remains offline. No microphone audio
was sent. The original scripts produced 37/37 expected routes.

| Recognizer | Original routes correct | After wording changes | Python fee | Java unavailable | Median warm recognition |
| --- | --- | --- | --- | --- | --- |
| Local | 21/37 | 22/37 | 6/12 | 8/17 | 74 ms |
| Saaras | 29/37 | 33/37 | 10/12 | 15/17 | 413 ms |

The last two route columns use the revised lab grammar. Both recognizers
preserved all six clarification cases and both stops. Every remaining miss
asked for clarification. No Java case received the Python price. In 29
single-course scripts, recognizable course names survived in 18 local and
28 Saaras transcripts, counting whole English and Telugu aliases including
జావాకి, జావాకు and మరిజావా. This measures course names only.

The lab now accepts spelling and punctuation such as “Python fee-ju”,
“పైథాన్ ఫిజు ఎంత”, “Java, feeju” and “Java-కి ఎంత అండి” in bounded
requests. These changes were tuned on these clips and replayed from saved
transcripts. Confirm on fresh speech before selecting a provider. Medians
exclude the first request and include network time for Saaras. This bypassed
microphone capture, endpoint detection and playback, so live interruptions
and end-to-end latency remain unverified by this comparison.

## Kavitha conversation test · 29 December 2026

### First live session

Four cumulative exports covered seven distinct turns. Six began during playback. Five selected generic clarification in the original lab voice, one selected the unavailable-fee reply in Kavitha and one selected stop. No Python price was selected. All five clarifications carried request_unresolved, so none entered the course-specific retry path. The median onset-to-stop-command interval was 82.8 ms across six interruptions. Median speech-end to browser playback was 769.4 ms across six spoken replies. These measure browser events only. The exports contained no per-turn ratings, introduction labels or transcripts. Do not treat the clarification count as an error rate. Check the intended requests before changing routing.

The listener confirmed that the first two turns both requested the Python fee, and that silence after the stop request was correct. The follow-up after the unavailable-fee response remains unknown. These observations confirm two misses and one correct stop. They cannot establish the exact recognizer output.

### Short fee questions

The local Telugu worker now accepts complete short course-and-fee phrases without requiring ఎంత. The entire phrase must match a reviewed course name and fee wording to supply a price. Unknown names can trigger a clarification. Never substitute a previous Python price for an unrecognized course.

A locally generated పైథాన్ ఫీజు reached the recognizer as పైథన్ ఫీజు in both clean and deterministic noise conditions. The old lab asked for the course twice. The corrected lab selected the Python fee on both replays. This is one reproducible failure mode. The actual microphone attempts contained no stored transcript. In the same 14 synthetic checks, two stop and two unknown-course controls behaved as intended. Eight attempts still required clarification across the other short forms, including English speech in Telugu recognition mode and a misheard Java name.

A muted Edge trial replayed the same short synthetic Python question twice during playback. Both selected the Kavitha fee reply, with browser playback events at 679 and 675 ms after speech ended. The next unknown course prompted clarification at 684 ms. This does not establish microphone accuracy. The Python regression passed 9,090 tests in each environment with one warning per run. The isolated database stopped.

### Second live session and recognition checks

Two cumulative snapshots contained nine distinct turns. Eight asked for clarification, including two unresolved course names and six unresolved requests. The listener confirmed that the first question was about Python and the second about Java. Maya missed Python and selected the unavailable-fee clip for Java. No Python price or stop was selected. One turn overlapped playback. Median speech-end to browser playback was 786.4 ms. No transcript or reply rating was available.

The optional Telugu Kavitha lab now records three boolean indicators before normalization, courseCue, feeCue and stopCue. These check exact words and cannot identify the specific course or establish intent. They do not influence the reply. A muted browser export confirmed all three flags on each of two short Python questions and an unknown course. Both Python turns matched course and fee words. Only the fee word matched for the unknown course. The focused suites passed 113 tests in each Python environment and 46 JavaScript tests.

### Third live session

The two exports contained 13 distinct detected turns across two microphone starts. Seven appeared identically in both snapshots. Ten turns led to clarification, one selected the Python price, one stopped and one returned no speech. The median speech-end to browser playback was 726.5 ms for 11 replies. Four detections overlapped playback with a median 86.7 ms to the stop command. These are software timings. No reply ratings were saved.

The first capture had no exact course-name matches. In the second capture, turn 12 matched both course and fee cues and selected the Python price. Turn 13 matched a fee word only. Turn 14 matched neither cue and the lab retired the pending fee question. Turn 15 matched a course word without a fee word. The lab no longer had a pending fee question, so a bare course name could not supply a price. The boolean cues cannot establish the speaker's intent or identify the missing words. Preserve the one-turn safety boundary.

The listener confirmed that Python was answered clearly at ₹8,000. The next request was for Java. The lab missed that change of course and played the other voice during clarification. The cue flags cannot recover the exact words spoken.

### Java follow-ups and voice continuity

The optional Telugu Kavitha lab accepts explicit short Java turns such as “మరి జావా?” or “next Java” after a known course or during a pending course clarification. The response says that Java pricing is unavailable. An unknown name still needs clarification. A course change cannot inherit the Python price.

All Telugu clarification and manual choice playback in this mode now uses local Kavitha audio. For requests without a dedicated clip, she says “చెప్పండి, వింటున్నా” and the page shows the specific message. The export marks substituted prompts with spokenFallback. The original lab and other languages retain their own voices. No new synthesis purchase or uploaded microphone data.

Across eight synthetic Java follow-up checks, five selected the unavailable-fee reply. Both “మరి జావా?” and “next Java” worked clean and with deterministic noise. Both one-word attempts and one noisy suffixed phrase were misrecognized. Both unknown-course controls asked for clarification and both stop controls stopped. Physical microphone verification remains open.

After a preparation timeout during regression, a muted Edge rerun completed all four interruptions with Kavitha clips. Python fee, unavailable Java fee, unknown course clarification and a Java retry started playback 687, 683, 681 and 671 ms after speech ended. Regression passed 9,114 tests in each Python environment with one warning each and 48 browser-script tests. The isolated database shut down.

### Repeated clarification after the Python question

In the next eight detected turns, six responses substituted the same listening clip. Four of those had a fee word without a known course. The listener reported hearing the listening phrase instead of a Python answer. Exact wording remains unknown.

The Kavitha lab now plays that clarification once and waits with a visible question on repeated misses. Fee cues and unsuccessful pending-course replies can expose optional manual choices without restoring a stale topic. A tap never counts as successful speech recognition. New speech, cancellation and language changes invalidate old buttons. The lab also accepts explicit forms such as “పైథాన్ ఫీజు చెప్పండి”. A fee word alone cannot select Python.

Two simulated unclear questions in muted Edge produced one listening clip and one visual question. Selecting Python played the price separately. A subsequent clear spoken request returned the Python fee. The focused suite passed 135 tests per Python environment and 50 JavaScript tests. Live recognition of the listener's original request remains unverified.

### Nine-turn microphone review

The first turn selected and completed Python fee playback from speech. Turn five played the unavailable-fee response. Seven turns requested clarification. Two played the listening clip and five used text only. No manual selections, interruptions or ratings were recorded. Median speech end to browser playback was 812 ms across four spoken replies.

The previous interface hid both course buttons on all seven clarifications. In Kavitha Telugu mode a course-only cue or repeated clarification can now show the optional manual choices. This supplies no topic to the recognizer. Replaying the nine exported response categories and cue flags through the updated interface offered choices on six turns without changing any route. This was a UI simulation with no audio. The browser-script suite passed 51 tests.

### Running the lab

From the prepared Windows repository run the following for a 15-minute loopback lab. The microphone needs explicit activation and stops after five minutes. The default lab still runs without the option.

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& apps/api/.venv314-voice/Scripts/python.exe -I -B -X utf8 scripts/day88_live.py --kavitha
~~~

The optional mode verifies seven local WAV hashes before opening the page. It uses recorded Telugu replies for the AI introduction, fictional Python price, unavailable Java fee, correction from Java to Python, payment difficulty, beginner guidance and a brief invitation to speak. No live cloud synthesis, external audio transmission, LLM or business actions. Missing or mismatched recordings prevent this mode from starting.

Use headphones. Prepare the recognizer, start the microphone, wait one second and play the introduction once. Ask about Java, correct it to Python, mention difficulty paying and say you are new to coding. If asked for the course, say “పైథాన్ కోర్సు అండి”. Stop with “వద్దు”. Review replies, end the session and save numeric results. Optional replyRating codes are 1 correct and natural, 2 correct but robotic, 3 wrong answer, 4 asked again and 5 cut off. Skipped labels are omitted. The voice field identifies the selected recording family.

In 14 synthetic detector checks, the four previously unsupported follow-ups each selected their intended reply in both clean and noisy audio. Both correction probes selected the correction. Two unknown-course probes prompted clarification. One of two short fee follow-ups was misheard. In muted Edge, two of three named four-turn trials followed the entire intended sequence. One missed the course correction and the payment question that followed. In a separate five-turn trial with the course deliberately omitted, the lab requested clarification, accepted the spoken Python course name and continued correctly. Browser playback events do not measure audible stopping or physical microphone performance. The earlier seven failed probes remain open.

Both Python environments passed 9,074 tests each with one warning each. The 46 JavaScript tests passed. The isolated database stopped after the run. No production flags or paid services were enabled.

## Reference-led review · 28 December 2026

### Round 3 · brief replies and course recovery

The [short-reply panel](voice-options.md#round-3--short-replies-and-humour) received eight overall ratings. No speaker led on the two new prompts. The optional prompt planner now yields the turn after an unambiguous request to speak. Playful guidance stays confined to approved full opening turns with greeting-only history. No generated business reply or new action authority was added.

The Telugu lab handles contracted fee questions such as “పైథాన్ ఫీజెంతండి?” with explicit course names. After two unresolved course requests it can play the hash-checked Day 91 examples. If the local clip is missing the original fallback remains. The optional introduction label stays in the browser and numeric export, outside recognition and routing.

A muted Edge run with a complete synthetic unnamed fee question twice, followed by a named answer, returned clarification, spoken examples, then the Python fee. Two earlier attempts did not exercise that sequence. The named probe went directly to the Python fee twice, then a bare answer triggered clarification. A clipped question returned generic clarification throughout. Gain normalization still left seven of 32 cases unresolved. Shifting recognition margins on those misses recovered an occasional Java transcript without reliable Python improvement. Neither experiment was adopted. Physical microphone validation is open.

Regression passed 9,067 tests per Python environment with one Starlette warning each, plus 45 browser-script tests. The disposable PostgreSQL server stopped after the run. Production flags remain disabled.

The approved [Sarvam trial](voice-options.md#approved-sarvam-audition) received 30 verified overall ratings and 20 in Round 2. Kavitha led the follow-up. The quality target and first-audible-response timing remain open.

### Round 2 · noisy first turns

Two separate muted Edge checks used synthetic caller audio during the introduction. The prepared local worker selected the Python price and the Java unavailable response. Stop commands took 80.6 and 80.9 ms from detected frame onset. Browser playback started 707 and 734 ms after speech ended. Replies were pre-rendered. Physical interruption timing and the original caller's first-turn miss remain unverified. Regression passed 9,061 tests in each Python environment with one warning each, plus all 44 JavaScript tests. The isolated PostgreSQL instance shut down and the six disabled switches were checked in both environments.

The [second listening panel](voice-options.md#round-2--kavitha-and-srinath) contains 16 new replies and four repeated controls. A separate local test sent twelve earlier fictional questions and four new ones through the 16 kHz detector and recognizer in clean and deterministic low-noise conditions. The detector received synthetic audio only.

Keeping all detector margins led to 25 clarifications out of 32. Adding 40, 100 or 200 ms of quiet on both sides of every trimmed question produced 8, 13 or 18 respectively. Applying 40 ms everywhere lost one clean question. The lab now replaces discarded steady noise with 40 ms of quiet per side only for Telugu turns with unknown context and enough discarded audio. Existing clean trimming and pending fee follow-ups stay unchanged. The lab also accepts the observed spelling ఫీజ్ in an otherwise complete fee question. Uncertain names still require clarification.

Correct routes increased from 23 to 25 out of 32. Two older noisy Python questions improved. Seven older cases still needed clarification. All eight new cases routed correctly before and after. No wrong price was selected. The margin was chosen using these examples, so independent recordings and physical microphone interruptions remain necessary. Memory guards stopped some combined experiments. Separate processes and single-threaded math libraries allowed completion without changing the guards.

[Private timeline guide, controlled samples, pipeline, timing and regression](voice-reference-study.md) · [Voice shortlist, architecture and costs](voice-options.md)

Voice acceptance remains open. The 48 initial ratings, 12 follow-up ratings and seven unique live interruptions were reviewed. Slower delivery showed no preference in the follow-up. First-turn Python recognition, expressive delivery and direct acoustic timing remain open. The two synthetic browser trials used recorded fictional replies. No deployment, training or roadmap change. The earlier checkpoints below are historical.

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
