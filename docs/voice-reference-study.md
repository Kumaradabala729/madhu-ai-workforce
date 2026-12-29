# Day 88 voice quality review · 28 December 2026

**Acceptance remains open.** This review revisits voice quality on top of the existing development work. No change to release status. See the [provider and architecture comparison](voice-options.md). The private timeline, source, recognizer hypotheses and listener forms stay outside version control.

## Reading the private timeline

Open tmp/reference/Review.html on the study laptop. Each time button seeks within the local recording with a short margin. The full player covers quiet intervals too. The adjacent measurements.json retains frame observations. Keep both private. No external transcription, speaker embeddings, training, voice cloning or provider identification.

PyAV decoded a single 48 kHz mono AAC stream, 187.392 seconds. Analysis used mono 16 kHz PCM. No decoded timestamp jumps above 2 ms. Peak magnitude 0.355 of full scale and no digital clipping observed. The 10th percentile 20 ms frame level was −56.3 dBFS. This includes quiet audio and cannot establish microphone noise or SNR. AAC, call processing, microphone position, gain changes and packet concealment can all influence the result. Absence of a timestamp jump cannot rule out audible artifacts.

Energy above −44 dBFS in 10 ms frames separated by at least 320 ms of quiet defined candidate regions. We retained 56 regions in 30 conversational groups. Gaps inside regions count from 100 ms. Role estimates use dialogue sequence and probable meaning with level and pitch as secondary checks. Roles are provisional on a single mixed channel. Ambiguous regions were excluded from speaker comparisons. English Whisper word times can drift across the opening. The later Indic recognizer often writes English terms phonetically in Telugu script. The timeline retains machine output including mistakes. Listen before quoting, assigning a speaker, or using any words as ground truth.

| Probable role | Regions | Seconds including internal gaps | Median region F0 | Median active level |
|---|---:|---:|---:|---:|
| Agent | 38 | 92.81 | 117.2 Hz | −28.5 dBFS |
| Customer | 11 | 32.53 | 146.8 Hz | −25.7 dBFS |
| Uncertain | 7 | 8.45 | excluded | excluded |

About 53.6 s remain outside these regions, including short rejected sounds. F0 uses normalized autocorrelation on 50 ms windows every 20 ms, roughly 80–390 Hz, correlation above 0.64 and local consistency checks. Unvoiced intervals have no pitch observations. The line chart connects observations for display. Large movements can still reflect octave errors. The agent's median within-region P10–P90 pitch spread was 3.7 semitones. Absolute pitch is speaker dependent and unsuitable as a synthesis target.

The agent's median estimated rates were 171 whitespace words/minute and 221 per active minute. The median envelope peak rate was 4.84/s. These are rough rhythm indicators. Telugu suffixes, ASR segmentation and weak consonants bias them. Verified word durations, syllable counts, stress, phoneme accuracy and perceived voice stability require native alignment. The timeline presents per-region duration, internal pauses, energy percentiles, pitch movement and unverified text. Nine adjacent customer-to-agent transitions show 1.67–2.51 s gaps, median 2.13 s. The median quiet interval between adjacent agent regions was about 0.54 s, conditional on segmentation. Neither duration is a prescribed pause or a measure of the other system's computation.

## Listening guide

The following are interpretations to check by ear. Timing has stronger support than wording. The labels describe conversational functions. Pitch alone cannot establish emotion.

| Seconds | Likely event and acoustic cue | Implication for Maya |
|---|---|---|
| 0.11–2.75 | Brief English opening and help question, ending down about 3.3 semitones | A friendly question can end low. Avoid a compulsory rise. |
| 18.44–26.53 | Probable switch request, Telugu acceptance at 22.12–24.11 ending down 2.1 semitones, about 740 ms before a question | Confirm a switch once and invite the next detail. Check for audible speaker changes across languages. |
| 37.11–57.34 | Telugu explanation with English course terms and follow-up | Listen for retained consonants, suffix attachment and breaks before figures. |
| 58.35–66.16 | Possible misunderstanding, then clarification from 61.86 | Narrow the question and preserve the known topic. |
| 73.75–86.92 | Short reaction ending down 1.6 semitones, later invitation ending up 2.3 | Compare surprise, encouragement and curiosity with a neutral reading. |
| 93.67–100.39 | Possible apology, downward movement around 2.3 semitones | Check for empathy without sounding hesitant or excessively apologetic. |
| 112.56–117.19 | Scheduling exchange | Keep dates and qualifiers together. Never imply confirmation without evidence. |
| 128.47–141.99 | Payment question and explanation. A roughly 10-semitone estimate around the answer is suspect. | Listen for reassurance versus overconfidence. Verify currency and acronym pronunciation by ear. |
| 145–149.49 | Ambiguous quick exchange | Insufficient evidence to claim a successful interruption. |
| 165.43–176.91 | Follow-up and next-contact language | Separate a proposed next step from a promise. |
| 178.98–185.62 | Thanks and closing | End cleanly without restarting an offer. |

Continuity of accent, Indian English vowels, Telugu inside English, names, dates, mixed numbers, degree of compression and perceived professionalism remain unverified. Use fictional equivalents for new testing. Do not repurpose the call as a voice prompt.

## What actually runs

1. The customer voice services handle access checks, tenant scope, input limits, capacity and request lifecycle. conversation_voice_service handles recognition and language validation. voice_generation_service.generate_from_trusted_voice feeds trusted transcription into the conversation flow. Intent, context and allowed knowledge inform generation. Retrieved content is untrusted. Response safety and authorized, idempotent business actions remain separate. There is no demonstrated continuous production microphone-to-synthesizer path here.
2. The optional intent/context path in llm_service now adds bounded guidance from spoken_delivery after validation. It selects language, correction, concern, choice, handoff, closing or direct delivery using the current turn, prior user turn and requested attribute. It asks for one thought at a time, minimal repetition and intact amounts, dates and qualifications. Only fixed instructions are added. No new authority or fact rewriting. These heuristics can miss compound switches and Romanized Telugu. Prompt guidance alone cannot guarantee generated factual accuracy.
3. The lab uses a 16 kHz worklet, 20 ms frames, roughly 300 ms pre-roll, 80/120 ms onset checks and 440/600 ms endpoint windows. Overlong turns are discarded. Echo cancellation and noise suppression are requested, automatic gain disabled. Actual device behavior varies. A local worker uses IndicConformer int8 for Telugu/Hindi or faster-whisper base for English. It resolves reviewed aliases and context and selects a fixed fictional clip. It cannot transact. No live LLM, knowledge lookup or streaming TTS occurs in this path.
4. SYSPIN normalizes NFC and uses script-specific character IDs. Raw Latin mixed with Telugu and unexpanded digits are problematic. ONNX produces a whole waveform at scales 0.667, inverse rate and 0.8. PyAV converts to PCM16. Piper emits sentence chunks. The bench inserts 2,756 samples at 22,050 Hz per join. No random pitch, artificial breaths, noise, time stretching or unsupported SSML was added.
5. The browser discards late results even if transport abort fails, preserves the first playback event through stalls and counts resumes. Changing language clears stale clip/context state and discards partial speech through quiet. This avoids routing an old fragment, but the lab can lose the previous topic on manual switching. Recognition of a brief acknowledgement does not prove it is always safe to interrupt.

## Isolation and likely causes in priority order

Run scripts/voice_experiment.py separately with syspin and venkatesh using the existing isolated voice environment and local Day 85 diagnostics. Then run scripts/voice_panel.py. Preserve the current batch before regenerating. The synthetic study retained fictional input, fixture wording, exact TTS text, native arrays, processed WAVs, timings and hashes under tmp/voice-study. synthetic-trace.json separately traces a clean synthetic Telugu fee probe through the actual worker to python_fee and te-fee-100. A cold replay took 1,959 ms for STT, 3.6 ms for intent and 6.6 ms for context/routing. No invented LLM response or token timing. The listening variants are authored controls, independent of any future LLM output.

Eleven Telugu scenarios × two wording variants × two voices, plus four SYSPIN English controls. Same-language text is identical across voices within each condition. Some changes alter length or question structure. Only the switch and closing pairs isolate punctuation closely. English includes a repeated neutral help question and a new repair question. Loanwords are transliterated. True multilingual synthesis on a continuous voice remains untested.

| Telugu condition | Median speech s | Warm first native output / complete ms | Median pitch span st | ASR character edits / characters | Median process CPU | Median synthesized-speech STT ms |
|---|---:|---:|---:|---:|---:|---:|
| SYSPIN earlier | 5.167 | 2001 / 2004 | 6.76 | 11 / 587 | 16.3% | 230 |
| SYSPIN revised | 4.272 | 1588 / 1592 | 6.60 | 11 / 509 | 16.4% | 183 |
| Venkatesh earlier | 4.885 | 91 / 192 | 7.94 | 13 / 587 | 79.8% | 225 |
| Venkatesh revised | 3.933 | 75 / 157 | 8.19 | 21 / 509 | 82.1% | 174 |

- **Pauses and phrasing.** Changing a period to a comma in the switch acknowledgement moved the measured gap from 290 to 380 ms on SYSPIN and 250 to 100 ms on Piper with one extra recognition error. The closing changed from 310 to 300 ms and from 430 + 170 to 100 + 200 ms respectively. There were 22 inserted Piper joins across 22 renders. Punctuation interacts with the model. Avoid global punctuation replacement. Repeat across seeds before attributing causality.
- **Wording and pronunciation.** Shorter clauses reduced median duration on both models. The revised Piper readings produced more recognition errors. English had zero edits on only four samples. Recognizer agreement cannot certify a natural accent. Check technical terms, endings, payments and opt-outs before adopting any changes.
- **Expression and switching.** Both models vary pitch more widely than the reference by this measure. Simply increasing pitch variation lacks support. Check whether emphasis falls on the intended phrase. Single-script encoding limits continuous English switching. Prefer native multilingual auditions before building more transliteration rules.
- **Turn latency.** Cold recognition and waiting for whole utterances can break conversational flow. Prewarming improved one trial. The fast Piper chunk is internal and never played progressively here.
- **Audio conversion.** All 48 processed durations agreed with native lengths plus known joins within 0.063 ms. Muted Edge decoded 47 level-matched clips exactly. One sample of 50,899 differed by one PCM level in the other clip. Browser decoding is a low priority suspect under these conditions. This checks duration and digital decode, leaving resampling coloration, DAC, speakers, room acoustics and telephone codecs open.

## Timing, resources and regression

Two single synthetic WebAudio interruptions in muted Edge using the local server, during regression. Both selected python_fee. The warm case used 2,234 ms preparation. These are independent examples with no percentile guarantee.

| Stage in ms | Cold | Prepared |
|---|---:|---:|
| Intro playback event | 13.4 | 15.0 |
| Onset to detection / stop command | 84.2 / 84.7 | 84.3 / 84.8 |
| Endpoint delay | 604.3 | 604.3 |
| STT including lazy setup | 2521.7 | 111.3 |
| Intent / context and route | 1.32 / 2.78 | 1.18 / 1.55 |
| HTTP round trip including recognition | 3871.4 | 118.8 |
| Reply playback event after response | 10.7 | 10.0 |
| End of speech to playing | 4486.6 | 733.3 |
| Interruption onset to next playing | 6806.8 | 3053.1 |

Windows 11 Home, Core i5-1335U, 10 physical / 12 logical cores, 16 GB installed, 15.69 GiB usable. Initial 7.65 GiB RAM and 8.06 GiB commit available, about 348.5 GiB disk free. Intel Iris Xe, no usable NVIDIA CUDA provider detected. Adapter memory reporting cannot establish dedicated or free VRAM. GPU load and peak VRAM unmeasured. ONNX Runtime 1.32 CPU and Azure providers, Python 3.14.11 in both environments, PyAV 18.1.1, NumPy 2.4.6, faster-whisper 1.2.1, sherpa-onnx 2.0.4. Start guard 2.5 GiB available RAM, running guard 1.5 GiB and 5 GiB free commit. Run one experimental model at a time.

SYSPIN peak process memory 479.12 MiB, setup 4 ms and first Telugu synthesis 2,528 ms. Piper 340.29 MiB, setup 985 ms and first synthesis 3,326 ms. CPU normalized across logical processors. Piper's warm first native chunk meets the 300–500 ms budget here. SYSPIN misses it. Neither the 200–300 ms audible stop nor 1–1.5 s first audible response target has been acoustically verified.

Full Python regressions passed 9,058 tests in each environment (45.81 and 39.01 seconds), one warning each. Both dependency checks passed. Isolated loopback PostgreSQL with SCRAM, migration cycle, cleanup and shutdown. Six feature switches checked off. JavaScript suite 44 passed. Muted Edge also verified the private seek player, panel decode and rating export. No real microphone, paid inference, live telephony or physical output measurement in this run.

## Acceptance and next measurements

All 48 initial overall ratings were received and matched to original files. The revised Telugu wording scored lower on average. Keep earlier controls. Individual ratings remain local.

The 12-clip follow-up compared native rate settings 1.00 and 0.94 on two voices across three Telugu prompts. All six within-voice comparisons tied on overall quality. Four reused source WAVs scored higher on repeat, so changes between panels cannot establish improvement. No separate expression ratings were submitted. Retain 1.00 for the baseline and compare expressive delivery with identical wording, repeated controls and a separate expression score. A 9/10 target on each key dimension requires native review and owner approval.

Five cumulative live exports represent seven interruptions in one session. Median onset to browser stop command was 80.7 ms. Median speech end to browser playback was 934 ms for six spoken replies. The stop route had no reply. Four turns requested clarification. Listener feedback confirms a missed first-turn Python request even though the course was named. The unavailable Java fee and silence after refusal matched expectations. The exports cannot distinguish recognition errors from routing errors. Keep the uncertainty fallback and test recognition under overlapping playback before changing intent rules.

For live checks use scripts/day88_live.py and explicitly start the microphone. Use fictional details only. Try silence through the intro, a brief acknowledgement, a full Python fee interruption, correction to Java, repeat and language change. Check that the unknown fee stays unknown, cancelled speech never resumes and no action runs. Repeat with headset and speakers, quiet and room noise. Export timing plus listener observations. To measure physical stop and first audible response, use a consented two-channel acoustic capture with synchronized onset and output, then repeat enough trials for median and tail latency.

Before adoption, repeat blinded trials with new material, independent Andhra and Telangana listeners, names, currency, dates, suffixes and English-heavy turns. Confirm semantic equivalence and test generated responses against exact authorized facts. Obtain explicit approval before external inference, major downloads, custom recordings, training or architecture changes.
