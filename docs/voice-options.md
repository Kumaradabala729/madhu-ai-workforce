# Telugu voice options and operating estimates · 28 December 2026

Use the [local study](voice-reference-study.md) as the control. The reference shows short acknowledgements, longer explanations and a switch to Telugu within one exchange. A candidate must sustain those transitions, keep course terms clear and preserve amounts without losing the speaker’s conversational character. No vendor received the recording.

## Approved Sarvam audition

Under a ₹10 existing-credit ceiling, five original fictional prompts were sent to six [stock voices](https://docs.sarvam.ai/api/api-guides-tutorials/text-to-speech/voices) using the [REST endpoint](https://docs.sarvam.ai/api-reference/text-to-speech/convert). No recharge, recording upload, customer details or production integration. Each speaker received the same 366 characters across a greeting, a Python price, an installment concern, a Java correction and a language switch.

| Model | Speakers | Completed requests | Median full HTTP response | Estimated credits before tax |
|---|---|---:|---:|---:|
| v4 Flash | Bindu, Srinath, Kavitha, Charan | 20 | 862.5 ms | ₹2.928 |
| v3 | Ishita, Shubh | 10 | 1,463 ms | ₹2.196 |

The [published rates](https://docs.sarvam.ai/api/getting-started/pricing) imply ₹5.124 total. Dashboard debit unverified. These sequential timings include response transfer, exclude playback and do not establish streaming latency. Different speaker sets and order limit comparisons. All 30 mono 24 kHz WAVs passed format checks. Edge decoded every level-matched panel clip to the expected PCM hash.

All 30 overall ratings were verified against the blind key and original WAV hashes. Kavitha and Srinath led this single-listener trial. Their means differed by just one rating point summed over five prompts. Both shared the highest score on the fee and language-switch questions. No sample reached 9/10. Separate expression, pronunciation and accent scores remain unavailable. Keep individual results local. Compare these two voices on unseen dialogue and repeated controls before any selection.

## Round 2 · Kavitha and Srinath

Both voices read the same eight new fictional replies covering a warm opening, a short acknowledgement, a payment concern, a course correction, a gentle joke in response to a joke, a name with a proposed date and time, a mixed-language demo suggestion and an English reply. The joke belongs only in the fictional humour scenario. No change to the production dialogue policy.

The local listening form presents ten pairs. Each speaker appears first five times. Four exact prior panel clips serve as repeated controls for fee and installment questions. New pairs use the same RMS target within each pair, with peak headroom. All 20 decoded PCM hashes matched the blind key in muted Edge. Score overall delivery, naturalness, expression and pronunciation separately. Compare repeated controls before interpreting differences. Different prompts between rounds prevent a direct estimate of improvement.

Median full HTTP response time for the eight new replies was 804.5 ms for Srinath and 946.5 ms for Kavitha. Four shorter fictional caller questions were reserved for recognition checks and excluded from these medians. No concurrent load or audible timing was measured. The additional 1,174 input characters imply ₹2.348 at v4 Flash PAYG rates. The two rounds together imply ₹7.472 before tax within the original ₹10 ceiling. These amounts are estimates from request logs. Only the provider's billing record can establish the actual debit.

All 20 overall ratings were verified against the original WAV hashes and four repeats matched prior panel PCM. Kavitha led on six of eight new pairs and tied on two. She also led on both controls. Three of the four controls changed by one point on repeat. This is one listener and a small prompt set. No clip met the 9/10 goal. Detailed fields were partial. Keep Kavitha as the next experimental reference, leave production disabled and reassess humour, mixed speech and the introduction. Test the lower-rated short acknowledgement against an alternative male speaker before any selection.

## Round 3 · short replies and humour

Six new fictional replies used Kavitha, Srinath and Charan. Each voice read the same short invitation and a self-directed joke about a charging break in response to an explicit tea-break question. Two prior listening clips were repeated exactly. Median full HTTP response was 375 ms for the six very short requests. The 159 input characters add an estimated ₹0.318, bringing all three rounds to ₹7.790 before tax. No actual account debit was inspected. End this trial without further requests.

All eight overall ratings matched the blind key and WAV hashes. All three voices tied on both new prompts. Both controls received the same overall score as the new invitations. The joke scored lower for every voice. No separate expression or pronunciation ratings were submitted. Changing the speaker alone showed no advantage here. Keep humour optional and evaluate it in conversational context before adopting it. Six browser decodes matched exactly. The two other clips had one and seven samples differing by one PCM level respectively, with no length change.

## Audition order

1. Compare two stock Telugu voices each from [Sarvam Bulbul v4 Flash and v3](https://docs.sarvam.ai/api/api-guides-tutorials/models/bulbul) with [Google Gemini TTS](https://docs.cloud.google.com/text-to-speech/docs/gemini-tts). Test the same English-to-Telugu transition, mixed-script terms with Telugu suffixes, apology, objection, correction and quiet closing. Sarvam documents Telugu and English, streaming interfaces and pace controls. Start at defaults, vary one documented control at a time and test socket cancellation. Confirm available pitch, loudness and temperature ranges per version. Gemini TTS lists Telugu and offers prompt-based delivery. Check whether a calm, concise style survives numbers and mid-turn switches. Confirm streaming for the chosen model and endpoint before timing. Verify [Sarvam commercial terms](https://docs.sarvam.ai/api/getting-started/commercial-licensing) for the exact version, especially v4. A v3 license cannot settle v4 rights.
2. Compare stock [Azure Telugu Shruti and Mohan](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=tts) and [Chirp 3 HD](https://docs.cloud.google.com/text-to-speech/docs/list-voices-and-types) as additional controls. Verify per-voice language, pronunciation and supported streaming options. Do not send generic style tags, phoneme syntax or SSML unless documented for that voice. For [ElevenLabs](https://elevenlabs.io/docs/overview/models), confirm Telugu on the precise expressive model and account. A fast model's advertised latency does not establish the expressive model's latency or Indian accent.
3. If local processing is essential, prioritize [Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts) for descriptive speaking style, Telugu and English. Its gated card declares Apache 2.0 and approximately 1,806 training hours. Obtain approval for gated access and test peak memory in isolation. [IndicF5](https://huggingface.co/ai4bharat/IndicF5) declares MIT and about 1,417 hours. It requires authorized reference audio and matching text. Exclude the supplied call. Standalone English, streaming, voice consistency and hardware fit need testing. No model license establishes all contributor rights.
4. Keep [SYSPIN, Piper Venkatesh and Mithi Tiny](day-88.md) as local controls. SYSPIN is limited by whole-utterance inference and script handling. Piper gives early native chunks at high CPU use. The earlier [Mithi Tiny](https://huggingface.co/Oomni/mithi-tiny) WASM trials missed the 500 ms first-chunk target. Review model, attribution, runtime and speaker terms separately before deployment.

Unmeasured for all external candidates are Andhra and Telangana listener preferences, Indian English, pronunciation, natural pitch and rhythm, emotion, end-to-end timing, interruption reliability and sustained concurrency. Cloud inference moves compute off the laptop and introduces network jitter and provider access to requests. Require synthetic prompts first, written confirmation of voice rights, commercial terms, provenance, retention, training use, data location, quotas, deletion and availability. Test rate limiting, retries, cancellation, late audio and failover at expected concurrency. Obtain separate approval for any paid trial.

If stock voices fail, commission a consenting professional only after scope approval. Specify training and synthetic use, languages, compensation, permitted products, duration, withdrawal, deletion and model retirement. Use original scenarios and held-out speakers for review. Include coastal Andhra, north Andhra, Rayalaseema, Hyderabad, Warangal, Karimnagar and other Telangana listeners. Do not treat a single accent as universal.

## Architecture decision pending listening

| Approach | Speech and interaction | Business control, reliability and tradeoffs |
|---|---|---|
| Modular streaming STT, dialogue and TTS | Testable text and pronunciation. Risk of lost prosody, serial delay and premature phrase boundaries. Stop local output and discard expired stream IDs. | Reuses verified context, authorization and idempotency. Easier component replacement and independent costing. Several streaming components to maintain and monitor. |
| Native audio conversation | Possible continuity across pauses and code switches. Check Telugu, interruption and truncation on [OpenAI Realtime](https://developers.openai.com/api/docs/guides/realtime-conversations) and [Gemini Live](https://docs.cloud.google.com/gemini/platform/models/live-api) separately from TTS. | Higher exposure of live audio and dependence on vendor session behavior. Harder to validate facts before speech. Tool requests must stay advisory. Session recovery, token growth and replay require testing. |
| Hybrid with deterministic MADHU backend | Expressive speech for conversational turns, checked realization of verified facts. May change timbre or add delay at handoffs. | Retain authoritative tenant-scoped retrieval and actions. More complex synchronization, cancellation and fallback. Potentially pays for two models. |

Continue the modular lab while collecting evidence. The prepared synthetic path shows low routing overhead but lacks dynamic speech. Before any design change compare the three paths with identical fictional dialogues, measured first audible output, cancelled-turn leakage, exact amounts and listener scores. Reject any path that speaks an unverified commitment, crosses tenant scope or duplicates an action. No production architecture selected.

## Cost scenarios

Published prices are inputs to a hypothetical five-minute conversation. No billable usage was measured. Assume 400 billed TTS characters, one full STT minute, 2,000 uncached prompt tokens and 200 completion tokens per connected minute. Recount Telugu characters and tokens with actual billing data before budgeting.

[Sarvam PAYG pricing](https://docs.sarvam.ai/api/getting-started/pricing) gives ₹0.49/min STT, ₹2 or ₹3 per thousand characters and introductory 105B chat rates of ₹10/M input and ₹25/M output. Chat is ₹0.025/min or ₹0.125 per call. TTS is ₹0.80 or ₹1.20/min. Add an illustrative ₹0.10/min infrastructure allocation and [Twilio India outbound mobile](https://www.twilio.com/en-us/voice/pricing/in) at $0.0496/min, using a hypothetical ₹85/USD for arithmetic only. Confirm routing eligibility separately. No taxes, minimums, recording, media stream fees, carrier surcharges, retries, support, fixed capacity or discounts included.

| Scenario | ₹/min | ₹/5 min | ₹/1,000 min | ₹/10,000 min | ₹/100,000 min |
|---|---:|---:|---:|---:|---:|
| v4 Flash + STT + chat | 1.315 | 6.575 | 1,315 | 13,150 | 131,500 |
| v3 + STT + chat | 1.715 | 8.575 | 1,715 | 17,150 | 171,500 |
| v4 with illustrative infrastructure and phone | 5.631 | 28.155 | 5,631 | 56,310 | 563,100 |
| v3 with illustrative infrastructure and phone | 6.031 | 30.155 | 6,031 | 60,310 | 603,100 |

[Google TTS pricing](https://cloud.google.com/text-to-speech/pricing) implies Chirp 3 HD at $30/M characters costs $0.012 per connected minute at the same volume above allowances. Gemini 2.5 Flash TTS at $10/M audio tokens and 25 tokens/s costs $0.0075 for 30 generated seconds plus text at $0.50/M tokens. [GPT-Realtime](https://developers.openai.com/api/docs/models/gpt-realtime) at $32/M audio input and $64/M output requires actual session token counts, history and cache usage. Do not equate native audio billing with TTS alone. Other quotes and local hardware, power, hosting and support costs remain open. Quality and safety gates precede any price decision.
