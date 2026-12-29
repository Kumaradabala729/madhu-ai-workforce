# Day 92 — Consolidated voice work

This is the dedicated voice development day for the Day 92–95 block. [Day 91](day-91.md) remains the listening baseline. No voice was selected for production. Keep raw reviews, recordings, models and benchmarks local.

## Spoken recovery

The local Telugu lab uses a short repair prompt after an unsuccessful answer to a course clarification. It asks for a complete restatement, “క్షమించండి. మీ ప్రశ్న ఇంకోసారి చెప్తారా?” It carries no catalog value, name or suggested price. The UI drops the old course and pending question, records a clarification and keeps manual choices hidden. A new explicit course question can start fresh. Other languages, named courses, complaints, stops and ordinary clarifications retain their previous behavior.

On the prepared laptop, run these commands separately from the repository root.

```powershell
& apps/api/.venv314-voice/Scripts/python.exe -I -B -X utf8 scripts/day92_retry.py render
& apps/api/.venv314-voice/Scripts/python.exe -I -B -X utf8 scripts/day92_retry.py check
```

The existing offline SYSPIN provider rendered the final clip in its original voice at normal speed. Earlier phrasings missed a key word in local transcription. The final 2.914 s recording returned zero edits in 34 normalized characters with both key terms present. This checks one synthetic sample. Neither articulation in the field nor emotional clarity is established. The lab uses its prior generic prompt when both optional files are absent. A partial or mismatched pair fails loading. No live audio was captured.

## Technology review

| Candidate | Evidence and next decision |
|---|---|
| Current local voices | [Matched Day 90 recordings](day-90.md) and the level-matched repeat did not reach the listener target. Retain them for comparisons. |
| [Mithi Tiny](https://huggingface.co/Oomni/mithi-tiny) | The card lists Satvik and Charvi and declares Apache 2.0. Review attribution, runtime dependencies and speaker provenance separately before distribution. |
| [Microsoft Azure Speech](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=tts) | The catalog lists Telugu Shruti and Mohan. Regional fit and end-to-end latency are untested. |
| [Google Cloud Text-to-Speech](https://docs.cloud.google.com/text-to-speech/docs/list-voices-and-types) | The Telugu Chirp 3 HD catalog includes both female and male voices. No inference or audio upload was performed. |
| Consented custom voice | [Azure professional voice consent](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/professional-voice-create-consent) requires a recorded talent statement. Obtain approval before agreements, paid work, external processing, training or a provider change. |

A future blind study should use fictional examples across names, prices, dates, code-switching, objections and repair. Match level, rotate positions, distinguish playback faults and obtain independent native reviews from Andhra and Telangana. Review data handling, cost and permitted use before any external trial. No cloud service was activated.

## Open release checks

Keep the previous first-turn misses and synthetic recovery failures in their respective results. The listener score is below 9/10. Live interruption handling at 95%, physical speaker stop time, echo, noisy calls, long-session recovery and voice rights remain unverified. None of these is authorized for production by passing text tests.
