# Day 95 — Conversation continuity and checkpoint

This local checkpoint includes [Day 91 listening and recovery](day-91.md), [Day 92 voice work](day-92.md), [Day 93 colloquial enquiries](day-93.md) and [Day 94 tone](day-94.md). It leaves production switches off and creates no persistent customer profile.

## Topic changes and memory

The opt-in resolver accepts exact Telugu and mixed-script corrections between Python and Java, including “పైథాన్ కాదు జావా ఫీజెంతండి?” The rejected and replacement subjects have to resolve to distinct catalog entries in the current organization. Ambiguous aliases, unsupported suffixes, missing entries and unrecognized actions cannot authorize a price. The original customer message is preserved. The mock provider receives knowledge for the corrected subject. A reply quoting the rejected fee is blocked.

A single reviewed acknowledgment can bridge a topic within the existing ten-customer-turn scan. It counts toward the scan limit. A second acknowledgment, an unrelated question, an opt-out or ambiguity prevents reuse of a stale course. The maximum input history stays at 50 messages. Assistant text cannot establish the customer's subject. No conversation history crosses tenants or sessions in the evaluation.

## Evidence

| Check | Result |
|---|---|
| API environment | 9,130 passed in 57.56 s |
| Voice environment | 9,130 passed in 44.19 s |
| JavaScript | 51 passed, zero skipped |
| Synthetic conversations | 200 customer turns, 80 matched lookups, 120 correctly unassigned |
| Disposable PostgreSQL | Upgrade, downgrade, upgrade and backup restore verified. Server stopped. |
| Dependency and flag checks | Both environments passed. All six switches disabled. |

Both Python suites reported the existing Starlette TestClient warning. The full run includes an isolated two-organization database correction test and all original regression tests. The local log is `tmp/voice-study/conversation/day95-final.log`. The synthetic dialogue uses two catalogs, a rolling 50-message history and conflicting assistant suggestions. It checks resolution without a model call.

```powershell
& apps/api/.venv314-voice/Scripts/python.exe -I -B -X utf8 scripts/day95_dialogue.py
node --test --test-isolation=none tests/test_day88_live_metrics.cjs tests/test_day88_turns.cjs tests/test_day88_playback.cjs tests/test_day88_microphone.cjs
```

## Approved development trial · 29 December 2026

The offline Kavitha lab recorded ten turns, seven clarifications and a median
777 ms from speech end to browser playback over five spoken responses.
The separately approved Saaras v4 Telugu trial recorded four completed turns.
The listener confirmed the sequence of Python price, unavailable fee, beginner
guidance and stop. The third question concerned being new to coding. This run
did not test installment questions. No clarification or incomplete turn was
recorded. The three spoken replies used Kavitha clips.

Browser playback started 2,715 ms after speech ended on the cold turn and
1,273 ms on each subsequent spoken turn, rounded to the nearest millisecond.
Two interruptions issued playback stop commands after 81 ms and 125 ms.
These timings do not measure physical speaker silence. The sessions differed
in length and prompts. Four successful turns cannot establish production
accuracy or isolate the effect of the recognizer.

The default lab stays offline. The separate Windows trial entry point
`scripts/day88_saaras_trial.py` is specific to this one approval. It requires
an in-memory credential via standard input, an unused reservation, browser
consent and microphone activation. Only the cloud trial sends detected audio
to Sarvam. Its cap is 12 Telugu attempts of at most eight seconds each,
including failed requests. Restarting the worker does not reset the cap.
The first attempted turn consumes the one-time reservation for this session.
Keep the reservation in place. Further cloud trials require fresh approval.
No production provider was selected. Keep raw exports and credentials local.

## Outstanding validation

Day 90 first-turn testing still has nine misses out of 24. Day 91 reply testing still has 23 clarification outcomes among 40 named attempts. These are different tasks. Manual recovery and the new repair prompt do not turn those into recognition successes. The eight level-matched clips averaged 5.625/10 from one listener. Keep the native review, noise, interruption, latency, long-session and licensing checks in [Day 92](day-92.md) open. Approval covered the development trial only. Architecture, training and production use remain undecided.
