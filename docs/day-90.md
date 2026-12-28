# Day 90 — Telugu human assistance review

The [Day 89 checkpoint](day-89.md) is on main at `52206b4`. Its listener gave the overall set 6/10 and flagged both human assistance replies. The latest exercise holds speaking rate at 1.00×. It compares the original recording with two shorter scripts using the same local Telugu voice. Each identifies the AI, explains the transfer limitation and suggests contacting the office. No call is made.

Run `apps/api/.venv314-voice/Scripts/python.exe -I -B -X utf8 scripts/day90_handoff.py` from the repository root on the prepared laptop. The script requires the reviewed Day 89 manifest and baseline WAV, the local diagnostic harness and existing model. It shuffles the three clips and stores each set under an ignored batch directory in `tmp/day90`. Keep manifests and reviews local. Match the exported batch to the manifest before interpreting scores.

## Local checks

The three embedded WAVs were distinct and their hashes matched. They lasted 4.35 to 6.88 seconds. Offline recognition returned four character edits across 177 normalized characters. This measures agreement with a recognizer. Listener review is still required for pronunciation, pauses, clarity of the AI disclosure and warmth.

Muted Edge playback started all three clips and kept only one playing. The form rejected empty, fractional and out-of-range scores. The in-memory export matched the batch, preference and three test scores. No browser microphone was used.

## Review and development checkpoint, 28 December 2026

The submitted batch matched the local manifest. One listener scored all three recordings 6/10 and selected “All need work.” Keep the current handoff wording pending stronger evidence. No model was trained or promoted.

### Conversation recovery

The offline lab consumes the prior course once. An unresolved turn, unrelated request, clipped input, cancellation or recognition failure clears stale context. A late answer cannot overwrite a new course. A quiet onset can survive one 20 ms dip above the calibrated background level. The detector still requires six modulated frames for a soft onset. For similar low-level noise at both edges, the recognizer trims within the detector margins and keeps extra context. Unclear names in recognized Telugu fee questions trigger a request for the course. An explicit correction to Java can offer assistance without a price. No fuzzy name can authorize the Python price.

On the prepared laptop run `apps/api/.venv314-voice/Scripts/python.exe -I -B -X utf8 scripts/day90_probe.py` from the repository root. This requires Node, the existing Day 85 diagnostics and Day 88 synthetic fee probes. It exercises the browser segmenter and local recognition worker. Each of six questions uses two synthetic voices and is replayed clean and with deterministic low-level white noise. The first baseline used the revised segmenter before the padding and recovery changes.

| Condition | Initial correct | Revised correct | Extra recoveries with name alone | Extra recoveries with name plus course |
|---|---:|---:|---:|---:|
| Clean | 7/12 | 9/12 | 1 | 2 |
| Added noise | 0/12 | 6/12 | 2 | 4 |

All nine remaining first-turn misses requested clarification. No Java question returned the fictional Python price. The probe deliberately exits nonzero while first-turn failures remain. The two follow-up columns are separate experiments reusing recordings. Do not add them together or treat them as independent callers. The screen gives examples using “పైథాన్ కోర్సు” and “జావా” based on observed failures. Test on new utterances before generalizing.

The final run measured 1,751 ms for the first worker request and 89 ms median for warm first-turn requests. Timing excludes capture, endpoint detection, synthesis and playback. Minimum sampled available RAM and commit headroom were 7.08 and 5.93 GiB. An earlier run stopped at the memory guard. No thresholds were changed.

### Matched voice comparison

Run `apps/api/.python314/tools/python.exe -I -B scripts/day90_compare.py` with the Day 88 recordings and metrics in place. It verifies the audio hashes and compares 12 Telugu and eight mixed-language prompts per voice at normal speed. One Venkatesh address recognition attempt failed and a recorded retry on the same hash succeeded. The table uses the successful retry. Quiet gaps are median measured internal silences of at least 100 ms across prompts.

| Voice | Telugu edits / 451 | Mixed edits / 342 | Exact key phrases / 20 | Median gaps, Telugu and mixed |
|---|---:|---:|---:|---|
| SYSPIN | 24 | 5 | 16 | 210 and 210 ms |
| Venkatesh | 17 | 13 | 15 | 270 and 220 ms |
| Charvi | 37 | 12 | 16 | 180 and 145 ms |
| Satvik | 13 | 9 | 14 | 150 and 175 ms |

The new offline page rotates four voices across human assistance, reassurance and a mixed-language callback. Muted Edge verified all 12 clips, exclusive playback, rating bounds and in-memory export. Evaluate phrasing, pause comfort and emotion by ear. Lower character error alone cannot determine the preferred voice.

The earlier regional benchmark covers 12 place prompts per voice. Recognition had 3/571 character edits on the female set and 34/571 on the male set. The first place token failed exact matching for Hyderabad on the female set and Visakhapatnam, Vijayawada and Guntur on the male set. These are listening priorities. Synthetic place names cannot establish regional accent or native understanding.

### Regression and release status

Both Python environments passed 8,965 tests each with one existing Starlette warning per environment. Dependencies, disabled switches and isolated PostgreSQL migration, rollback and backup restore checks passed. The test server stopped. All 36 browser logic tests passed, including 200 simulated interruptions in 20 minutes of generated frames. Those frames exercise segmentation only.

The 9/10 naturalness and 95% live interruption goals remain open. Retain the missed Day 88 Python interruption. Verify real-device interruption, physical stop latency, echo, background conversations, disconnects, long sessions, native Andhra and Telangana listening and rights before deployment. Keep all production switches off and all individual ratings and recordings outside Git.
