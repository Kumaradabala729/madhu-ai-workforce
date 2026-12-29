# Day 91 — Telugu listening controls and fee clarification

The Day 90 four-voice comparison averaged 4.83/10 across 12 individual scores from one listener. The two lowest ratings were both in the final position of their groups and came from different voices. One recording measured −22.9 dBFS RMS, the other −15.6. The pattern does not establish a cause. Both original clips reached the end in a muted Edge check. Device playback during the original review remains unknown.

## Controlled repeat

Run `apps/api/.python314/tools/python.exe -I -B scripts/day91_replay.py` from the repository root on the prepared laptop. The script requires the reviewed Day 90 comparison in the ignored local workspace. It checks the source manifest and twelve clip hashes, then reuses the eight staff assistance and reassurance clips. Every recording moves to a different position within its group. The two formerly last recordings move to different positions from each other.

Only constant gain changes. All eight files measured within 0.01 dB of −24 dBFS whole-file RMS with peak amplitudes below 90% of full scale. RMS matching cannot guarantee equal perceived loudness. Speech speed, timing and model stay unchanged. The local rating form separates playback faults from 1–10 quality ratings. Keep faults in the technical failure count and exclude them from voice score averages. Do not pool this repeat as a second independent listener.

The browser check verified exclusive playback, all eight end events, required fields and an in-memory export containing seven numeric scores and one technical fault. No test ratings were submitted as listener feedback.

## Matched listener results

The single listener returned eight scores and no playback faults. All eight embedded clips reproduced exactly from their Day 90 source and gain setting. The original eight averaged 4.75/10. The repeat averaged 5.625/10. The two lowest-rated clips improved on repeat, while the other six declined on average. The two factors changed together, and this repeat provides no evidence of a model improvement. Mixed-language clips were outside this repeat. No voice met the 9/10 target.

## Recovery lab

After an unresolved Telugu fee question, the listener can speak or manually select a synthetic Python or Java example. The prompt also offers cancellation. The original turn stays classified as a clarification. Manual playback has separate timing and must never count as a successful recognition. New speech, a new introduction, cancellation, session closure and playback failure invalidate the selection. Playback failure clears stale course context.

All 39 JavaScript tests passed. The live recognizer and production services are unchanged. The [Day 90](day-90.md) nine first-turn misses, live interruption target, device and regional tests, and human quality approval remain open. No model training or production activation took place.

## Synthetic replies after the fee prompt

Run `scripts/day91_recovery.py` with the local voice interpreter from the repository root. Use the jobs `syspin`, `venkatesh`, `prompt` and `evaluate` separately, in that order. The local Day 85 harness and Day 88 models are required. Reuse verified recordings between runs. The evaluation deliberately returns a failing status if any route is unresolved.

The recognizer returned both course names correctly on the draft spoken prompt. Replaying the entire prompt as input triggered clarification on all four synthetic echo probes. This does not test room echo or actual customer behavior. The lab keeps the existing spoken question and shows two new text examples only after a Telugu fee clarification.

Two synthetic voices, each clean and with deterministic noise, produced 52 cases. Of 40 named-course attempts, 8/16 Python and 9/24 Java replies reached their expected fixture. All other named attempts asked for clarification. No Java, ambiguous or echo case selected a Python price. Four stop replies stopped, and four ambiguous replies prompted clarification.

The examples “పైథాన్ కోర్సు అండి” and “జావా ఫీజు ఎంత?” each worked in 4/4 attempts. They were selected using these results. Validate them on new speakers and keep all misses in the denominator. Record the original interruption outcome independently of subsequent spoken or manual recovery.
