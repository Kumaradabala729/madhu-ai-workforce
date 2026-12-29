# Day 97 · Telugu voice consistency

The Kavitha development lab checks each original WAV against its SHA-256
before applying a constant gain in memory. A 24 kHz mono, 16-bit clip must
contain between one sample and 30 seconds. Reject truncated and silent inputs.
Never amplify a quiet clip. Limit the target to −19 dBFS whole-clip RMS and
a peak of 29,000 PCM units. Preserve sample count, timing and pauses.
The original seven clips ranged from −16.2 to −14.3 dBFS. The eight current
clips measured within 0.01 dB of −19 dBFS. RMS alone cannot establish perceived
loudness, naturalness or regional authenticity.

Run `scripts/day97_review.py` in the isolated voice environment to create a
private Listen.html and blind key in tmp/voice-study. The panel reuses twelve
previously generated Kavitha and Srinath clips. Each voice comes first in three
pairs. All twelve embedded WAVs matched the local key and measured within
0.01 dB of the target. The evaluation has no microphone or remote upload.

Review introductions, the fictional ₹8,000 fee, payment concerns, Telugu
with English terms, a fictional name and date, and a customer-led joke.
Check whether Sandhya, June 15 and 4:30 PM remain clear. Rate naturalness,
pronunciation, expression, pauses and comfort. Report factual errors
separately. The samples are repeated material, so reserve new scripts and
independent listeners for the final evaluation.

Recruit consenting native listeners across coastal Andhra, Rayalaseema and
Telangana as listed in [Day 88](day-88.md). No regional voice has received
production approval. A change in level does not train a model or demonstrate
an accent improvement. Keep recordings, identity information, private keys
and individual scores outside Git.
