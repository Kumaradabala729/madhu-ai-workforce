# Day 96 · First response and Telugu recognition

The [Day 95 trial](day-95.md) measured 2,715 ms to first playback and
1,273 ms to each later spoken reply. These measurements include endpoint
detection, recognition, routing and browser playback.

## Local setup

The opt-in trial starts the recognition worker and constructs its HTTP client
after consent and Start microphone, before requesting audio. The setup POST
is loopback only. It requires the session token, origin, consent header and
an empty body. It cannot consume a recognition attempt. The client makes
no external request until an actual turn. Setup failure leaves the microphone
off. The client can reuse a connection inside the same worker. It clears
cookies after each request and closes on worker shutdown. The 90-second
idle timeout still applies, so a long pause can cause another cold start.

The numeric export records setup time separately in preparation. Include
this wait when evaluating the experience from pressing Start. The offline
lab keeps its existing synthetic preparation path.

## Reproducible local checks

Run from the repository root in the existing Windows voice lab with the
Day 85 diagnostics installed. Neither check needs credentials or cloud calls.

```powershell
& apps/api/.venv314-voice/Scripts/python.exe -I -B -X utf8 scripts/day96_latency.py
& apps/api/.venv314-voice/Scripts/python.exe -I -B -X utf8 scripts/day96_requests.py
```

Five cold workers per condition routed four simulated replies each. The local
median first turn was 1,033 ms without preparation. With preparation the
median setup was 966 ms and the median first turn was 53 ms. These are
separate medians. The benchmark substitutes the HTTP response, uses synthetic
PCM and excludes microphone, endpoint detection, network and playback.
The live 800 ms response goal remains open.

The written set initially passed 96/100. Four direct fee requests separated
కి from the course. The lab now accepts a space or hyphen before a reviewed
suffix in a complete fee question. The same set then passed 100/100. It covers
30 Python prices, 40 unavailable fees, six stops, six acknowledgments, three
beginner replies, three listening replies, four installment replies and eight
clarifications. This is a routing regression set, not a speech accuracy estimate.
The 37 previously saved recognition outputs still routed correctly in 22 local
and 33 Saaras cases. No audio was sent during replay.

## Regression results

After the Java payment repair, both Python environments passed 9,150 tests
each with one warning per environment. All 55 JavaScript tests passed.
The isolated PostgreSQL migration,
rollback and backup restore checks passed and the test server stopped.
Both dependency checks passed and all six production switches remained off.

## First live follow-up

Local setup took 1,218 ms before microphone capture. Speech end to first
Python fee playback took 1,257 ms, compared with 2,715 ms on Day 95.
The separate setup wait accounts for much of the difference. The four
automatic spoken responses had a median of 874 ms, including two spoken
clarifications. The other two clarifications were visual only.

Seven detected speech turns selected the Python fee, two clarifications,
the unavailable fee, two further clarifications and stop. A manual course
selection after turn 6 started playback 7. The stop command followed detected
speech onset during that playback by 132.5 ms. Exclude manual playback from
recognition and automatic reply timings. There were no incomplete turns.

The listener confirmed that Python succeeded, Java needed a retry, the
payment concern was missed and the stop worked. The export contains no
transcripts, so the exact recognition errors and mapping of extra detections
remain unknown. Keep these live misses in the record.

## Payment follow-up repair

After the reviewed Java unavailable-fee reply, the browser now passes a
one-turn context marker. A complete payment concern can select Kavitha's
existing empathy clip. It gives no price and asks for team confirmation
of installment availability. The reply clears fee context. A bare Java topic
alone still cannot trigger that reply. Reviewed Java follow-ups now also
allow a complete fee question after a conversational prefix.

Both reconstructed written sequences passed, including an unclear name
followed by a full Java retry. The 100 written cases still passed. The saved
recognizer outputs remained at 22/37 and 33/37. After the repair, 167 focused
Python tests passed per environment and all 55 JavaScript tests passed.
The full regression above includes the repair. A local HTTP test with mocked
recognition selected the Python price, Java fee unavailable and payment
concern clips in order, followed by a silent stop. This used no paid requests.

## Live payment retest

The listener reported correct answers. The first three detected turns selected
the Python fee, unavailable Java fee and payment concern on consecutive turns,
with Kavitha throughout and no manual selection. During the payment reply,
a 137 ms detected span triggered a stop command after 81 ms and a spoken
clarification. The fifth turn selected silent stop outside playback. The listener
confirmed saying వద్దు only once, after the clarification. Count this as one
successful stop outside playback. The brief interruption was not a stop request.
Its source is unknown and the playback interruption remains in the results.

Local setup took 1,189 ms. Speech end to first playback took 10,462 ms,
including 9,808 ms in the recognition stage. The export cannot isolate the
network or provider contribution. Java and payment replies started after
1,139 and 1,151 ms respectively. The clarification took 799 ms. All five
turns completed. The payment sequence passed, while latency remains open.

## Stalled requests and brief interruptions

The trial now records elapsed milliseconds to request body completion,
response headers and HTTP completion when available. These measurements
include network and service time. No header values, audio or text are
included. The browser indicates a slow request at 1.5 seconds. A five-second
worker poll limit for a trial turn closes the worker on timeout, ends the
trial and prevents automatic retries. Startup and offline inference retain
their 12-second timeout. The new limit bounds waiting for a worker response,
not entire playback latency. Measure failures alongside latency.

The updated Telugu lab allows an optional review of sound during playback.
An unresolved interruption shorter than 180 ms with all three cues absent
now shows a quiet repeat prompt. The detector still stops playback and
the clarification remains a miss. This experimental threshold comes from
one observation. Test it with new speakers. Recognized words, including
stop, still follow the normal route.

## Remaining evidence

Test unseen speech with consent, including different speakers, noise and
interruptions. Measure local setup, first and later playback, missed attempts,
and physical speaker stop separately. Keep production switches disabled.
The Day 95, first Day 96 and payment retest approvals were one-time trials.
Further paid or microphone cloud testing requires fresh approval.
