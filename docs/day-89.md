# Day 89 — Customer conversation continuity

Day 89 starts from the [Day 88 checkpoint](day-88.md) at `1e98906`. Voice acceptance remains open. Day 89 extends the existing opt-in conversation resolver. Production voice and retention workers stay disabled.

## Course and language changes

The resolver accepts additional complete questions about fees, duration and schedules. It can match పైథాన్ and పైథన్ to Python and జావా to Java when the organization supplies the corresponding course. A recognized native catalog entry and a competing alias trigger clarification. A missing course, a partial name or an unsupported correction cannot authorize reuse of a previous course. The customer message stays intact for safety checks. Retrieval uses the selected organization's course and requested attribute.

| Customer turn | Expected behavior |
|---|---|
| పైథాన్ కోర్సు ఫీజు ఎంత అండి? | Look up Python fees in this organization's catalog. |
| జావా తర్వాతి బ్యాచ్ ఎప్పుడండి? | Switch to the Java schedule. |
| कोर्स की फीस कितनी होगी? | Use the latest confirmed course, Java. |
| course fee entha andi? | Continue with the same course when the subject remains clear. |
| ఫీజు ఎంత అండి? with no known course | Ask which course. |

The API continues to require a customer-established subject for history-based retrieval. An assistant statement alone cannot supply it. The Day 88 microphone lab's fixed fictional prices and course-name-only replies remain isolated from the API.

## Customer guidance and clarification

A customer who asks a recognized localized fee, duration or schedule question and receives the standard clarification can supply an exact course name in the next turn. The customer supplies both the attribute and the subject. Tests cover stale, missing and unrelated prompts as well as the next change of attribute.

Reviewed Telugu, Hindi and English turns cover learning goals, cost concerns, installment queries, a request for time, refusal, demo interest, a preferred time and human assistance. Suggestions require a recognized course title and explicit affirmative coverage in the returned course records. Duplicate descriptions for the same title are excluded. Retrieval is bounded, so it cannot prove catalog completeness. The customer must name the course for a course-specific follow-up. Playful examples are prompt guidance for explicit casual openings. There is no live model quality claim.

Demo times are preferences only. The assistant has no authority in this flow to book, transfer, apply discounts, approve financing or take payments. Additional output checks catch common false confirmations. These phrase checks cannot detect every paraphrase.

## Validation on 24 December 2026

Both Python environments passed all 8,955 tests. API took 64.65 s and voice took 51.47 s. Each reported one Starlette TestClient deprecation warning. Both dependency checks and six disabled-switch checks passed. Disposable PostgreSQL migrations, downgrade, upgrade and backup restore succeeded. The server stopped. All 31 JavaScript tests passed. The local regression log is in `tmp/day89-final.log`.

* `tests/test_day89_continuity.py` covers customer wording, exact names, language changes, context boundaries and rollback-only PostgreSQL organization isolation.
* `tests/test_day89_fee_grounding.py` checks course-specific prices against conflicting synthetic records and incorrect mock provider replies.
* `tests/test_day89_guidance.py` checks reviewed replies, real clarification recovery, catalog isolation, unsupported claims and playful opening limits.

## Local listening study

On the prepared laptop, run the following commands separately from the repository root. They use the local Day 85 diagnostics harness and installed models. A rerender replaces the local comparisons. Preserve any pending review set first.

```powershell
& apps/api/.venv314-voice/Scripts/python.exe -I -B -X utf8 scripts/day89_listen.py
& apps/api/.venv314-voice/Scripts/python.exe -I -B -X utf8 scripts/day89_listen.py --check
```

The ignored `tmp/day89/Listen.html` contains six paired Telugu replies with alternating order. They cover course choice, budget, demo, time to think, human assistance and playful conversation. The existing voice runs at 1.00× and 1.06×. No training, added noise, microphone access or uploads. The twelve embedded WAVs matched their hashes. A muted Edge run started every clip, verified exclusive playback and exercised the rating export with in-memory test data.

IndicConformer returned 5 edits in 329 normalized characters at 1.00× and 7 in 329 at 1.06×. Punctuation and spaces were excluded. These are recognition checks. The first synthesis took 6.385 s and subsequent clips took 1.230–5.008 s during concurrent regression testing. These timings do not establish live response latency.

## Open acceptance work

One listener reviewed all six pairs and scored this batch 6/10 against a 9/10 goal. The batch ID and all twelve audio hashes matched. Normal speed was preferred for the budget, time-to-think and playful replies. Faster speech was preferred for course choice. Demo timing sounded the same and both human assistance replies needed work. All four decisive choices were B, so presentation order may have influenced the results. Keep the current speed for comparison. Test a shorter human assistance reply at the same speed first, with randomized playback order. Keep individual review files local.

Continue regional Andhra and Telangana evaluation, mixed-language and other language rate checks, male voice selection, real-device interruption and recovery trials, echo and disconnect tests, physical playback timing and extended sessions. Include the missed Python fee interruption in the baseline. API clarification tests cannot prove live recognition. Production voice and retention workers remain disabled.
