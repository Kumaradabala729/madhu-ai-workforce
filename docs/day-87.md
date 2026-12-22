# Day 87 Telugu listening and recognition review

This offline listening study asks whether shorter quiet gaps sound more conversational. It uses the Day 86 synthetic recordings. It does not train or select a voice, change production audio or start a worker.

## Listening

Open `tmp/day87/Listen.html` in the browser. Use the same volume for both versions. Listen for a rushed transition, a click, a missing syllable or a pause that sounds mechanical. Pick A, B, No difference or Both need work. Skip uncertain pairs. Download the choices before closing the tab. Leave reviews, answer keys and recordings outside Git.

For a saved review, run `apps/api/.python314/tools/python.exe -I scripts/day87_score.py "<downloaded JSON path>"` from the project root. The run identifier selects the matching local answer key. The summary separates the voices and keeps skipped pairs and ties separate. Use the results as preferences for these examples only.

## Reproduction on the evaluation laptop

The original synthetic WAVs and their checksum manifest in `tmp/day86` are required. Run `apps/api/.python314/tools/python.exe -I -B scripts/day87_pauses.py` on Windows. The script checks for 2.5 GiB available physical memory and 5 GiB commit headroom before rendering and before each file. It creates a new randomized comparison with its own key and refreshes the local player. The HTML in docs is a template. Older run directories remain available for scoring.

The detector considers complete 10 ms blocks of mono 16 kHz signed 16-bit PCM. A quiet block has absolute peak at most 64. Only internal runs lasting at least 300 ms qualify. The experiment shortens each by up to a quarter in whole blocks, capped at 120 ms, preserving at least 240 ms. A 5 ms crossfade joins the center. The method cannot classify breaths or decide by itself which pauses express meaning.

## Initial run

Of 20 Telugu clips, seven qualified. Four male and three female pairs cover ten edits of 60–120 ms. The other 13 clips stayed out of the study. The player balances which side contains the original within each voice and saves choices locally on download. The original in each pair matched its source byte for byte. The sequence of samples above the quiet threshold stayed identical across each pair. Player logic and scoring were checked with synthetic selections.

## Review outcome

Keep the original Day 86 timing and wording. The listener reported no noticeable difference overall in the pause experiment. There are no individual pause votes to infer from that response. In the separate wording comparison, the original won every pair for both voices across the tea-break joke, delayed callback and human handoff. The shorter replies also changed content, so this does not establish that longer replies are generally better. Individual ratings and exported choices stay local.

The scorer accepts UTF-8 with or without a Windows byte order mark. It rejects mismatched voice labels, duplicate identifiers and invalid answer keys. An overall comment cannot be scored as a set of trials.

## Recognition check

The offline player at `tmp/day87/Voices.html` compares three voices on the same ten Day 86 Telugu scripts. All 30 clips have distinct verified checksums. The extra male voice is a previously evaluated SYSPIN model included as a comparison. No new voice was trained or selected.

The local recognizer compared each transcript with the exact spoken script, including the Telugu rendering of AI. The diagnostic normalizes Unicode to NFC, folds case and removes punctuation and whitespace. Error rate is the sum of character edits divided by the sum of reference code points. It measures agreement with one recognizer and cannot determine human naturalness, district accent, semantic accuracy or customer readiness. Only numeric results and input identifiers were saved by the recognition checks.

| Ten matched Telugu scripts | Edits / reference characters | Error rate |
| --- | ---: | ---: |
| SYSPIN female | 7 / 521 | 1.34% |
| Piper Venkatesh male | 13 / 521 | 2.50% |
| SYSPIN male | 18 / 521 | 3.45% |

The remaining 13 checks covered seven pause edits and six wording changes. On the four Venkatesh pause pairs the total went from 6 to 8 edits over 255 characters. On the three SYSPIN female pause pairs it stayed at 2 over 206. On the three rewritten prompts per voice the original male and female recordings had 5 and 3 edits over 205 characters respectively. The revised versions had 6 and 5 over 133. The scripts differ in length and content. These small comparisons do not predict performance on real calls.

The previously blocked customer-care check also completed. The local `tmp/day85/care/recognition_only.py score` verified 56 original WAVs and 56 matching office mixes, then scored only the 56 clean recordings. The 14-script groups yielded 22/715 edits for Telugu Venkatesh, 17/715 for Telugu SYSPIN female, 28/533 for Hindi SYSPIN female and 29/620 for English SYSPIN female. IndicConformer handled Telugu and Hindi. Faster Whisper handled English. Do not compare rates across languages as voice rankings.

## Candidate review

- [Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts) is the next candidate to evaluate for expression and pacing. The Apache 2.0 card lists Telugu speakers Prakash, Lalitha and Kiran. Access requires accepting conditions and sharing account information. No agreement was accepted. Check memory and owner authorization before attempting an audition.
- [Azure Speech](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=tts) lists Telugu voices Shruti and Mohan. No cloud requests or paid trials were made.
- [IndicF5](https://huggingface.co/ai4bharat/IndicF5) lists MIT and requires gated access and explicit voice permission. Defer custom recordings, conditioning and training until the owner approves the rights and terms.
- [Hima Telugu](https://huggingface.co/Prahaladha/hima-tts-nano-te) advertises code switching. The model card labels the license as other. Leave it out until intended use and voice rights are clear.

For a future audition, hold the original scripts constant across candidates. Repeat the complaint in a calm, empathetic tone and the tea-break joke in a lighter tone. Include names, fees, corrections and a previously unseen code-switching example. Ask listeners from Andhra Pradesh and Telangana separately about clarity and regional fit. No regional provenance was established here. Production voice, LLM and retention switches remain off. Voice quality approval is still open.

## Validation

All 32 focused tests passed. Both API and voice environments passed 8,779 tests each, with one existing Starlette TestClient warning per suite. Dependency checks and the disposable PostgreSQL migration and backup restore checks passed. The test server stopped. All six production flags were disabled.
