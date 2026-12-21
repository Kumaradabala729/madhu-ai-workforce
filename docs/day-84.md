# Day 84 · Windows runtime and security remediation

21 December 2026 · Windows x64 · Starting revision `30ac9af` · Local validation complete

The Day 84 checkpoint covers the runtime migration, security regressions, disposable database checks and offline speech evaluation. Production voice and model redistribution remain on hold. The main quality limitations are short Hindi acknowledgments, mixed-language course names and English timestamps on very short utterances.

## Runtime results

The approved target is standard CPython 3.14.11 on Windows x64. The local installation uses the [Python NuGet package](https://www.nuget.org/packages/python/3.14.11) under `apps/api/.python314`. Both python.exe and python314.dll passed Windows Authenticode verification for the Python Software Foundation. The two environments are independent of the temporary candidate directory. No system installation, application deployment, live migration or credential rotation took place.

| Check | API | Voice |
| --- | ---: | ---: |
| Installed distributions | 48 | 65 |
| Strict pip-audit 2.10.1 findings | 0 | 0 |
| Audit skips | 0 | 0 |
| pip check | Passed | Passed |
| Full pytest run with PostgreSQL | 8,555 passed in 81.80 s | 8,555 passed in 93.67 s |
| Archived Day 83 audit checks | 7 passed | 7 passed |
| Failed or skipped tests | 0 | 0 |
| Warnings | 1 | 1 |

Both runs reported the Starlette TestClient deprecation for HTTPX. No warnings were suppressed. The API suite used the same verified NumPy wheel as voice via a test-only directory for PCM preparation. TestClient uses local loopback. Model downloads were disabled.

The installed inventories matched the tested requirement pins. Each of the 65 distinct wheels matched its published PyPI filename, version, platform tags and SHA-256. Strict audits used complete inventories from `pip list --format=freeze`, including pip. The 27 prior advisories account for 50 environment-specific entries. The original Day 83 environments remain unchanged and retain their previous risk. The Python package audit does not cover model behavior, bundled native libraries or the operating system.

| Previously affected package | Day 83 | Day 84 |
| --- | --- | --- |
| AnyIO | 4.12.1 | 4.16.0 |
| certifi | 2026.7.22 | 2026.11.20 |
| dnspython | 2.7.0 | 2.9.2 |
| pip | 26.0.1 on API | 26.3.1 on both |
| pytest | 8.4.2 | 9.2.0 |
| python-dotenv | 1.2.1 | 1.2.4 |
| Starlette | 0.49.3 | 1.11.2 |
| ecdsa, pyasn1, python-jose | 0.19.2, 0.6.4, 3.5.0 | Absent |
| setuptools | 57.4.0 or 65.5.0 | Absent |

## Authentication and database

The API replaces python-jose with [PyJWT 2.15.1](https://pypi.org/project/PyJWT/2.15.1/). It fixes the algorithm to HS256, requires at least 32 bytes of key material, requires the subject and expiry, and retains canonical UUID, time, role and tenant checks. A synthetic-key probe exercised both directions between the previous and migrated application implementations. Existing customer credentials remain separate. Never log credentials or reuse the synthetic key.

PostgreSQL 17.11 ran in a temporary loopback-only cluster with generated credentials. A fresh upgrade reached `b62e4f8c1a39`. A second database upgraded from `2b5504a7ec5a`, downgraded and upgraded again. A custom-format dump restored into a third database with the correct revision and a synthetic organization row. The organization insert supplied its UUID explicitly. Historical migration `429883b572a9` has an empty upgrade, so a raw insert cannot rely on the server default advertised by the ORM. The temporary cluster was stopped and removed.

Six new PostgreSQL cases cover concurrent reservations for one idempotency key, conflicts and expired-lease recovery, rollback of an assistant message with its operation, authorized replay and revocation, single-use confirmation and decline races, and the two independent quotas. They also passed on both unchanged Day 83 environments. Two additional cases on the migrated environments check that retention skips locked sessions and counters, rechecks eligibility after the lock is released, respects the grace period and preserves a session with an active operation. They use a unique schema per test with copies of the migrated cleanup tables. The PostgreSQL opt-in should only be used with a dedicated migrated test database.

## Offline speech validation

All 16 distinct local WAV fixtures used by the routing, business and timestamp checks contained complete mono 16 kHz PCM16 frames. The runs used local models, isolated configuration copies and a single request at a time. The memory checks require 2.5 GiB of physical RAM and 5 GiB of commit headroom before launch, then 1.5 GiB and 5 GiB between combined cases.

All ten routing cases returned the expected result. Automatic Telugu and Hindi, trusted short English, Telugu and Hindi context, explicit override and a long switch to Telugu were accepted. Automatic English and short audio without context required review. Silence produced a no-speech rejection. A separate three-second sample of seeded low-amplitude noise also produced a no-speech rejection.

The English service returned the correct text for yes, no and okay in both explicit and conversation modes (6/6). A long timestamp request returned two ordered segments inside the recording. On all three short timestamp requests the service rejected invalid output. Direct decoder comparison confirmed that all three end times overshot the audio by more than the 0.1 s tolerance. Text-only decoding matched the same three words without timing violations. The tolerance remains unchanged. Short timestamp output is unreliable and must not be inferred from the text-only results.

The 13-case business run accepted all 13 requests with no memory blocks. Mean latency was 2.486 s. The first request took 4.575 s, the other twelve averaged 2.312 s and the repeated English fixture took 3.320 s with identical text. The lowest post-request RAM reading was 2.167 GiB. These are local single-request measurements.

Six of seven short answers matched their intended responses. Hindi “okay” was incorrect. On this seven-answer subset only, comparison with one spelling per target gave one word edit across eight reference words (12.5%) and two character edits across 27 non-space reference code points (7.4%). These comparisons ignored surrounding punctuation and case. They do not estimate error rates for arbitrary speech.

The four mixed-language and business results contained a course term in four cases and a fee term in three. The keyword check detected neither Data Analytics nor Python in the selected spellings and found no decimal digits. Full reference transcripts and verified numeric targets were unavailable. These presence checks cannot establish entity or numeral accuracy. Keep semantic errors visible in the release assessment. Do not substitute fixture-specific corrections.

## Model provenance and distribution review

The local Telugu and Hindi INT8 files matched the upstream SHA-256 values at [the pinned conversion revision](https://huggingface.co/parismitaglobalsolutions/indicconformer-sherpa-onnx/tree/9721eb71eea141fae0982cfcdb9dd2e3d4953c4a). The shared vocabulary matched its upstream Git blob ID. The four [Whisper base files](https://huggingface.co/Systran/faster-whisper-base/tree/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66) matched the respective LFS digest or Git blob ID. The installed Silero VAD bytes matched the hash-verified Faster Whisper wheel.

- The [conversion repository](https://huggingface.co/parismitaglobalsolutions/indicconformer-sherpa-onnx) lists Apache-2.0 in its metadata and explicitly attributes the exported IndicConformer weights to AI4Bharat under MIT. The [Telugu](https://huggingface.co/ai4bharat/indicconformer_stt_te_hybrid_ctc_rnnt_large) and [Hindi](https://huggingface.co/ai4bharat/indicconformer_stt_hi_hybrid_ctc_rnnt_large) source cards list MIT and require acceptance for direct access. No terms were accepted on the owner's behalf. File matching does not verify the full training history or establish a right to redistribute.
- [Whisper base](https://huggingface.co/Systran/faster-whisper-base) and [Silero VAD](https://github.com/snakers4/silero-vad/blob/master/LICENSE) list MIT. Preserve applicable notices. [Psycopg](https://github.com/psycopg/psycopg/blob/master/LICENSE.txt) reports LGPL-3.0-only and the local FFmpeg avutil binary reports LGPL version 3 or later. Before shipping any binaries, inventory the actual build options, notices, source availability and relinking arrangements against the [FFmpeg guidance](https://www.ffmpeg.org/legal.html) and applicable component terms. This source checkpoint excludes binaries, weights and private recordings. Redistribution remains on hold.
- Installed wheel metadata identifies MIT for CTranslate2, Faster Whisper and ONNX Runtime, Apache for the Sherpa pair, BSD-3-Clause for PyAV and multiple notices for NumPy. Wheel metadata alone does not cover every bundled component.
- Keep production voice, STT, TTS, customer voice HTTP, retention and LLM disabled. Both environments reported all six flags off. No TTS work was started.

## Reproducing the Windows environments

Start in a fresh checkout with an authenticated CPython 3.14.11 x64 installation and a current bootstrap pip that supports `--python`. Run from the repository root. Use empty destinations. The commands below assume the project-local Python package layout. The two worker launchers use the API environment. Installation does not start either worker.

```powershell
$root = (Resolve-Path apps/api).Path
$python = "$root/.python314/tools/python.exe"
$api = "$root/.venv314/Scripts/python.exe"
$voice = "$root/.venv314-voice/Scripts/python.exe"
& $python -I -m venv --without-pip "$root/.venv314" "$root/.venv314-voice"
if ($LASTEXITCODE) { throw "Environment creation failed" }
foreach ($target in $api, $voice) {
    $pins = @("-r", "$root/requirements-baseline.txt")
    if ($target -eq $voice) { $pins += @("-r", "$root/requirements-voice.txt") }
    python -I -m pip --isolated --python $target install --only-binary=:all: --require-hashes @pins
    if ($LASTEXITCODE) { throw "Installation failed" }
    & $target -I -m pip check
    if ($LASTEXITCODE) { throw "Dependency check failed" }
}
& $api -I -m pip install --only-binary=:all: --require-hashes --target "$root/.venv314/test-deps" -r "$root/requirements-test-pcm.txt"
if ($LASTEXITCODE) { throw "Test dependency installation failed" }
```

Local validation added `--no-index --find-links tmp/day84/wheels` to use verified cached wheels. For tests, set `PYTHONUTF8=1`, `HF_HUB_OFFLINE=1` and use `$root` as the Python path. Prepend `$root/.venv314/test-deps;` to that path only for the API suite. Run each interpreter with `-m pytest -q -p no:cacheprovider tests`. Set `MADHU_RUN_DB_TESTS=1` only after pointing `DATABASE_URL` at the maintenance database on a disposable loopback PostgreSQL instance with a separate, migrated `madhu_action_test` database.

Local audit results, wheel provenance and test runners live under ignored `tmp/day84/`. For rollback, pair commit `30ac9af` with the preserved Day 83 environments and signing configuration. No schema changes were introduced by this migration. Do not downgrade a live database as part of this rollback.
