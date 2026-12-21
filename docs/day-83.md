# Day 83 · Customer voice and security checkpoint

21 December 2026 · Windows x64 · Steps 13N.39A–D

This checkpoint keeps production voice, STT, TTS, customer voice HTTP, retention and the LLM disabled. It includes the local multilingual speech and customer lifecycle work since `4fcaba5`. It does not authorize deployment, paid services or migration of a customer database.

## Validation results

| Run | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: |
| Python 3.9.7 with test-only NumPy | 8,538 | 0 | 0 |
| Python 3.11.3 with voice dependencies | 8,538 | 0 | 0 |
| PostgreSQL subset in each runtime | 211 | 0 | 0 |
| Local audit checker in each runtime | 7 | 0 | 0 |

The PostgreSQL subset is included in each full suite. Both installed environments passed pip check. Baseline emitted seven asyncio deprecation warnings. The full suites used the existing dependency environments, separate from the resolution proposal below.

On an isolated PostgreSQL 17.11 cluster, a fresh upgrade reached the sole head. A second database went from revision `2b5504a7ec5a` to `b62e4f8c1a39`, back to the previous revision, then up to head again. The runner verified database identity and revision, ran the suites sequentially with `MADHU_RUN_DB_TESTS=1` and removed its disposable cluster. No existing database was migrated.

The native routing and business rerun was deferred. Free physical RAM was 2.05 GiB at the preflight, below the 2.5 GiB threshold. Require at least 5 GiB of commit headroom as well. The next milestone still needs the native 10-case routing matrix, business accuracy review, model license verification, concurrency checks and a tested dependency migration. No release clearance is implied.

## 13N.39A · Reconciliation and corrections

The saved pip-audit inventories matched both installed package lists and the applicable requirement pins, plus pip and setuptools. Grouping shared advisory identifiers per package and environment yielded the following counts.

| Runtime | Packages | Raw findings | Distinct findings | Packages affected |
| --- | ---: | ---: | ---: | ---: |
| Baseline 3.9.7 | 53 | 44 | 27 | 11 |
| Voice 3.11.3 | 70 | 36 | 23 | 10 |

All 23 voice findings also occur on baseline. Four more affect baseline pip. All 27 remain open in the existing environments. Local evidence, including the alias and affected-version matrix, stays in the ignored `tmp/security-audit/13N.39A` directory.

- Admission and cleanup now share the two permitted quota scope pairs. Cleanup accepts both confirmation scopes, rejects unknown scopes and preserves expiration, bounds, row locking and caller-owned transactions. PostgreSQL tests cover mixed batches, remaining active rows, rollback, invalid scope rejection and quota isolation.
- The database fixtures require the exact new revision `b62e4f8c1a39`. The new composite foreign key rejects an independent change of conversation tenant. A separate regression still checks list and detail filtering of a legacy inconsistency using a transaction-local copy of synthetic rows.
- The original 19 baseline failures occurred during PCM conversion before the fake recognizer ran. A hash-pinned test overlay supplies NumPy only to the Python 3.9 test process. The invalid-model test now also asserts that the loader ran. Neither installed environment was modified.

## 13N.39B · Constraints and target

Python 3.9 is past end of life. The 3.11 series is in security support until October 2027, and the installed 3.11.3 patch is old. See the [Python support table](https://devguide.python.org/versions/) and [Windows releases](https://www.python.org/downloads/windows/).

The current FastAPI 0.128.8 requires Starlette >=0.40 and <1.0. Its five reported Starlette fixes are all outside that constraint. Upgrade these components together. Starlette 0.49.3 requires AnyIO >=3.6.2 and <5. HTTPX 0.28.1 also uses AnyIO and certifi. Exercise TestClient, validation errors, upload cancellation, pre-auth limits and worker capacity after any upgrade.

AV 18.1.1, NumPy 2.4.6, ONNX Runtime 1.32.0 and filelock 4.5.3 require Python >=3.11. Faster Whisper requires CTranslate2 <5 and ONNX Runtime <2. The Sherpa packages must stay paired at 2.0.4. Preserve the current environments while testing supported Windows builds.

All 68 proposed packages have compatible Windows x64 or universal wheel tags for standard CPython 3.13. The same check for 3.14 found one gap, greenlet 3.1.1. Evaluate a supported patched interpreter and compatible greenlet in isolation before selecting a release runtime. Tag checks do not exercise the Python ABI, resolver markers or native inference.

## 13N.39C · Isolated resolution proposal

Both wheel-only dry runs resolved using an empty CPython 3.11.3 Windows x64 virtual environment. The API proposal selected 51 distributions and the voice proposal selected 68. These are assessment results. Current source still imports python-jose and cannot switch to the proposed environment without a code change.

| Area | Proposed versions or action |
| --- | --- |
| HTTP framework | [FastAPI 0.168.3](https://pypi.org/project/fastapi/0.168.3/), [Starlette 1.11.2](https://pypi.org/project/starlette/1.11.2/), AnyIO 4.16.0, opentelemetry-api 1.46.2 |
| Validation and client | Retain Pydantic 2.13.5, pydantic-core 2.46.5, pydantic-settings 2.11.0 and HTTPX 0.28.1 |
| Configuration and network | python-dotenv 1.2.4, certifi 2026.11.20, dnspython 2.9.2 |
| Tests and tooling | pytest 9.2.0, pip 26.3.1, setuptools 84.2.1 |
| Authentication | Evaluate [PyJWT 2.15.1](https://pypi.org/project/PyJWT/2.15.1/) with existing cryptography 50.0.2. The dry run omitted python-jose, ecdsa, rsa and pyasn1. If still needed, evaluate pyasn1 0.6.5 separately. |

For each selected wheel the resolver URL, filename and SHA-256 metadata matched a non-yanked PyPI release file. The PyJWT wheel itself was also downloaded and hashed. No source builds were used. Review redistribution terms including psycopg and psycopg-binary LGPL-3.0-only, bundled media libraries and model licenses before shipping. Local metadata in `tmp/day83` is excluded from Git. A new audit of the installed candidate is still required.

## 13N.39D · JWT migration plan

1. Keep `app/core/security.py` as the boundary. Login in `app/api/auth.py` issues bearer tokens. Verification feeds user lookup, role checks and tenant authorization. Password hashing stays with pwdlib and invitation/onboarding flows. Customer session credentials use the independent opaque-token path.
2. [python-jose](https://github.com/advisories/GHSA-3qf3-8w2g-rqmx) and [ecdsa](https://github.com/advisories/GHSA-wj6h-64fc-37mp) have no listed patch in this assessment. The latter, rsa and pyasn1 are dependencies of python-jose. Remove packages only after reviewing the final graph and updating all imports, including tests.
3. Use an explicit HS256-only allowlist and a symmetric secret. Require sub and exp, strict canonical nonzero UUIDs, integer expiry, a bounded input and sanitized authentication failures. Preserve the 60-minute default and 1–1440 minute issuance range. Keep current claim expectations for existing tokens. See the [PyJWT API](https://pyjwt.readthedocs.io/en/stable/api.html).
4. An isolated synthetic-key probe validated tokens in both directions. Current verification and a proposed wrapper each rejected 15 invalid inputs. Re-run authentication hardening and customer session tests including wrong algorithm, expired and tampered tokens, deleted users, cross-tenant access and non-admin denial after integration. Do not retry failed verification with a fallback algorithm.
5. Deploy only after approval, full regressions, a fresh audit and native checks. Keep the previous artifact, environment, signing configuration and a tested database backup. Roll back the application independently of schema changes. The confirmation-scope downgrade deletes those counters. Plan key rotation separately, with bounded overlap for existing sessions or immediate invalidation if compromise is suspected.

## Reproducing the baseline test setup

Run from the repository root in a fresh PowerShell process. The test wheel is pinned for CPython 3.9 on Windows x64. The normal 3.11 environment must use its own NumPy. Keep database tests off unless the connection has been explicitly directed to an isolated local cluster containing a migrated `madhu_action_test` database.

```powershell
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
$api = (Resolve-Path apps/api).Path
$testDeps = Join-Path $PWD "tmp/day83/py39-tests"
if (-not (Test-Path -LiteralPath $testDeps)) {
    & "$api/.venv311/Scripts/python.exe" -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: --no-deps --require-hashes --python-version 3.9 --abi cp39 --platform win_amd64 --target $testDeps -r apps/api/requirements-test-py39-windows.txt
    if ($LASTEXITCODE -ne 0) { throw "Test dependency installation failed" }
}
$env:PYTHONPATH = "$testDeps;$api"
& "$api/.venv/Scripts/python.exe" -m pytest -q -p no:cacheprovider tests
if ($LASTEXITCODE -ne 0) { throw "Baseline regression failed" }
$env:PYTHONPATH = $api
& "$api/.venv311/Scripts/python.exe" -m pytest -q -p no:cacheprovider tests
if ($LASTEXITCODE -ne 0) { throw "Voice regression failed" }
```
