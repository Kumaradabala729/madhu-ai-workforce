# Day 85 · Offline speech synthesis evaluation

21 December 2026 · Windows x64, Python 3.14.11 · Started from `b768371`

The [voice brief](day-85-voice-brief.md) prioritizes natural Andhra Telugu. This checkpoint adds a local evaluation option. Neither demo voice has a verified district or regional accent. Native-speaker review and a production provider decision remain open.

## Candidate comparison

| Option | Decision and basis |
| --- | --- |
| SYSPIN VITS, CPU | Evaluate locally using the existing ONNX Runtime, NumPy and PyAV pins. Four single-speaker models, no reference recording, no inference API charge. Compute costs and conversion provenance still matter. |
| [Sarvam Bulbul V4 Flash](https://docs.sarvam.ai/api/api-guides-tutorials/models/bulbul) | A possible hosted comparison. Telugu is supported. [Pay-as-you-go pricing](https://www.sarvam.ai/api-pricing) was ₹2 per 1,000 characters at review. No text was sent to a vendor. Cost, privacy and voice selection require approval. |
| [MMS Telugu](https://huggingface.co/facebook/mms-tts-tel) | Excluded from this commercial product evaluation because the card lists CC BY-NC 4.0. |

## Provenance

SYSPIN project, SPIRE Lab, Indian Institute of Science, Bengaluru. The four source cards list MIT. The [bolo conversion project](https://github.com/cb-Sigma/bolo) attributes the training corpus under CC BY 4.0 and describes the ONNX conversions as unchanged weights. That statement comes from the converter. We did not independently reproduce training or re-export the original checkpoints. Preserve the license and attribution files and review distribution rights before packaging.

| Internal voice ID | Source model | Pinned ONNX conversion | Local directory |
| --- | --- | --- | --- |
| syspin-te-female | [Telugu](https://huggingface.co/SYSPIN/vits_Telugu_Female) | [24682cdc](https://huggingface.co/codebucketsolutions/bolo-syspin-telugu-female/tree/24682cdcc245b8930f177cc57108baca7103e0fb) | telugu-female |
| syspin-te-male | [Telugu](https://huggingface.co/SYSPIN/vits_Telugu_Male) | [6650e4cb](https://huggingface.co/codebucketsolutions/bolo-syspin-telugu-male/tree/6650e4cb5e553e80af13e5b079ffaf86c30ac19b) | telugu-male |
| syspin-hi-female | [Hindi](https://huggingface.co/SYSPIN/vits_Hindi_Female) | [c48b729d](https://huggingface.co/codebucketsolutions/bolo-syspin-hindi-female/tree/c48b729dfae118ebce7086d9695918edd02f8fa0) | hindi-female |
| syspin-en-female | [English](https://huggingface.co/SYSPIN/vits_English_Female) | [6718ed2e](https://huggingface.co/codebucketsolutions/bolo-syspin-english-female/tree/6718ed2eb53b763b0a30d76a6895f15770c36928) | english-female |

Local files live under `tmp/day85/models/<directory>/`. Each folder contains `model.onnx`, `tokens.txt`, `voice.json`, `LICENSE`, `ATTRIBUTION` and the model card. Compare model SHA-256 with the upstream LFS digest and the smaller files with their upstream Git blob IDs. The adapter checks both size and SHA-256 of the two runtime inputs against its pinned manifest and passes the checked bytes to ONNX Runtime. Model files and audio stay outside Git.

## Execution boundary

Use the Day 84 voice environment, a private copy of settings and the existing explicit factory builder. No routes, migrations, worker launches, configuration defaults or dependency changes are needed. Global voice, STT, TTS, customer voice HTTP, retention and LLM switches stay off. Check at least 2.5 GiB available physical memory and 5 GiB commit headroom before native testing. Require at least 1.5 GiB and 5 GiB respectively between combined cases.

The factory call is `create_tts_provider(isolated_settings, builder=build_syspin_provider)`. Import the builder from `app.services.voice_providers.syspin_provider`. Set only voice and TTS to true on the isolated copy. Send a validated `TTSRequest` with the language explicitly set. The evaluation maps each language to its female voice by default. The second Telugu voice is available by its exact ID. These mappings are provisional.

For a repeatable Windows smoke test, put the pinned files in the directories above, set `PYTHONPATH` to the absolute path of `apps/api`, and run this snippet with the voice environment interpreter from the repository root. It does not save output or start the API.

```python
import ctypes
import struct
from app.core.config import Settings, settings
from app.schemas.voice import TTSRequest
from app.services.voice_providers import create_tts_provider
from app.services.voice_providers.syspin_provider import build_syspin_provider

flags = ("voice_enabled", "voice_stt_enabled", "voice_tts_enabled",
         "customer_voice_api_enabled", "customer_retention_worker_enabled", "llm_enabled")
if any(getattr(settings, flag) is not False for flag in flags):
    raise SystemExit("Requires disabled global features")
copy = Settings.model_validate(dict(settings.model_dump(), voice_enabled=True,
                                    voice_tts_enabled=True))
provider = create_tts_provider(copy, builder=build_syspin_provider)
status = ctypes.create_string_buffer(64)
status[0] = 64
if not ctypes.windll.kernel32.GlobalMemoryStatusEx(status):
    raise SystemExit("Cannot verify memory")
memory = struct.unpack("II7Q", status)
if memory[3] < 2.5 * 2**30 or memory[5] < 5 * 2**30:
    raise SystemExit("Insufficient headroom")
result = provider.synthesize(TTSRequest(text="నమస్కారమండి.", language="te"))
print(result.voice, result.audio_metadata.duration_seconds, result.processing_seconds)
```

The adapter loads one voice at a time, shares the process voice lock and checks the parent deadline around inference. Deadlines are cooperative. A running native call cannot be forcibly interrupted. Input is bounded by the lower of the text setting and 240 characters. Use the requested language's script and spell out numbers and amounts. Mixed scripts, unsupported symbols, mismatched voices and sample rates are rejected. The adapter does not guess how to pronounce a number or silently remove unsupported letters. It validates float samples, resamples from 22,050 Hz and checks the resulting PCM16 WAV and metadata.

## Original laptop results

The focused provider and factory run passed 489 tests in each environment. Both full runs with disposable PostgreSQL passed 8,589 tests each, including 34 new tests. There were no failures or skips and one warning per run. Migration, rollback, re-upgrade and restoring a synthetic backup row succeeded. The disposable cluster was stopped and removed.

All 12 synthetic clips produced nonempty 16 kHz mono PCM16 audio. Both Telugu voices read the same five prompts covering a greeting, conversational reassurance, fees, a Vijayawada appointment and course names. Hindi and English each had one smoke test. These are separate from the automated regression count.

| Voice | First request | Subsequent requests | Audio length per clip |
| --- | ---: | ---: | ---: |
| Telugu female | 8.382 s | 3.835–5.021 s | 3.518–6.130 s |
| Telugu male | 6.928 s | 2.937–4.172 s | 3.460–5.840 s |
| Hindi female | 5.639 s | Unmeasured | 4.574 s |
| English female | 5.370 s | Unmeasured | 4.400 s |

These are full-file times on the local CPU. They include model loading on a voice change. They are too slow for comfortable live turns without additional work. The local listening page at `tmp/day85/MADHU-voice-test.html` offers the original and a 300–3,400 Hz filtered, 8 kHz simulation. All 24 embedded streams were decoded and checked for complete PCM frames. A headless Edge run exercised clip selection and rating persistence while switching modes. The simulated channel does not measure carrier effects. Score the voices before revealing labels. Record the rating export with the order for each session because labels can change after refresh.

## Migration results on the 16 GB laptop

The API and voice environments matched all 48 and 65 pinned versions respectively. Each passed pip check, 489 focused tests and 8,589 full tests with disposable PostgreSQL 17.11. Each full run reported one Starlette TestClient deprecation. The migration, downgrade, re-upgrade and synthetic backup restore passed again. The web app passed lint and its production build. All six production switches remained off.

The first attempts stopped when available commit fell below 5 GiB. A separate run released the model between requests and passed all 12 audio checks. Telugu synthesis took 3.108 to 5.548 seconds per complete clip with model reload.

On 22 December the unchanged 12-clip check also passed with the session retained. The 36 additional Telugu requests passed audio validation. Complete-file latency on that batch had a median of 2.502 seconds and a nearest-rank p95 of 3.209 seconds. These figures include model changes. They do not measure time to first audible speech or interruption latency. Keep the existing memory thresholds for each new run.

### Telugu intelligibility diagnostic

The local IndicConformer recognizer processed all three sets of clean Telugu clips, releasing the recognizer between requests. These are character edits against the same five prompts after NFC normalization and removal of whitespace and punctuation. Each voice had 272 reference code points per set.

| Synthetic take | Female | Male |
| --- | ---: | ---: |
| Original laptop | 0 / 272 (0%) | 8 / 272 (2.94%) |
| Second laptop, model reload | 21 / 272 (7.72%) | 5 / 272 (1.84%) |
| Second laptop, session retained | 10 / 272 (3.68%) | 4 / 272 (1.47%) |

The ordering reversed between takes. The course-name prompt accounted for 20 of the 21 female-voice edits in the reload set. The first two male takes had three edits each on the fee example. Recognition errors can contribute to the counts. Have listeners repeat the course names, amount and instalments before showing them the text. No regional or quality ranking follows from this small diagnostic.

### Customer-care evaluation

The separate offline audition covers 14 fictional situations in each of Telugu, Hindi and English. A second Telugu voice adds 14 comparisons. All 56 clean files match their source hashes and all 56 office mixes match the clean frame counts. The extra Telugu voice is [Piper Venkatesh](https://huggingface.co/rhasspy/piper-voices/tree/97f2183611472245675bc257b5849a85ad0e853e/te/te_IN/venkatesh/medium). Its district accent is unverified. No production provider was selected. Humor is limited to opt-in scripted examples. The existing production defaults remain disabled.

### Final regression check

The API and voice environments each passed 489 focused tests and 8,589 full tests, including the PostgreSQL cases. Both dependency checks passed. Both full runs reported one Starlette TestClient deprecation warning. The disposable server stopped after the tests. All six production switches remained off.

### Remaining validation and deferred work

- The owner deferred voice training. Keep consent, commercial training rights, model choice and any paid commitment subject to review. The naturalness target remains above 4.5 out of 5.
- Resume customer-care recognition independently of training when sufficient memory is available. Keep scores separate from listening approval.
- Recheck short Hindi replies and English timestamps on permitted human recordings. Preserve the timestamp tolerance and rejection of invalid outputs.
- Collect blinded feedback from native speakers in Andhra Pradesh and Telangana. The offline listening exercise includes five voice pairs and ten timing pairs. Timing variants add 160 ms of silence to a quiet interval in the same take. Compare the original and simulated phone channels separately.
- Evaluate real calls, interruptions, latency, mixed-language understanding and pronunciation. The current adapter requires single-script input. Obtain owner approval before selecting a voice or changing the production design.

Only source, tests and documentation belong in this checkpoint. Models, audio, local evaluation tools and individual ratings stay outside Git. The Day 85 development checkpoint is complete. Voice quality approval and production release remain pending.
