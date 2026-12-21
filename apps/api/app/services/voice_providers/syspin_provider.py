"""Explicit, offline-only SYSPIN VITS evaluation. No downloads or fallback voices."""

import hashlib
import io
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from app.core.config import BASE_DIR, Settings
from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceError,
    VoiceProviderError,
    VoiceRequestError,
    VoiceResourceBusyError,
    VoiceResponseError,
    sanitize_voice_error,
)
from app.schemas.voice import TTSRequest, TTSResponse
from app.services.audio_validation import validate_wav_audio
from app.services.voice_deadline_context import voice_deadline_context
from app.services.voice_providers.factory import _require_voice_feature, _resolve_configuration
from app.services.voice_providers.tts_base import BaseTTSProvider
from app.services.voice_runtime import voice_runtime


@dataclass(frozen=True)
class _Voice:
    language: str
    folder: str
    model_size: int
    model_hash: str
    tokens_size: int
    tokens_hash: str


_MODELS = BASE_DIR / "tmp" / "day85" / "models"
_VOICES = {
    "syspin-te-female": _Voice(
        "te", "telugu-female", 114221140,
        "0ceb91c9f4628ba8766ba0b4e23eb63b238449f25c767f501351d0af708bea48",
        832, "05f3a237c7b2710bfb51fff70cc4281e0e5edc30a97dda34516a1655405c19fc",
    ),
    "syspin-te-male": _Voice(
        "te", "telugu-male", 114206547,
        "022ffde2ceb933aa61230ab0bbeff9b23d0b91bc2493f483eed1fc14604338ed",
        676, "d451ccb72770d6bf15094a27a5eeee566799fb1ac8162663875d1286026c0c0e",
    ),
    "syspin-hi-female": _Voice(
        "hi", "hindi-female", 114215762,
        "209fbf17ea844858ac6433c5dc5dbc0c6d58f6c34100083b8f80e0ec13d2dac1",
        783, "8571bdafd27d798def155ebbecce1bc2464cabc9abd358035ba31b984bb993e1",
    ),
    "syspin-en-female": _Voice(
        "en", "english-female", 114198867,
        "26d16706d91fb9607a91de4d20a3808e285b961ad26d80a58588621a2118a9f6",
        532, "e066dc6765c7b820c92d5dda10a0592e194275d3d881a0ce1ae6ce32378bf0df",
    ),
}
_SOURCE_RATE = 22050
_MAX_CHARACTERS = 240


def _verified_bytes(path: Path, size: int, digest: str) -> bytes:
    # Pass the same verified bytes to the engine instead of reopening a path.
    voice_deadline_context.checkpoint()
    try:
        if not path.is_file() or path.stat().st_size != size:
            raise VoiceConfigurationError()
        with path.open("rb") as source:
            data = source.read(size + 1)
    except OSError:
        raise VoiceConfigurationError() from None
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise VoiceConfigurationError()
    voice_deadline_context.checkpoint()
    return data


def _tokens(voice: _Voice) -> dict[str, int]:
    data = _verified_bytes(
        _MODELS / voice.folder / "tokens.txt", voice.tokens_size, voice.tokens_hash
    )
    # Split from the right to retain the literal space token.
    return {
        symbol: int(index)
        for symbol, index in (row.rsplit(" ", 1) for row in data.decode().splitlines())
    }


def _encode(text: str, language: str, tokens: dict[str, int]) -> list[int]:
    # These exports use character IDs with interleaved blanks and no BOS/EOS.
    # Never silently discard unpronounceable characters or guess numeric values.
    text = unicodedata.normalize("NFC", text)
    if language == "en":
        text = text.lower()
    script = {"en": "LATIN", "hi": "DEVANAGARI", "te": "TELUGU"}[language]
    blank = tokens["<BLNK>"]
    ids = [blank]
    has_letter = False
    for char in text:
        if char not in tokens:
            raise VoiceRequestError()
        if char not in " .,!?'-।":
            if (unicodedata.category(char)[0] not in "LM"
                    or not unicodedata.name(char, "").startswith(script + " ")):
                raise VoiceRequestError()
            has_letter |= char.isalpha()
        ids.extend((tokens[char], blank))
    if not has_letter:
        raise VoiceRequestError()
    return ids


def _load_session(voice: _Voice):
    data = _verified_bytes(
        _MODELS / voice.folder / "model.onnx", voice.model_size, voice.model_hash
    )
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.log_severity_level = 4
    return ort.InferenceSession(data, sess_options=options, providers=["CPUExecutionProvider"])


def _generate(session, ids: list[int], rate: float):
    import numpy as np

    inputs = {
        "input": np.asarray([ids], dtype=np.int64),
        "input_lengths": np.asarray([len(ids)], dtype=np.int64),
        "scales": np.asarray([0.667, 1.0 / rate, 0.8], dtype=np.float32),
    }
    voice_deadline_context.checkpoint()
    outputs = session.run(["output"], inputs)
    voice_deadline_context.checkpoint()
    if type(outputs) is not list or len(outputs) != 1:
        raise VoiceResponseError()
    return outputs[0]


def _convert(samples, rate: int) -> bytes:
    import av

    frame = av.AudioFrame.from_ndarray(samples, format="flt", layout="mono")
    frame.sample_rate = _SOURCE_RATE
    converter = av.AudioResampler(format="s16", layout="mono", rate=rate)
    frames = converter.resample(frame) + converter.resample(None)
    return b"".join(item.to_ndarray().astype("<i2", copy=False).tobytes() for item in frames)


def _wav(output, config: Settings) -> bytes:
    import numpy as np

    if (type(output) is not np.ndarray or output.dtype != np.float32
            or output.shape[:2] != (1, 1) or output.ndim != 3):
        raise VoiceResponseError()
    count = output.shape[2]
    rate = config.voice_sample_rate
    if (not 0 < count <= config.voice_max_audio_duration_seconds * _SOURCE_RATE
            or 44 + 2 * ((count * rate + _SOURCE_RATE - 1) // _SOURCE_RATE)
            > config.voice_max_audio_bytes):
        raise VoiceResponseError()
    if not np.isfinite(output).all() or not 0.0001 <= np.abs(output).max() <= 1.0:
        raise VoiceResponseError()
    pcm = _convert(output[0], rate)
    if (len(pcm) % 2 or not any(pcm)
            or abs(len(pcm) // 2 * _SOURCE_RATE - count * rate) > _SOURCE_RATE):
        raise VoiceResponseError()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", ""))
        audio.writeframes(pcm)
    return buf.getvalue()


class SyspinProvider(BaseTTSProvider):
    """Hold a single CPU session, loaded only after a valid synthesis request."""

    def __init__(self, configuration: Settings):
        self._config = _resolve_configuration(configuration)
        _require_voice_feature(self._config, feature="tts")
        if self._config.voice_max_concurrent_requests != 1:
            raise VoiceConfigurationError()
        self._lock = Lock()
        self._session = None
        self._voice = None

    @property
    def provider_name(self) -> str:
        return "syspin"

    def synthesize(self, request: TTSRequest) -> TTSResponse:
        _require_voice_feature(self._config, feature="tts")
        if not self._lock.acquire(blocking=False):
            raise VoiceResourceBusyError()
        try:
            with voice_runtime.acquire(max_concurrent_requests=1):
                with voice_deadline_context.activate(
                    timeout_seconds=self._config.voice_tts_timeout_seconds
                ) as deadline:
                    return self._synthesize(request, deadline)
        except VoiceError as exc:
            raise sanitize_voice_error(exc) from None
        except ImportError:
            raise VoiceConfigurationError() from None
        except Exception:
            raise VoiceProviderError() from None
        finally:
            self._lock.release()

    def _synthesize(self, request, deadline):
        config = self._config
        # A real TTSRequest has already been stripped. Revalidation alone
        # would silently trim forged model_construct / model_copy fields.
        try:
            if type(request) is not TTSRequest:
                raise VoiceRequestError()
            valid = TTSRequest.model_validate(request)
            if valid.text != request.text or valid.voice != request.voice:
                raise VoiceRequestError()
        except Exception:
            raise VoiceRequestError() from None
        name = valid.voice or f"syspin-{valid.language}-female"
        voice = _VOICES.get(name)
        if (voice is None or voice.language != valid.language
                or valid.sample_rate != config.voice_sample_rate
                or len(valid.text) > min(config.voice_tts_max_text_length, _MAX_CHARACTERS)):
            raise VoiceRequestError()
        rate = (valid.speaking_rate if "speaking_rate" in valid.model_fields_set
                else config.voice_tts_speaking_rate)
        ids = _encode(valid.text, valid.language, _tokens(voice))
        if self._voice != voice:
            self._voice = self._session = None
            self._session = _load_session(voice)
            self._voice = voice
        voice_deadline_context.checkpoint()
        output = _generate(self._session, ids, rate)
        try:
            audio = _wav(output, config)
            metadata = validate_wav_audio(audio, configuration=config)
            if (metadata.sample_rate != valid.sample_rate or metadata.channels != 1
                    or metadata.sample_width_bytes != 2):
                raise VoiceResponseError()
            return TTSResponse(
                audio_data=audio, audio_metadata=metadata, language=valid.language,
                voice=name, provider=self.provider_name, model="syspin-vits",
                processing_seconds=deadline.elapsed_seconds,
            )
        except ImportError:
            raise
        except Exception:
            raise VoiceResponseError() from None


def build_syspin_provider(configuration: Settings) -> SyspinProvider:
    return SyspinProvider(configuration)
