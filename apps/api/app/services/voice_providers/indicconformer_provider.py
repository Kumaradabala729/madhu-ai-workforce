"""Secure local IndicConformer speech recognition."""

import hashlib
import io
import time
import wave

from pathlib import Path
from threading import Lock
from typing import Callable, Optional

from pydantic import ValidationError

from app.core.config import Settings
from app.core.voice_exceptions import (
    sanitize_voice_error,
    VoiceError,
    VoiceConfigurationError,
    VoiceRequestError,
    VoiceResponseError,
    VoiceProviderError,
    VoiceResourceBusyError,
    VoiceTimeoutError,
)

from app.schemas.voice import (
    AudioMetadata,
    STTRequest,
    STTResponse,
    MAX_TRANSCRIPTION_LENGTH,
)

from app.services.audio_validation import validate_wav_audio

from app.services.voice_runtime import voice_runtime

from app.services.voice_deadline_context import (
    voice_deadline_context,
)

from app.services.voice_text_validation import (
    validate_meaningful_speech_text,
)

from app.services.voice_providers.stt_base import (
    BaseSTTProvider,
)

from app.services.voice_providers.factory import (
    _resolve_configuration,
    _require_voice_feature,
)


PROVIDER_NAME = "indicconformer"
MODEL_NAME = "indicconformer-int8"

SUPPORTED_LANGUAGES = frozenset({"te", "hi"})

MODEL_REVISION = (
    "9721eb71eea141fae0982cfcdb9dd2e3d4953c4a"
)

MODEL_HASHES = {
    "te": (
        "710f176e33080f1be84b4f38bb5f33be3"
        "f522dcf4f191bf4d5cc89f7a85924f3"
    ),
    "hi": (
        "915c71e04dd7e5378a4057fdebb252b3a"
        "587188e4e99db6d7ce0909ad5ad05fa"
    ),
}

MODEL_SIZES = {
    "te": 197595693,
    "hi": 197595593,
}

TOKENS_HASH = (
    "ee60967630213f31951817ac8b402b92e"
    "c18cce80718a24a49b388e56672dfb2"
)

TOKENS_SIZE = 67605


class IndicConformerSTTProvider(BaseSTTProvider):
    """Local Telugu and Hindi CPU INT8 transcription."""

    def __init__(
        self,
        configuration: Settings,
        *,
        model_loader: Optional[Callable] = None,
        model_root: Optional[Path] = None,
    ) -> None:

        resolved = _resolve_configuration(configuration)

        _require_voice_feature(
            resolved,
            feature="stt",
        )

        if (
            resolved.voice_stt_provider != PROVIDER_NAME
            or resolved.voice_stt_model != MODEL_NAME
            or resolved.voice_stt_device != "cpu"
            or resolved.voice_stt_compute_type != "int8"
            or resolved.voice_sample_rate != 16000
            or resolved.voice_max_concurrent_requests != 1
        ):
            raise VoiceConfigurationError()

        if (
            model_loader is not None
            and not callable(model_loader)
        ):
            raise VoiceConfigurationError()

        self._configuration = resolved
        self._model_loader = model_loader

        # Application-controlled development model directory.
        self._model_root = (
            Path(model_root).resolve()
            if model_root is not None
            else Path(__file__).resolve().parents[5]
            / "tmp"
            / "indic-stt"
            / "models"
        )

        self._model = None
        self._model_language = None
        self._request_lock = Lock()

    @property
    def provider_name(self) -> str:
        return PROVIDER_NAME

    @staticmethod
    def _verify_file(
        path: Path,
        expected_hash: str,
        expected_size: int,
    ) -> None:

        voice_deadline_context.checkpoint()

        try:
            if (
                not path.is_file()
                or path.stat().st_size != expected_size
            ):
                raise VoiceConfigurationError()

            digest = hashlib.sha256()

            with path.open("rb") as source:

                while True:

                    voice_deadline_context.checkpoint()

                    chunk = source.read(1024 * 1024)

                    if not chunk:
                        break

                    digest.update(chunk)

            if digest.hexdigest() != expected_hash:
                raise VoiceConfigurationError()

        except VoiceError:
            raise

        except Exception:
            raise VoiceConfigurationError() from None

        voice_deadline_context.checkpoint()

    def _load_default_model(self, language: str):

        model_path = (
            self._model_root
            / language
            / "model.int8.onnx"
        )

        tokens_path = self._model_root / "tokens.txt"

        self._verify_file(
            model_path,
            MODEL_HASHES[language],
            MODEL_SIZES[language],
        )

        self._verify_file(
            tokens_path,
            TOKENS_HASH,
            TOKENS_SIZE,
        )

        voice_deadline_context.checkpoint()

        try:
            import sherpa_onnx
        except ImportError:
            raise VoiceConfigurationError() from None

        voice_deadline_context.checkpoint()

        return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(model_path),
            tokens=str(tokens_path),
            num_threads=(
                self._configuration.voice_stt_cpu_threads
            ),
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            provider="cpu",
            debug=False,
        )

    def _get_model(self, language: str):

        voice_deadline_context.checkpoint()

        if (
            self._model is not None
            and self._model_language == language
        ):
            return self._model

        # Drop the previous language model before loading
        # another model to reduce memory pressure.
        self._model = None
        self._model_language = None

        try:

            model = (
                self._load_default_model(language)
                if self._model_loader is None
                else self._model_loader(language)
            )

            if (
                not callable(
                    getattr(model, "create_stream", None)
                )
                or not callable(
                    getattr(model, "decode_stream", None)
                )
            ):
                raise VoiceConfigurationError()

            voice_deadline_context.checkpoint()

            self._model = model
            self._model_language = language

            return model

        except VoiceError:
            raise

        except ImportError:
            raise VoiceConfigurationError() from None

        except Exception:
            voice_deadline_context.checkpoint()
            raise VoiceProviderError() from None

    def _validate_request(
        self,
        request: STTRequest,
        audio_metadata: AudioMetadata,
    ):

        if not isinstance(request, STTRequest):
            raise VoiceRequestError()

        if not isinstance(audio_metadata, AudioMetadata):
            raise VoiceRequestError()

        try:

            validated = STTRequest.model_validate(request)

            supplied = AudioMetadata.model_validate(
                audio_metadata,
            )

        except ValidationError:
            raise VoiceRequestError() from None

        verified = validate_wav_audio(
            validated.audio_data,
            configuration=self._configuration,
        )

        voice_deadline_context.checkpoint()

        if supplied != verified:
            raise VoiceRequestError()

        if validated.language not in SUPPORTED_LANGUAGES:
            raise VoiceRequestError()

        # Never fabricate unsupported timestamps.
        if validated.include_timestamps:
            raise VoiceRequestError()

        return validated, verified

    @staticmethod
    def _normalize_audio(
        request: STTRequest,
        metadata: AudioMetadata,
    ):

        from app.services.voice_audio_preparation import (
            prepare_pcm16_samples,
        )

        return prepare_pcm16_samples(
            request,
            metadata,
        )

    def transcribe(
        self,
        request: STTRequest,
        *,
        audio_metadata: AudioMetadata,
    ) -> STTResponse:

        _require_voice_feature(
            self._configuration,
            feature="stt",
        )

        if not self._request_lock.acquire(blocking=False):
            raise VoiceResourceBusyError()

        try:

            with voice_runtime.acquire(
                max_concurrent_requests=1,
            ):

                with voice_deadline_context.activate(
                    timeout_seconds=(
                        self._configuration
                        .voice_stt_timeout_seconds
                    ),
                ):

                    started_at = time.perf_counter()

                    voice_deadline_context.checkpoint()

                    validated, metadata = (
                        self._validate_request(
                            request,
                            audio_metadata,
                        )
                    )

                    samples = self._normalize_audio(
                        validated,
                        metadata,
                    )

                    model = self._get_model(
                        validated.language,
                    )

                    stream = None

                    try:

                        voice_deadline_context.checkpoint()

                        stream = model.create_stream()

                        stream.accept_waveform(
                            16000,
                            samples,
                        )

                        voice_deadline_context.checkpoint()

                        model.decode_stream(stream)

                        voice_deadline_context.checkpoint()

                        text = stream.result.text

                        if type(text) is not str:
                            raise VoiceResponseError()

                        if len(text) > MAX_TRANSCRIPTION_LENGTH:
                            raise VoiceResponseError()

                        text = text.strip()

                        validate_meaningful_speech_text(text)

                        voice_deadline_context.checkpoint()

                        response = STTResponse(
                            text=text,
                            language=validated.language,
                            language_probability=None,
                            provider=PROVIDER_NAME,
                            model=MODEL_NAME,
                            audio_metadata=metadata,
                            processing_seconds=(
                                time.perf_counter()
                                - started_at
                            ),
                            segments=[],
                        )

                    except VoiceError:
                        raise

                    except ValidationError:
                        raise VoiceResponseError() from None

                    except Exception:
                        voice_deadline_context.checkpoint()
                        raise VoiceProviderError() from None

                    finally:
                        # Release the stream while runtime
                        # ownership is still active.
                        stream = None

                    voice_deadline_context.checkpoint()

                    return response

        except VoiceError as error:
            raise sanitize_voice_error(error) from None

        except Exception:
            raise VoiceProviderError() from None

        finally:
            self._request_lock.release()


def build_indicconformer_provider(
    configuration: Settings,
) -> BaseSTTProvider:

    return IndicConformerSTTProvider(
        configuration=configuration,
    )
