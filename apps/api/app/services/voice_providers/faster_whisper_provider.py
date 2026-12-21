
"""
Local Faster-Whisper speech-to-text provider for MADHU.

The provider uses lazy model initialization and local
model files without automatically downloading models.

Audio and transcription content must not be logged.

Supports process-wide concurrency protection,
cooperative execution deadlines and safe decoder cleanup.
"""

import io
import math
import time

from pathlib import Path
from threading import Lock
from typing import Callable, Optional

from pydantic import ValidationError

from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceDisabledError,
    VoiceNoSpeechError,
    VoiceProviderError,
    VoiceRequestError,
    VoiceResourceBusyError,
    VoiceResponseError,
    VoiceTimeoutError,
)

from app.schemas.voice import (
    AudioMetadata,
    STTRequest,
    STTResponse,
    STTSegment,
    MAX_SEGMENTS,
    MAX_SEGMENT_TEXT_LENGTH,
    MAX_TRANSCRIPTION_LENGTH,
)

from app.services.voice_runtime import voice_runtime

from app.services.voice_deadline_context import (
    voice_deadline_context,
)

from app.services.audio_validation import (
    validate_wav_audio,
)

from app.services.voice_providers.stt_base import (
    BaseSTTProvider,
)
from app.services.voice_text_validation import (
    validate_meaningful_speech_text,
)

# --------------------------------------------------
# PROVIDER CONSTANTS
# --------------------------------------------------


PROVIDER_NAME = "faster_whisper"

SUPPORTED_LANGUAGES = frozenset({
    "en",
    "te",
    "hi",
})

MODEL_REPOSITORY = "models--Systran--faster-whisper-base"

MODEL_REVISION = (
    "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66"
)

REQUIRED_MODEL_FILES = (
    "config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.txt",
)

TIMESTAMP_TOLERANCE_SECONDS = 0.1


# --------------------------------------------------
# CONCRETE STT PROVIDER
# --------------------------------------------------


class FasterWhisperSTTProvider(BaseSTTProvider):
    """
    Local speech recognition using Faster-Whisper.

    Model initialization is deferred until the first
    valid transcription request.

    A trusted model loader can be injected for testing.
    """

    def __init__(
        self,
        configuration: Optional[Settings] = None,
        *,
        model_loader: Optional[Callable] = None,
    ) -> None:

        resolved = (
            configuration
            if configuration is not None
            else settings
        )

        self._configuration = (
            self._validate_configuration(resolved)
        )

        if (
            model_loader is not None
            and not callable(model_loader)
        ):
            raise VoiceConfigurationError()

        self._model_loader = model_loader

        self._model = None

        self._model_lock = Lock()

        self._request_lock = Lock()

    # --------------------------------------------------
    # PROVIDER IDENTIFICATION
    # --------------------------------------------------

    @property
    def provider_name(self) -> str:

        return PROVIDER_NAME

    # --------------------------------------------------
    # CONFIGURATION VALIDATION
    # --------------------------------------------------

    @staticmethod
    def _validate_configuration(
        configuration: Settings,
    ) -> Settings:

        from app.services.voice_providers.factory import (
            _resolve_configuration,
            _require_voice_feature,
        )

        resolved = _resolve_configuration(
            configuration,
        )

        _require_voice_feature(
            resolved,
            feature="stt",
        )

        if resolved.voice_stt_provider != PROVIDER_NAME:
            raise VoiceConfigurationError()

        # Only the verified local model is supported
        # during the initial integration.

        if resolved.voice_stt_model != "base":
            raise VoiceConfigurationError()

        if resolved.voice_stt_device != "cpu":
            raise VoiceConfigurationError()

        if resolved.voice_stt_compute_type != "int8":
            raise VoiceConfigurationError()

        if resolved.voice_max_concurrent_requests != 1:
            raise VoiceConfigurationError()

        return resolved

    def _require_enabled(self) -> None:

        if self._configuration.voice_enabled is not True:
            raise VoiceDisabledError()

        if self._configuration.voice_stt_enabled is not True:
            raise VoiceDisabledError()

    # --------------------------------------------------
    # LOCAL MODEL RESOLUTION
    # --------------------------------------------------

    @staticmethod
    def _resolve_model_path() -> Path:

        try:

            from huggingface_hub.constants import (
                HF_HUB_CACHE,
            )

            model_path = (
                Path(HF_HUB_CACHE)
                / MODEL_REPOSITORY
                / "snapshots"
                / MODEL_REVISION
            )

            if not model_path.is_dir():
                raise VoiceConfigurationError()

            for filename in REQUIRED_MODEL_FILES:

                file_path = model_path / filename

                if not file_path.is_file():
                    raise VoiceConfigurationError()

                if file_path.stat().st_size <= 0:
                    raise VoiceConfigurationError()

            return model_path

        except VoiceConfigurationError:
            raise

        except Exception:
            raise VoiceConfigurationError() from None

    # --------------------------------------------------
    # DEFAULT MODEL LOADER
    # --------------------------------------------------

    def _load_default_model(self):

        model_path = self._resolve_model_path()

        voice_deadline_context.checkpoint()

        try:

            from faster_whisper import WhisperModel

        except ImportError:

            raise VoiceConfigurationError() from None

        voice_deadline_context.checkpoint()

        return WhisperModel(
            model_size_or_path=str(model_path),
            device=self._configuration.voice_stt_device,
            compute_type=(
                self._configuration.voice_stt_compute_type
            ),
            cpu_threads=(
                self._configuration.voice_stt_cpu_threads
            ),
            num_workers=1,
            local_files_only=True,
            use_auth_token=False,
        )

    # --------------------------------------------------
    # LAZY MODEL INITIALIZATION
    # --------------------------------------------------

    def _get_model(self):
        """
        Initialize or reuse the local speech model.

        Enforce the active deadline on successful and
        failed initialization attempts.
        """

        self._require_enabled()

        voice_deadline_context.checkpoint()

        with self._model_lock:

            voice_deadline_context.checkpoint()

            if self._model is not None:

                return self._model

            try:

                if self._model_loader is None:

                    model = self._load_default_model()

                else:

                    model = self._model_loader()

                if not callable(
                    getattr(model, "transcribe", None)
                ):

                    raise VoiceConfigurationError()

                self._model = model

                voice_deadline_context.checkpoint()

                return self._model

            except VoiceTimeoutError:

                raise VoiceTimeoutError() from None

            except (VoiceConfigurationError, ImportError):

                voice_deadline_context.checkpoint()

                raise VoiceConfigurationError() from None

            except Exception:

                voice_deadline_context.checkpoint()

                raise VoiceProviderError() from None

    # --------------------------------------------------
    # REQUEST VALIDATION
    # --------------------------------------------------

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

            validated_request = STTRequest.model_validate(
                request,
            )

            supplied_metadata = AudioMetadata.model_validate(
                audio_metadata,
            )

        except ValidationError:

            raise VoiceRequestError() from None

        voice_deadline_context.checkpoint()

        # Derive metadata from the actual request bytes.

        verified_metadata = validate_wav_audio(
            validated_request.audio_data,
            configuration=self._configuration,
        )

        voice_deadline_context.checkpoint()

        if supplied_metadata != verified_metadata:

            raise VoiceRequestError()

        return validated_request, verified_metadata

    # --------------------------------------------------
    # LANGUAGE VALIDATION
    # --------------------------------------------------

    @staticmethod
    def _resolve_language(
        info,
        requested_language,
    ):

        language = getattr(
            info,
            "language",
            None,
        )

        if type(language) is not str:

            raise VoiceResponseError()

        if language not in SUPPORTED_LANGUAGES:

            raise VoiceResponseError()

        if (
            requested_language is not None
            and language != requested_language
        ):

            raise VoiceResponseError()

        return language

    @staticmethod
    def _resolve_language_probability(
        info,
        requested_language,
    ) -> Optional[float]:

        # Explicit language selection does not provide
        # independent language detection confidence.

        if requested_language is not None:

            return None

        probability = getattr(
            info,
            "language_probability",
            None,
        )

        if probability is None:

            return None

        if type(probability) not in (int, float):

            raise VoiceResponseError()

        probability = float(probability)

        if not math.isfinite(probability):

            raise VoiceResponseError()

        if not 0.0 <= probability <= 1.0:

            raise VoiceResponseError()

        return probability

    # --------------------------------------------------
    # TIMESTAMP VALIDATION
    # --------------------------------------------------

    @staticmethod
    def _validate_timestamp(value) -> float:

        if type(value) not in (int, float):

            raise VoiceResponseError()

        value = float(value)

        if not math.isfinite(value):

            raise VoiceResponseError()

        if value < 0:

            raise VoiceResponseError()

        return value

    @classmethod
    def _build_segment(
        cls,
        raw_segment,
        *,
        text: str,
        duration: float,
        previous_end: float,
    ) -> STTSegment:

        start = cls._validate_timestamp(
            getattr(raw_segment, "start", None)
        )

        end = cls._validate_timestamp(
            getattr(raw_segment, "end", None)
        )

        if start < previous_end:

            raise VoiceResponseError()

        if end <= start:

            raise VoiceResponseError()

        if start >= duration:

            raise VoiceResponseError()

        if end > duration:

            if (
                end - duration
                > TIMESTAMP_TOLERANCE_SECONDS
            ):

                raise VoiceResponseError()

            # Normalize small decoder rounding errors
            # without weakening the response schema.

            end = duration

        if end <= start:

            raise VoiceResponseError()

        try:

            return STTSegment(
                start_seconds=start,
                end_seconds=end,
                text=text,
            )

        except ValidationError:

            raise VoiceResponseError() from None

    # --------------------------------------------------
    # SAFE DECODER CLEANUP
    # --------------------------------------------------

    def _close_decoder(
        self,
        resource,
        *,
        preserve_primary_error: bool = False,
    ) -> None:
        """
        Attempt decoder cleanup without exposing internal
        exception details.

        Preserve an existing processing exception.

        Invalidate the cached model if cleanup fails.
        """

        if resource is None:

            return

        try:

            close = getattr(
                resource,
                "close",
                None,
            )

            if callable(close):

                close()

        except Exception:

            with self._model_lock:

                self._model = None

            if not preserve_primary_error:

                voice_deadline_context.checkpoint()

                raise VoiceProviderError() from None

    # --------------------------------------------------
    # DEADLINE-AWARE SEGMENT ITERATION
    # --------------------------------------------------

    def _iterate_segments(
        self,
        iterator,
    ):
        """
        Consume decoder segments using cooperative
        deadline checkpoints.

        Resource ownership and cleanup are managed
        by the public transcription method.

        Blocking native operations cannot be interrupted
        by these checkpoints.
        """

        while True:

            voice_deadline_context.checkpoint()

            try:

                segment = next(iterator)

            except StopIteration:

                voice_deadline_context.checkpoint()

                return

            voice_deadline_context.checkpoint()

            yield segment

    # --------------------------------------------------
    # TRANSCRIPTION RESPONSE CONSTRUCTION
    # --------------------------------------------------

    def _build_response(
        self,
        raw_segments,
        info,
        *,
        request: STTRequest,
        audio_metadata: AudioMetadata,
        started_at: float,
    ) -> STTResponse:

        voice_deadline_context.checkpoint()

        try:

            language = self._resolve_language(
                info,
                request.language,
            )

            language_probability = (
                self._resolve_language_probability(
                    info,
                    request.language,
                )
            )

        except VoiceTimeoutError:

            raise VoiceTimeoutError() from None

        except Exception:

            raise VoiceResponseError() from None

        voice_deadline_context.checkpoint()

        text_parts = []

        response_segments = []

        total_text_length = 0

        previous_end = 0.0

        segment_count = 0

        for raw_segment in self._iterate_segments(
            raw_segments,
        ):

            voice_deadline_context.checkpoint()

            segment_count += 1

            if segment_count > MAX_SEGMENTS:

                raise VoiceResponseError()

            try:

                raw_text = getattr(
                    raw_segment,
                    "text",
                    None,
                )

                if type(raw_text) is not str:

                    raise VoiceResponseError()

                text = raw_text.strip()

                if not text:

                    continue

                if len(text) > MAX_SEGMENT_TEXT_LENGTH:

                    raise VoiceResponseError()

                total_text_length += len(text)

                if text_parts:

                    total_text_length += 1

                if (
                    total_text_length
                    > MAX_TRANSCRIPTION_LENGTH
                ):

                    raise VoiceResponseError()

                segment = self._build_segment(
                    raw_segment,
                    text=text,
                    duration=audio_metadata.duration_seconds,
                    previous_end=previous_end,
                )

                previous_end = segment.end_seconds

                text_parts.append(text)

                if request.include_timestamps:

                    response_segments.append(segment)

            except VoiceTimeoutError:

                raise VoiceTimeoutError() from None

            except Exception:

                raise VoiceResponseError() from None

            voice_deadline_context.checkpoint()

        voice_deadline_context.checkpoint()

        transcription = " ".join(text_parts).strip()

        validate_meaningful_speech_text(
            transcription,
        )

        voice_deadline_context.checkpoint()

        processing_seconds = (
            time.perf_counter() - started_at
        )

        try:

            response = STTResponse(
                text=transcription,
                language=language,
                language_probability=language_probability,
                provider=self.provider_name,
                model=self._configuration.voice_stt_model,
                audio_metadata=audio_metadata,
                processing_seconds=processing_seconds,
                segments=response_segments,
            )

        except ValidationError:

            raise VoiceResponseError() from None

        voice_deadline_context.checkpoint()

        return response

    # --------------------------------------------------
    # DECODER RESOURCE CLEANUP
    # --------------------------------------------------

    def _cleanup_transcription_resources(
        self,
        raw_segments,
        iterator,
        *,
        preserve_primary_error: bool,
    ) -> None:
        """
        Attempt cleanup of both decoder resources.

        Avoid closing the same resource twice.

        If one cleanup fails, still attempt cleanup
        of the remaining resource.
        """

        cleanup_failed = False

        resources = []

        if (
            iterator is not None
            and iterator is not raw_segments
        ):

            resources.append(iterator)

        if raw_segments is not None:

            resources.append(raw_segments)

        for resource in resources:

            try:

                self._close_decoder(resource)

            except Exception:

                cleanup_failed = True

        if cleanup_failed and not preserve_primary_error:

            voice_deadline_context.checkpoint()

            raise VoiceProviderError() from None

    # --------------------------------------------------
    # PUBLIC TRANSCRIPTION METHOD
    # --------------------------------------------------


    def detect_language(
        self,
        request: STTRequest,
        *,
        audio_metadata: AudioMetadata,
    ):
        """Detect language using the existing local model."""

        from app.services.voice_audio_preparation import (
            prepare_pcm16_samples,
        )

        from app.services.voice_providers.language_detection_policy import (
            assess_language_detection,
        )

        from app.core.voice_exceptions import (
            VoiceError,
            VoiceQualityReviewRequiredError,
            VoiceAudioValidationError,
            VoiceUnsupportedFormatError,
            VoiceAudioTooLargeError,
            VoiceAudioDurationError,
        )

        safe_errors = (
            VoiceDisabledError,
            VoiceConfigurationError,
            VoiceRequestError,
            VoiceResponseError,
            VoiceProviderError,
            VoiceResourceBusyError,
            VoiceTimeoutError,
            VoiceNoSpeechError,
            VoiceQualityReviewRequiredError,
            VoiceAudioValidationError,
            VoiceUnsupportedFormatError,
            VoiceAudioTooLargeError,
            VoiceAudioDurationError,
        )

        if not self._request_lock.acquire(blocking=False):
            raise VoiceResourceBusyError()

        try:
            if (
                not self._configuration.voice_enabled
                or not self._configuration.voice_stt_enabled
            ):
                raise VoiceDisabledError()

            with voice_runtime.acquire(
                max_concurrent_requests=1,
            ):
                with voice_deadline_context.activate(
                    timeout_seconds=(
                        self._configuration
                        .voice_stt_timeout_seconds
                    ),
                ):
                    validated, metadata = (
                        self._validate_request(
                            request,
                            audio_metadata,
                        )
                    )

                    if validated.language is not None:
                        raise VoiceRequestError()

                    samples = prepare_pcm16_samples(
                        validated,
                        metadata,
                    )

                    # Reject exact digital silence.
                    # General speech detection is a separate gate.
                    if not samples.any():
                        raise VoiceNoSpeechError()

                    voice_deadline_context.checkpoint()

                    model = self._get_model()

                    detector = getattr(
                        model,
                        "detect_language",
                        None,
                    )

                    if not callable(detector):
                        raise VoiceConfigurationError()

                    voice_deadline_context.checkpoint()

                    output = detector(
                        audio=samples,
                        vad_filter=False,
                        language_detection_segments=1,
                        language_detection_threshold=0.5,
                    )

                    voice_deadline_context.checkpoint()

                    if (
                        type(output) not in (tuple, list)
                        or len(output) != 3
                    ):
                        raise VoiceResponseError()

                    result = assess_language_detection(
                        *output
                    )

                    voice_deadline_context.checkpoint()

                    return result

        except VoiceError as error:

            if type(error) not in safe_errors:
                raise VoiceProviderError() from None

            raise type(error)() from None

        except Exception:

            voice_deadline_context.checkpoint()

            raise VoiceProviderError() from None

        finally:

            self._request_lock.release()

    def transcribe(
        self,
        request: STTRequest,
        *,
        audio_metadata: AudioMetadata,
    ) -> STTResponse:
        """
        Execute secure local transcription with shared
        runtime protection, cooperative deadlines and
        deterministic decoder cleanup.

        Nested service-provider calls share the active
        execution budget.

        Runtime ownership remains active until decoder
        cleanup attempts have completed.
        """

        self._require_enabled()

        if not self._request_lock.acquire(
            blocking=False,
        ):

            raise VoiceResourceBusyError()

        try:

            with voice_runtime.acquire(
                max_concurrent_requests=(
                    self._configuration.voice_max_concurrent_requests
                ),
            ):

                with voice_deadline_context.activate(
                    timeout_seconds=(
                        self._configuration.voice_stt_timeout_seconds
                    ),
                ):

                    started_at = time.perf_counter()

                    voice_deadline_context.checkpoint()

                    validated_request, verified_metadata = (
                        self._validate_request(
                            request,
                            audio_metadata,
                        )
                    )

                    voice_deadline_context.checkpoint()

                    model = self._get_model()

                    voice_deadline_context.checkpoint()

                    raw_segments = None

                    iterator = None

                    processing_failed = False

                    try:

                        # ------------------------------
                        # DECODER INITIALIZATION
                        # ------------------------------

                        try:

                            raw_segments, info = model.transcribe(
                                io.BytesIO(
                                    validated_request.audio_data
                                ),
                                language=validated_request.language,
                                task="transcribe",
                                beam_size=1,
                                best_of=1,
                                temperature=0.0,
                                condition_on_previous_text=False,
                                without_timestamps=not validated_request.include_timestamps,
                                word_timestamps=False,
                                vad_filter=False,
                            )

                        except VoiceTimeoutError:

                            raise VoiceTimeoutError() from None

                        except Exception:

                            voice_deadline_context.checkpoint()

                            raise VoiceProviderError() from None

                        voice_deadline_context.checkpoint()

                        # ------------------------------
                        # DECODER ITERATOR
                        # ------------------------------

                        try:

                            iterator = iter(raw_segments)

                        except VoiceTimeoutError:

                            raise VoiceTimeoutError() from None

                        except Exception:

                            voice_deadline_context.checkpoint()

                            raise VoiceProviderError() from None

                        voice_deadline_context.checkpoint()

                        # ------------------------------
                        # RESPONSE CONSTRUCTION
                        # ------------------------------

                        try:

                            response = self._build_response(
                                iterator,
                                info,
                                request=validated_request,
                                audio_metadata=verified_metadata,
                                started_at=started_at,
                            )

                        except VoiceTimeoutError:

                            raise VoiceTimeoutError() from None

                        except VoiceConfigurationError:

                            raise VoiceConfigurationError() from None

                        except VoiceNoSpeechError:

                            voice_deadline_context.checkpoint()

                            raise VoiceNoSpeechError() from None

                        except VoiceResponseError:

                            voice_deadline_context.checkpoint()

                            raise VoiceResponseError() from None

                        except Exception:

                            voice_deadline_context.checkpoint()

                            raise VoiceProviderError() from None

                    except BaseException:

                        processing_failed = True

                        raise

                    finally:

                        # Cleanup must finish before the
                        # runtime execution slot is released.

                        self._cleanup_transcription_resources(
                            raw_segments,
                            iterator,
                            preserve_primary_error=(
                                processing_failed
                            ),
                        )

                    voice_deadline_context.checkpoint()

                    return response

        finally:

            self._request_lock.release()


# --------------------------------------------------
# TRUSTED PROVIDER BUILDER
# --------------------------------------------------


def build_faster_whisper_provider(
    configuration: Settings,
) -> BaseSTTProvider:
    """Build the configured local STT provider."""

    return FasterWhisperSTTProvider(
        configuration=configuration,
    )
