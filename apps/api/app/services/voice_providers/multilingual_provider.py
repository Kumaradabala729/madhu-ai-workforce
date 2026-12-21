"""Deterministic multilingual speech recognition router."""

from threading import Lock
from typing import Callable, Optional

from pydantic import ValidationError

from app.core.config import Settings

from app.core.voice_exceptions import (
    sanitize_voice_error,
    VoiceError,
    VoiceConfigurationError,
    VoiceProviderError,
    VoiceRequestError,
    VoiceResponseError,
    VoiceResourceBusyError,
)

from app.schemas.voice import (
    AudioMetadata,
    STTRequest,
    STTResponse,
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

from app.services.voice_providers.language_routing import (
    resolve_explicit_language_route,
)

from app.services.voice_providers.factory import (
    _resolve_configuration,
    _require_voice_feature,
)


PROVIDER_NAME = "multilingual"
MODEL_NAME = "multilingual-v1"


class MultilingualSTTProvider(BaseSTTProvider):
    """Route explicit and detected languages to local providers."""

    def __init__(
        self,
        configuration: Settings,
        *,
        provider_builder: Optional[Callable] = None,
        speech_gate: Optional[Callable] = None,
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
            provider_builder is not None
            and not callable(provider_builder)
        ):
            raise VoiceConfigurationError()

        self._configuration = resolved
        self._provider_builder = provider_builder

        if speech_gate is not None and not callable(speech_gate):
            raise VoiceConfigurationError()

        self._speech_gate = speech_gate

        self._active_provider = None
        self._active_key = None

        self._request_lock = Lock()

    @property
    def provider_name(self) -> str:

        return PROVIDER_NAME

    def _build_child_configuration(self, route):

        try:

            return Settings.model_validate({
                **self._configuration.model_dump(),
                "voice_stt_provider": route.provider,
                "voice_stt_model": route.model,
            })

        except Exception:

            raise VoiceConfigurationError() from None

    @staticmethod
    def _build_default_provider(configuration):

        if configuration.voice_stt_provider == "faster_whisper":

            from app.services.voice_providers.faster_whisper_provider import (
                build_faster_whisper_provider,
            )

            return build_faster_whisper_provider(
                configuration
            )

        if configuration.voice_stt_provider == "indicconformer":

            from app.services.voice_providers.indicconformer_provider import (
                build_indicconformer_provider,
            )

            return build_indicconformer_provider(
                configuration
            )

        raise VoiceConfigurationError()

    def _get_provider(self, route):

        voice_deadline_context.checkpoint()

        key = (
            route.provider,
            route.model,
        )

        if (
            self._active_provider is not None
            and self._active_key == key
        ):

            return self._active_provider

        # Release the previous provider before loading
        # another recognition engine.
        self._active_provider = None
        self._active_key = None

        configuration = self._build_child_configuration(
            route
        )

        try:

            builder = (
                self._provider_builder
                if self._provider_builder is not None
                else self._build_default_provider
            )

            provider = builder(configuration)

            if not isinstance(provider, BaseSTTProvider):

                raise VoiceConfigurationError()

            if provider.provider_name != route.provider:

                raise VoiceConfigurationError()

            voice_deadline_context.checkpoint()

            self._active_provider = provider
            self._active_key = key

            return provider

        except VoiceError:

            raise

        except ImportError:

            raise VoiceConfigurationError() from None

        except Exception:

            voice_deadline_context.checkpoint()

            raise VoiceProviderError() from None

    def _validate_request(
        self,
        request,
        audio_metadata,
    ):

        if not isinstance(request, STTRequest):

            raise VoiceRequestError()

        if not isinstance(audio_metadata, AudioMetadata):

            raise VoiceRequestError()

        try:

            validated = STTRequest.model_validate(
                request
            )

            supplied = AudioMetadata.model_validate(
                audio_metadata
            )

        except ValidationError:

            raise VoiceRequestError() from None

        verified = validate_wav_audio(
            validated.audio_data,
            configuration=self._configuration,
        )

        if supplied != verified:

            raise VoiceRequestError()

        route = (
            resolve_explicit_language_route(
                validated.language
            )
            if validated.language is not None
            else None
        )

        if (
            route is not None
            and route.provider == "indicconformer"
            and validated.include_timestamps
        ):

            raise VoiceRequestError()

        voice_deadline_context.checkpoint()

        return validated, verified, route

    def _detect_language(self, request, metadata):

        from app.services.voice_providers.language_detection_policy import (
            LanguageDetectionResult,
            MIN_LANGUAGE_CONFIDENCE,
            MIN_LANGUAGE_MARGIN,
        )

        import math

        voice_deadline_context.checkpoint()

        detector_route = resolve_explicit_language_route(
            "en"
        )

        detector_provider = self._get_provider(
            detector_route
        )

        detector = getattr(
            detector_provider,
            "detect_language",
            None,
        )

        if not callable(detector):
            raise VoiceConfigurationError()

        result = detector(
            request,
            audio_metadata=metadata,
        )

        voice_deadline_context.checkpoint()

        if type(result) is not LanguageDetectionResult:
            raise VoiceResponseError()

        if (
            type(result.language) is not str
            or result.language not in ("en", "te", "hi")
            or type(result.probability) not in (int, float)
            or type(result.margin) not in (int, float)
            or not math.isfinite(result.probability)
            or not math.isfinite(result.margin)
            or not MIN_LANGUAGE_CONFIDENCE
                <= result.probability <= 1.0
            or not MIN_LANGUAGE_MARGIN
                <= result.margin <= result.probability
        ):
            raise VoiceResponseError()

        return result

    @staticmethod
    def _validate_child_response(
        response,
        request,
        metadata,
        route,
    ):

        if not isinstance(response, STTResponse):

            raise VoiceResponseError()

        try:

            validated = STTResponse.model_validate(
                response
            )

        except ValidationError:

            raise VoiceResponseError() from None

        if (
            validated.provider != route.provider
            or validated.model != route.model
            or validated.language != route.language
            or validated.audio_metadata != metadata
            or validated.language_probability is not None
            or validated.language_source is not None
            or validated.speech_samples is not None
        ):

            raise VoiceResponseError()

        if not request.include_timestamps:

            if validated.segments:

                raise VoiceResponseError()

        else:

            if not validated.segments:

                raise VoiceResponseError()

            combined = " ".join(
                segment.text
                for segment in validated.segments
            ).strip()

            if combined != validated.text:

                raise VoiceResponseError()

        validate_meaningful_speech_text(
            validated.text
        )

        voice_deadline_context.checkpoint()

        return validated


    def _require_speech(self, request, metadata):

        from app.services.voice_activity_detection import (
            require_wav_speech,
            validate_speech_activity_result,
        )

        from app.services.voice_speech_context import (
            get_speech_measurement,
        )

        trusted = get_speech_measurement(
            request,
            metadata,
        )

        if trusted is not None:
            return trusted

        gate = (
            self._speech_gate
            if self._speech_gate is not None
            else require_wav_speech
        )

        voice_deadline_context.checkpoint()

        result = gate(request, metadata)

        voice_deadline_context.checkpoint()

        return validate_speech_activity_result(
            result,
            audio_samples=metadata.frame_count,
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

        if not self._request_lock.acquire(
            blocking=False
        ):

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

                    import time

                    started_at = time.perf_counter()

                    validated, metadata, route = (
                        self._validate_request(
                            request,
                            audio_metadata,
                        )
                    )

                    voice_deadline_context.checkpoint()

                    speech = self._require_speech(
                        validated,
                        metadata,
                    )

                    voice_deadline_context.checkpoint()

                    from app.services.voice_providers.conversation_language_policy import (
                        resolve_conversation_language,
                    )

                    decision = resolve_conversation_language(
                        explicit_language=validated.language,
                        conversation_language=(
                            validated.conversation_language
                        ),
                        speech_samples=speech.speech_samples,
                    )

                    language_probability = None

                    if (
                        route is None
                        and decision.language is not None
                    ):

                        route = resolve_explicit_language_route(
                            decision.language
                        )

                        validated = STTRequest.model_validate({
                            "audio_data": validated.audio_data,
                            "audio_format": validated.audio_format,
                            "language": decision.language,
                            "include_timestamps": (
                                validated.include_timestamps
                            ),
                        })

                    voice_deadline_context.checkpoint()

                    if route is None:

                        detection_request = STTRequest(
                            audio_data=validated.audio_data,
                            audio_format=validated.audio_format,
                            include_timestamps=(
                                validated.include_timestamps
                            ),
                        )

                        detection = self._detect_language(
                            detection_request,
                            metadata,
                        )

                        route = resolve_explicit_language_route(
                            detection.language
                        )

                        language_probability = (
                            detection.probability
                        )

                        validated = STTRequest.model_validate({
                            "audio_data": validated.audio_data,
                            "audio_format": validated.audio_format,
                            "language": detection.language,
                            "include_timestamps": (
                                validated.include_timestamps
                            ),
                        })

                    if (
                        route.provider == "indicconformer"
                        and validated.include_timestamps
                    ):
                        raise VoiceRequestError()

                    voice_deadline_context.checkpoint()

                    # Child providers receive only the
                    # resolved language, not conversation state.
                    validated = STTRequest.model_validate({
                        "audio_data": validated.audio_data,
                        "audio_format": validated.audio_format,
                        "language": validated.language,
                        "include_timestamps": (
                            validated.include_timestamps
                        ),
                    })

                    provider = self._get_provider(
                        route
                    )

                    voice_deadline_context.checkpoint()

                    response = provider.transcribe(
                        validated,
                        audio_metadata=metadata,
                    )

                    voice_deadline_context.checkpoint()

                    child_response = (
                        self._validate_child_response(
                            response,
                            validated,
                            metadata,
                            route,
                        )
                    )

                    # Report the composite router identity
                    # only after verifying child identity.
                    result = STTResponse.model_validate({
                        **child_response.model_dump(),
                        "provider": PROVIDER_NAME,
                        "model": MODEL_NAME,
                        "language_source": decision.source,
                        "speech_samples": speech.speech_samples,
                        "language_probability": (
                            language_probability
                        ),
                        "processing_seconds": (
                            time.perf_counter()
                            - started_at
                        ),
                    })

                    voice_deadline_context.checkpoint()

                    return result

        except VoiceError as error:
            raise sanitize_voice_error(error) from None

        except ValidationError:

            raise VoiceResponseError() from None

        except Exception:

            raise VoiceProviderError() from None

        finally:

            self._request_lock.release()


def build_multilingual_provider(
    configuration: Settings,
) -> BaseSTTProvider:

    return MultilingualSTTProvider(
        configuration=configuration,
    )
