
"""
Secure speech-to-text transcription service for MADHU.

Responsibilities:
- Strict configuration and feature validation.
- Request schema revalidation.
- Secure WAV audio validation.
- Lazy provider initialization and reuse.
- Provider response validation.
- Safe exception handling.

Audio and transcription content must not be logged
or persisted by this service.
"""

from threading import Lock
from typing import Optional

from pydantic import ValidationError

from app.core.config import Settings, settings
from app.services.voice_deadline_context import (
    voice_deadline_context,
)
from app.services.voice_runtime import voice_runtime
from app.core.voice_exceptions import (
    VoiceError,
    VoiceDisabledError,
    VoiceConfigurationError,
    VoiceAuthenticationError,
    VoiceRequestError,
    VoiceAudioValidationError,
    VoiceUnsupportedFormatError,
    VoiceAudioTooLargeError,
    VoiceAudioDurationError,
    VoiceNoSpeechError,
    VoiceTimeoutError,
    VoiceConnectionError,
    VoiceRateLimitError,
    VoiceProviderError,
    VoiceResourceBusyError,
    VoiceResponseError,
)

from app.schemas.voice import (
    AudioMetadata,
    STTRequest,
    STTResponse,
)

from app.services.audio_validation import (
    validate_wav_audio,
)

from app.services.voice_providers.factory import (
    STTProviderBuilder,
    _resolve_configuration,
    _require_voice_feature,
    create_stt_provider,
)

from app.services.voice_providers.stt_base import (
    BaseSTTProvider,
)
from app.services.voice_text_validation import (
    validate_meaningful_speech_text,
)

from app.services.voice_quality_validation import (
    assess_voice_quality,
)

from app.core.voice_exceptions import (
    VoiceQualityReviewRequiredError,
    VoiceQualityRejectedError,
)

# --------------------------------------------------
# SAFE EXCEPTION TYPES
# --------------------------------------------------


SAFE_VOICE_ERROR_TYPES = frozenset({
    VoiceError,
    VoiceDisabledError,
    VoiceConfigurationError,
    VoiceAuthenticationError,
    VoiceRequestError,
    VoiceAudioValidationError,
    VoiceUnsupportedFormatError,
    VoiceAudioTooLargeError,
    VoiceAudioDurationError,
    VoiceNoSpeechError,
    VoiceTimeoutError,
    VoiceConnectionError,
    VoiceRateLimitError,
    VoiceProviderError,
    VoiceResourceBusyError,
    VoiceResponseError,
    VoiceQualityReviewRequiredError,
    VoiceQualityRejectedError,
})


# --------------------------------------------------
# SECURE TRANSCRIPTION SERVICE
# --------------------------------------------------


class TranscriptionService:
    """
    Coordinate validated speech-to-text operations.

    A provider is initialized only after receiving
    a valid transcription request.

    Each service instance reuses its provider across
    successful transcription operations.

    Explicit configuration and provider builders are
    trusted application dependencies, not user input.
    """

    def __init__(
        self,
        configuration: Optional[Settings] = None,
        *,
        provider_builder: Optional[
            STTProviderBuilder
        ] = None,
        speech_gate=None,
    ) -> None:

        # None means use current application settings.
        self._uses_global_configuration = (
            configuration is None
        )

        self._configuration = (
            _resolve_configuration(configuration)
        )

        if (
            provider_builder is not None
            and not callable(provider_builder)
        ):
            raise VoiceConfigurationError()

        self._provider_builder = provider_builder

        if (
            speech_gate is not None
            and not callable(speech_gate)
        ):
            raise VoiceConfigurationError()

        self._speech_gate = speech_gate

        self._provider: Optional[
            BaseSTTProvider
        ] = None

        self._provider_lock = Lock()

        self._request_lock = Lock()

    # --------------------------------------------------
    # CONFIGURATION AND FEATURE VALIDATION
    # --------------------------------------------------

    def _get_active_configuration(self) -> Settings:

        source = (
            settings
            if self._uses_global_configuration
            else self._configuration
        )

        configuration = _resolve_configuration(
            source,
        )

        _require_voice_feature(
            configuration,
            feature="stt",
        )

        # The initial implementation supports one
        # concurrent request per service instance.
        if configuration.voice_max_concurrent_requests != 1:
            raise VoiceConfigurationError()

        return configuration

    # --------------------------------------------------
    # EXCEPTION SANITIZATION
    # --------------------------------------------------

    @staticmethod
    def _sanitize_voice_error(
        error: VoiceError,
    ) -> VoiceError:

        error_type = type(error)

        if error_type in SAFE_VOICE_ERROR_TYPES:

            # Reconstruct the exception using its
            # predefined message rather than forwarding
            # potentially modified exception arguments.
            return error_type()

        return VoiceProviderError()

    # --------------------------------------------------
    # REQUEST VALIDATION
    # --------------------------------------------------

    @staticmethod
    def _validate_request(
        request: STTRequest,
    ) -> STTRequest:

        if not isinstance(request, STTRequest):

            raise VoiceRequestError()

        try:

            return STTRequest.model_validate(
                request,
            )

        except ValidationError:

            raise VoiceRequestError() from None

    # --------------------------------------------------
    # AUDIO VALIDATION
    # --------------------------------------------------

    @staticmethod
    def _validate_audio(
        request: STTRequest,
        *,
        configuration: Settings,
    ) -> AudioMetadata:

        return validate_wav_audio(
            request.audio_data,
            configuration=configuration,
        )

    # --------------------------------------------------
    # PROVIDER CONFIGURATION COMPARISON
    # --------------------------------------------------

    @staticmethod
    def _provider_configuration_key(
        configuration: Settings,
    ) -> tuple:

        return (
            configuration.voice_enabled,
            configuration.voice_stt_enabled,
            configuration.voice_stt_provider,
            configuration.voice_stt_model,
            configuration.voice_stt_device,
            configuration.voice_stt_compute_type,
            configuration.voice_stt_cpu_threads,
            configuration.voice_max_audio_bytes,
            configuration.voice_max_audio_duration_seconds,
            configuration.voice_sample_rate,
            configuration.voice_stt_timeout_seconds,
            configuration.voice_max_concurrent_requests,
            configuration.voice_default_language,
        )

    # --------------------------------------------------
    # LAZY PROVIDER INITIALIZATION
    # --------------------------------------------------

    def _get_provider(
        self,
        *,
        configuration: Settings,
    ) -> BaseSTTProvider:

        _require_voice_feature(
            configuration,
            feature="stt",
        )

        with self._provider_lock:

            current_key = (
                self._provider_configuration_key(
                    configuration,
                )
            )

            previous_key = (
                self._provider_configuration_key(
                    self._configuration,
                )
            )

            if (
                self._provider is not None
                and current_key == previous_key
            ):

                return self._provider

            # Discard a cached provider when relevant
            # configuration changes.
            self._provider = None

            provider = create_stt_provider(
                configuration,
                builder=self._provider_builder,
            )

            self._provider = provider

            self._configuration = configuration

            return provider

    # --------------------------------------------------
    # RESPONSE VALIDATION
    # --------------------------------------------------

    @staticmethod
    def _validate_response(
        response: STTResponse,
        *,
        request: STTRequest,
        audio_metadata: AudioMetadata,
        configuration: Settings,
    ) -> STTResponse:

        if not isinstance(response, STTResponse):

            raise VoiceResponseError()

        try:

            validated_response = (
                STTResponse.model_validate(
                    response,
                )
            )

        except ValidationError:

            raise VoiceResponseError() from None

        # Ensure that returned audio metadata matches
        # the metadata derived from the original audio.
        if (
            validated_response.audio_metadata
            != audio_metadata
        ):

            raise VoiceResponseError()

        # Ensure the response belongs to the
        # configured speech recognition provider.
        if (
            validated_response.provider
            != configuration.voice_stt_provider
        ):

            raise VoiceResponseError()

        # Reject unexpected model substitutions.
        if (
            validated_response.model
            != configuration.voice_stt_model
        ):

            raise VoiceResponseError()

        # Explicit language selection must be respected.
        if (
            request.language is not None
            and validated_response.language
            != request.language
        ):

            raise VoiceResponseError()

        # Explicit language selection must not be
        # represented as automatic detection confidence.
        if (
            request.language is not None
            and validated_response.language_probability
            is not None
        ):

            raise VoiceResponseError()

        # Validate multilingual routing provenance.
        if configuration.voice_stt_provider == "multilingual":

            from app.services.voice_providers.conversation_language_policy import (
                resolve_conversation_language,
            )

            from app.services.voice_providers.language_detection_policy import (
                MIN_LANGUAGE_CONFIDENCE,
            )

            speech_samples = validated_response.speech_samples

            if (
                type(speech_samples) is not int
                or not 0 < speech_samples <= audio_metadata.frame_count
                or audio_metadata.sample_rate != 16000
            ):
                raise VoiceResponseError()

            try:

                decision = resolve_conversation_language(
                    explicit_language=request.language,
                    conversation_language=request.conversation_language,
                    speech_samples=speech_samples,
                )

            except VoiceRequestError:

                raise VoiceResponseError() from None

            if validated_response.language_source != decision.source:

                raise VoiceResponseError()

            if decision.source in ("explicit", "conversation"):

                if (
                    validated_response.language != decision.language
                    or validated_response.language_probability is not None
                ):
                    raise VoiceResponseError()

            elif decision.source == "automatic":

                probability = validated_response.language_probability

                if (
                    probability is None
                    or probability < MIN_LANGUAGE_CONFIDENCE
                ):
                    raise VoiceResponseError()

            else:

                raise VoiceResponseError()

        else:

            # Standalone providers cannot claim multilingual
            # routing provenance.
            if (
                validated_response.language_source is not None
                or validated_response.speech_samples is not None
            ):
                raise VoiceResponseError()

            if request.conversation_language is not None:

                raise VoiceResponseError()

        # Reject unsolicited timestamp information.
        if (
            not request.include_timestamps
            and validated_response.segments
        ):

            raise VoiceResponseError()

        if request.include_timestamps:

            # A successful timestamp-enabled response
            # must contain usable segments.
            if not validated_response.segments:

                raise VoiceResponseError()

            combined_text = " ".join(
                segment.text
                for segment
                in validated_response.segments
            ).strip()

            if combined_text != validated_response.text:

                raise VoiceResponseError()

        # Reject transcription responses containing
        # no meaningful Unicode letters or numbers.
        validate_meaningful_speech_text(
            validated_response.text,
        )

        voice_deadline_context.checkpoint()

        # Apply provider-independent transcription
        # quality assessment before returning text.
        quality = assess_voice_quality(
            validated_response.text,
            language=validated_response.language,
        )

        voice_deadline_context.checkpoint()

        if quality.status == "review_required":

            raise VoiceQualityReviewRequiredError() from None

        if quality.status == "rejected":

            raise VoiceQualityRejectedError() from None

        # Fail closed if an unexpected assessment
        # status is returned.
        if quality.status != "accepted":

            raise VoiceResponseError() from None

        return validated_response

    # --------------------------------------------------
    # PUBLIC TRANSCRIPTION METHOD
    # --------------------------------------------------



    def transcribe(
        self,
        request: STTRequest,
    ) -> STTResponse:
        """
        Execute secure speech-to-text transcription.

        Enforces instance-level and process-wide
        concurrency protection.

        Shares a cooperative execution deadline across
        request validation, audio validation, provider
        initialization, inference and response validation.

        Runtime ownership is retained until execution
        finishes or raises an exception.
        """

        acquired = False

        try:

            configuration = (
                self._get_active_configuration()
            )

            acquired = self._request_lock.acquire(
                blocking=False,
            )

            if not acquired:

                raise VoiceResourceBusyError()

            with voice_runtime.acquire(
                max_concurrent_requests=(
                    configuration.voice_max_concurrent_requests
                ),
            ):

                with voice_deadline_context.activate(
                    timeout_seconds=(
                        configuration.voice_stt_timeout_seconds
                    ),
                ):

                    # ------------------------------
                    # REQUEST VALIDATION
                    # ------------------------------

                    voice_deadline_context.checkpoint()

                    validated_request = (
                        self._validate_request(request)
                    )

                    voice_deadline_context.checkpoint()

                    # ------------------------------
                    # AUDIO VALIDATION
                    # ------------------------------

                    audio_metadata = self._validate_audio(
                        validated_request,
                        configuration=configuration,
                    )

                    voice_deadline_context.checkpoint()

                    # ------------------------------
                    # PROVIDER INITIALIZATION
                    # ------------------------------

                    if (
                        validated_request.conversation_language
                        is not None
                        and configuration.voice_stt_provider
                        != "multilingual"
                    ):
                        raise VoiceRequestError()

                    # ------------------------------
                    # TRANSCRIPTION EXECUTION
                    # ------------------------------

                    if (
                        configuration.voice_stt_provider
                        == "multilingual"
                    ):

                        from app.services.voice_trusted_execution import (
                            execute_trusted_multilingual,
                        )

                        response = execute_trusted_multilingual(
                            None,
                            validated_request,
                            audio_metadata,
                            speech_gate=self._speech_gate,
                            provider_factory=lambda: self._get_provider(
                                configuration=configuration,
                            ),
                        )

                    else:

                        provider = self._get_provider(
                            configuration=configuration,
                        )

                        voice_deadline_context.checkpoint()

                        response = provider.transcribe(
                            validated_request,
                            audio_metadata=audio_metadata,
                        )

                    voice_deadline_context.checkpoint()

                    # ------------------------------
                    # RESPONSE VALIDATION
                    # ------------------------------

                    validated_response = (
                        self._validate_response(
                            response,
                            request=validated_request,
                            audio_metadata=audio_metadata,
                            configuration=configuration,
                        )
                    )

                    voice_deadline_context.checkpoint()

                    return validated_response

        except VoiceError as error:

            raise self._sanitize_voice_error(
                error,
            ) from None

        except Exception:

            raise VoiceProviderError() from None

        finally:

            if acquired:

                self._request_lock.release()
