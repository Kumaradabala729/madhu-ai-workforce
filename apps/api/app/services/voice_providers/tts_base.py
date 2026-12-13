
from abc import ABC, abstractmethod

from app.schemas.voice import (
    TTSRequest,
    TTSResponse,
)


# --------------------------------------------------
# ABSTRACT TEXT-TO-SPEECH PROVIDER
# --------------------------------------------------


class BaseTTSProvider(ABC):
    """
    Common interface for MADHU text-to-speech providers.

    Provider implementations must accept a validated
    TTSRequest and return a standardized TTSResponse.

    Generated audio must be validated before it is
    returned to the application.

    Concrete providers must translate provider-specific
    failures into the common VoiceError hierarchy.

    Provider implementations must not expose input text,
    generated audio, credentials, internal file paths
    or sensitive provider responses through exception
    messages or application logs.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """
        Return the stable text-to-speech provider identifier.

        The identifier must be a nonempty string and
        must match the provider field returned in
        standardized speech synthesis responses.
        """

        raise NotImplementedError

    @abstractmethod
    def synthesize(
        self,
        request: TTSRequest,
    ) -> TTSResponse:
        """
        Convert validated text into speech audio.

        Args:
            request:
                Validated text-to-speech request containing
                text, language, optional voice selection,
                speaking rate, audio format and sample rate.

        Returns:
            A standardized TTSResponse containing validated
            audio bytes, audio metadata, language, voice,
            provider identifier, model identifier and
            processing duration.

        Contract:
            Implementations must respect the requested
            language and explicit voice selection.

            When no voice is specified, implementations
            may select a compatible default voice.

            Implementations must respect the requested
            speaking rate, audio format and sample rate.

            Unsupported request options must be rejected
            using VoiceRequestError rather than silently
            substituting incompatible settings.

            Generated audio must be nonempty and must
            satisfy the configured audio validation limits.

            Returned audio metadata must be derived from
            the generated audio payload.

            Invalid provider output must be reported
            using VoiceResponseError.

            Provider-specific failures must be translated
            into safe, predefined voice exceptions.

            Input text and generated audio must not be
            included in exception messages.
        """

        raise NotImplementedError
