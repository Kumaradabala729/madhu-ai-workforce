
from abc import ABC, abstractmethod

from app.schemas.voice import (
    AudioMetadata,
    STTRequest,
    STTResponse,
)


# --------------------------------------------------
# ABSTRACT SPEECH-TO-TEXT PROVIDER
# --------------------------------------------------


class BaseSTTProvider(ABC):
    """
    Common interface for MADHU speech-to-text providers.

    Provider implementations must accept a validated
    STTRequest and return a standardized STTResponse.

    Audio must be validated before speech recognition
    is performed.

    Concrete providers must translate provider-specific
    failures into the common VoiceError hierarchy.

    Provider implementations must not expose raw audio,
    transcripts, credentials, internal file paths or
    sensitive provider responses through exception
    messages or application logs.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """
        Return the stable speech-to-text provider identifier.

        The identifier must be a nonempty string and
        must match the provider field returned in
        standardized transcription responses.
        """

        raise NotImplementedError

    @abstractmethod
    def transcribe(
        self,
        request: STTRequest,
        *,
        audio_metadata: AudioMetadata,
    ) -> STTResponse:
        """
        Convert validated audio into text.

        Args:
            request:
                Validated speech-to-text request containing
                audio bytes, optional language selection
                and timestamp preferences.

            audio_metadata:
                Validated metadata derived from the same
                audio payload supplied in the request.

        Returns:
            A standardized STTResponse containing the
            transcription, language, provider identifier,
            model identifier, processing duration and
            optional timestamped segments.

        Contract:
            Implementations must respect explicit language
            selection when supported.

            When no language is specified, implementations
            may perform automatic language detection.

            When timestamps are not requested, the response
            must contain an empty segments list.

            Returned audio metadata must correspond to the
            original validated audio payload.

            Empty or unusable speech must be reported using
            VoiceNoSpeechError.

            Invalid requests and provider responses must be
            reported using the appropriate VoiceError
            subclasses.

            Provider-specific failures must be translated
            into safe, predefined voice exceptions.

            Raw audio and sensitive transcription content
            must not be included in exception messages.
        """

        raise NotImplementedError
