
from typing import List, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


# --------------------------------------------------
# VOICE CONSTANTS
# --------------------------------------------------


MAX_AUDIO_BYTES = 25 * 1024 * 1024

MAX_AUDIO_DURATION_SECONDS = 300

MAX_TRANSCRIPTION_LENGTH = 20000

MAX_TTS_TEXT_LENGTH = 10000

MAX_SEGMENTS = 1000

MAX_SEGMENT_TEXT_LENGTH = 2000

MAX_PROVIDER_LENGTH = 100

MAX_MODEL_LENGTH = 200

MAX_VOICE_NAME_LENGTH = 100


# --------------------------------------------------
# VOICE TYPES
# --------------------------------------------------


AudioFormat = Literal["wav"]

VoiceLanguage = Literal["en", "te", "hi"]

AudioSampleRate = Literal[
    8000,
    16000,
    24000,
    44100,
    48000,
]


# --------------------------------------------------
# BASE VOICE SCHEMA
# --------------------------------------------------


class VoiceSchema(BaseModel):
    """Common validation rules for voice data."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
        revalidate_instances="always",
        hide_input_in_errors=True,
    )


# --------------------------------------------------
# AUDIO METADATA
# --------------------------------------------------


class AudioMetadata(VoiceSchema):
    """Represent validated audio properties."""

    audio_format: AudioFormat = "wav"

    content_type: Literal["audio/wav"] = "audio/wav"

    size_bytes: int = Field(
        ge=1,
        le=MAX_AUDIO_BYTES,
    )

    duration_seconds: float = Field(
        gt=0,
        le=MAX_AUDIO_DURATION_SECONDS,
    )

    sample_rate: AudioSampleRate

    channels: Literal[1, 2]

    sample_width_bytes: Literal[1, 2, 3, 4]

    frame_count: int = Field(
        gt=0,
    )
    @field_validator(
        "sample_rate",
        "channels",
        "sample_width_bytes",
        mode="before",
    )
    @classmethod
    def validate_integer_audio_fields(
        cls,
        value,
    ) -> int:
        """
        Reject boolean, floating-point and string
        values before numeric Literal validation.
        """

        if type(value) is not int:

            raise ValueError(
                "Audio metadata requires integer values"
            )

        return value
    @model_validator(mode="after")
    def validate_audio_consistency(self):
        """Ensure audio metadata is internally consistent."""

        expected_duration = (
            self.frame_count / self.sample_rate
        )

        if abs(
            self.duration_seconds - expected_duration
        ) > 0.000001:

            raise ValueError(
                "Audio duration does not match frame count"
            )

        expected_pcm_bytes = (
            self.frame_count
            * self.channels
            * self.sample_width_bytes
        )

        if self.size_bytes < expected_pcm_bytes + 44:

            raise ValueError(
                "Audio size is inconsistent with PCM data"
            )

        return self


# --------------------------------------------------
# SPEECH-TO-TEXT REQUEST
# --------------------------------------------------


class STTRequest(VoiceSchema):
    """Represent an internal transcription request."""

    audio_data: bytes = Field(
        min_length=1,
        max_length=MAX_AUDIO_BYTES,
        repr=False,
        exclude=True,
    )

    audio_format: AudioFormat = "wav"

    language: Optional[VoiceLanguage] = None

    # Internal hint from an authorized conversation.
    # Never populate directly from public request data.
    conversation_language: Optional[VoiceLanguage] = Field(
        default=None,
        repr=False,
        exclude=True,
    )

    include_timestamps: bool = False


# --------------------------------------------------
# TRANSCRIPTION SEGMENT
# --------------------------------------------------


class STTSegment(VoiceSchema):
    """Represent a timestamped transcription segment."""

    start_seconds: float = Field(
        ge=0,
        le=MAX_AUDIO_DURATION_SECONDS,
    )

    end_seconds: float = Field(
        gt=0,
        le=MAX_AUDIO_DURATION_SECONDS,
    )

    text: str = Field(
        min_length=1,
        max_length=MAX_SEGMENT_TEXT_LENGTH,
        repr=False,
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:

        normalized = value.strip()

        if not normalized:

            raise ValueError(
                "Segment text cannot be empty"
            )

        return normalized

    @model_validator(mode="after")
    def validate_timestamp_range(self):

        if self.end_seconds <= self.start_seconds:

            raise ValueError(
                "Segment end must be after segment start"
            )

        return self


# --------------------------------------------------
# SPEECH-TO-TEXT RESPONSE
# --------------------------------------------------


class STTResponse(VoiceSchema):
    """Represent a standardized transcription result."""

    text: str = Field(
        min_length=1,
        max_length=MAX_TRANSCRIPTION_LENGTH,
        repr=False,
    )

    language: VoiceLanguage

    language_source: Optional[
        Literal["explicit", "conversation", "automatic"]
    ] = None

    speech_samples: Optional[int] = Field(
        default=None,
        ge=1,
        le=4800000,
        strict=True,
    )

    language_probability: Optional[float] = Field(
        default=None,
        ge=0,
        le=1,
    )

    provider: str = Field(
        min_length=1,
        max_length=MAX_PROVIDER_LENGTH,
    )

    model: str = Field(
        min_length=1,
        max_length=MAX_MODEL_LENGTH,
    )

    audio_metadata: AudioMetadata

    processing_seconds: float = Field(
        ge=0,
    )

    segments: List[STTSegment] = Field(
        default_factory=list,
        max_length=MAX_SEGMENTS,
        repr=False,
    )

    @field_validator(
        "text",
        "provider",
        "model",
    )
    @classmethod
    def validate_nonempty_text(
        cls,
        value: str,
    ) -> str:

        normalized = value.strip()

        if not normalized:

            raise ValueError(
                "Transcription fields cannot be empty"
            )

        return normalized

    @model_validator(mode="after")
    def validate_segments(self):
        """Validate timestamp ordering and audio bounds."""

        previous_end = 0.0

        duration = self.audio_metadata.duration_seconds

        for segment in self.segments:

            if segment.start_seconds < previous_end:

                raise ValueError(
                    "Transcription segments must not overlap"
                )

            if segment.end_seconds > duration:

                raise ValueError(
                    "Segment exceeds audio duration"
                )

            previous_end = segment.end_seconds

        return self


# --------------------------------------------------
# TEXT-TO-SPEECH REQUEST
# --------------------------------------------------


class TTSRequest(VoiceSchema):
    """Represent an internal speech synthesis request."""

    text: str = Field(
        min_length=1,
        max_length=MAX_TTS_TEXT_LENGTH,
        repr=False,
    )

    language: VoiceLanguage = "en"

    voice: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=MAX_VOICE_NAME_LENGTH,
    )

    speaking_rate: float = Field(
        default=1.0,
        ge=0.5,
        le=2.0,
    )

    audio_format: AudioFormat = "wav"

    sample_rate: AudioSampleRate = 16000
    @field_validator(
        "sample_rate",
        mode="before",
    )
    @classmethod
    def validate_integer_sample_rate(
        cls,
        value,
    ) -> int:
        """
        Require an actual integer sample rate before
        validating the supported sample rate values.
        """

        if type(value) is not int:

            raise ValueError(
                "Sample rate must be an integer"
            )

        return value
    @field_validator("text", "voice")
    @classmethod
    def validate_text_fields(
        cls,
        value: Optional[str],
    ) -> Optional[str]:

        if value is None:

            return None

        normalized = value.strip()

        if not normalized:

            raise ValueError(
                "Speech synthesis fields cannot be empty"
            )

        return normalized


# --------------------------------------------------
# TEXT-TO-SPEECH RESPONSE
# --------------------------------------------------


class TTSResponse(VoiceSchema):
    """Represent a standardized speech synthesis result."""

    audio_data: bytes = Field(
        min_length=1,
        max_length=MAX_AUDIO_BYTES,
        repr=False,
        exclude=True,
    )

    audio_metadata: AudioMetadata

    language: VoiceLanguage

    voice: str = Field(
        min_length=1,
        max_length=MAX_VOICE_NAME_LENGTH,
    )

    provider: str = Field(
        min_length=1,
        max_length=MAX_PROVIDER_LENGTH,
    )

    model: str = Field(
        min_length=1,
        max_length=MAX_MODEL_LENGTH,
    )

    processing_seconds: float = Field(
        ge=0,
    )

    @field_validator(
        "voice",
        "provider",
        "model",
    )
    @classmethod
    def validate_metadata_text(
        cls,
        value: str,
    ) -> str:

        normalized = value.strip()

        if not normalized:

            raise ValueError(
                "Speech synthesis metadata cannot be empty"
            )

        return normalized

    @model_validator(mode="after")
    def validate_audio_size(self):

        if (
            len(self.audio_data)
            != self.audio_metadata.size_bytes
        ):

            raise ValueError(
                "Generated audio size does not match metadata"
            )

        return self
