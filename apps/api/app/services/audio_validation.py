
import io
import struct
import wave

from typing import Optional, Tuple

from pydantic import ValidationError

from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    VoiceAudioValidationError,
    VoiceUnsupportedFormatError,
    VoiceAudioTooLargeError,
    VoiceAudioDurationError,
    VoiceConfigurationError,
)

from app.schemas.voice import (
    AudioMetadata,
    MAX_AUDIO_BYTES,
    MAX_AUDIO_DURATION_SECONDS,
)


# --------------------------------------------------
# AUDIO VALIDATION CONSTANTS
# --------------------------------------------------


MIN_WAV_HEADER_BYTES = 44

PCM_FORMAT_CODE = 1

SUPPORTED_SAMPLE_RATES = (
    8000,
    16000,
    24000,
    44100,
    48000,
)

SUPPORTED_CHANNELS = (1, 2)

SUPPORTED_SAMPLE_WIDTHS = (1, 2, 3, 4)

MAX_WAV_CHUNKS = 1024


# --------------------------------------------------
# CONFIGURATION VALIDATION
# --------------------------------------------------


def validate_audio_limits(
    configuration: Settings,
) -> Tuple[int, int]:
    """Validate configured audio processing limits."""

    max_bytes = configuration.voice_max_audio_bytes

    max_duration = (
        configuration.voice_max_audio_duration_seconds
    )

    if (
        type(max_bytes) is not int
        or max_bytes < 1024
        or max_bytes > MAX_AUDIO_BYTES
    ):
        raise VoiceConfigurationError()

    if (
        type(max_duration) is not int
        or max_duration < 1
        or max_duration > MAX_AUDIO_DURATION_SECONDS
    ):
        raise VoiceConfigurationError()

    return max_bytes, max_duration


# --------------------------------------------------
# RAW AUDIO INPUT VALIDATION
# --------------------------------------------------


def validate_audio_input(
    audio_data: bytes,
    *,
    max_bytes: int,
) -> None:
    """Reject invalid or oversized raw audio input."""

    if type(audio_data) is not bytes:

        raise VoiceAudioValidationError()

    if not audio_data:

        raise VoiceAudioValidationError()

    if len(audio_data) > max_bytes:

        raise VoiceAudioTooLargeError()

    if len(audio_data) < MIN_WAV_HEADER_BYTES:

        raise VoiceAudioValidationError()


# --------------------------------------------------
# RIFF HEADER VALIDATION
# --------------------------------------------------


def validate_riff_header(
    audio_data: bytes,
) -> None:
    """Validate the RIFF container and WAV signature."""

    if len(audio_data) < 12:

        raise VoiceAudioValidationError()

    if audio_data[:4] != b"RIFF":

        raise VoiceUnsupportedFormatError()

    if audio_data[8:12] != b"WAVE":

        raise VoiceUnsupportedFormatError()

    declared_size = struct.unpack_from(
        "<I",
        audio_data,
        4,
    )[0]

    if declared_size + 8 != len(audio_data):

        raise VoiceAudioValidationError()


# --------------------------------------------------
# WAV CHUNK VALIDATION
# --------------------------------------------------


def inspect_wav_chunks(
    audio_data: bytes,
) -> Tuple[int, int, int, int, int]:
    """
    Inspect WAV chunk boundaries and PCM properties.

    Returns:
        sample_rate,
        channels,
        sample_width_bytes,
        frame_count,
        data_size.
    """

    offset = 12

    chunk_count = 0

    format_found = False

    data_found = False

    sample_rate = 0

    channels = 0

    sample_width = 0

    block_align = 0

    data_size = 0

    total_size = len(audio_data)

    while offset < total_size:

        chunk_count += 1

        if chunk_count > MAX_WAV_CHUNKS:

            raise VoiceAudioValidationError()

        if offset + 8 > total_size:

            raise VoiceAudioValidationError()

        chunk_id = audio_data[
            offset:offset + 4
        ]

        chunk_size = struct.unpack_from(
            "<I",
            audio_data,
            offset + 4,
        )[0]

        chunk_start = offset + 8

        chunk_end = chunk_start + chunk_size

        if chunk_end > total_size:

            raise VoiceAudioValidationError()

        if chunk_id == b"fmt ":

            if format_found or data_found:

                raise VoiceAudioValidationError()

            if chunk_size not in (16, 18):

                raise VoiceUnsupportedFormatError()

            (
                format_code,
                channels,
                sample_rate,
                byte_rate,
                block_align,
                bits_per_sample,
            ) = struct.unpack_from(
                "<HHIIHH",
                audio_data,
                chunk_start,
            )

            if format_code != PCM_FORMAT_CODE:

                raise VoiceUnsupportedFormatError()

            if chunk_size == 18:

                extension_size = struct.unpack_from(
                    "<H",
                    audio_data,
                    chunk_start + 16,
                )[0]

                if extension_size != 0:

                    raise VoiceUnsupportedFormatError()

            if channels not in SUPPORTED_CHANNELS:

                raise VoiceUnsupportedFormatError()

            if sample_rate not in SUPPORTED_SAMPLE_RATES:

                raise VoiceUnsupportedFormatError()

            if bits_per_sample not in (8, 16, 24, 32):

                raise VoiceUnsupportedFormatError()

            sample_width = bits_per_sample // 8

            if sample_width not in SUPPORTED_SAMPLE_WIDTHS:

                raise VoiceUnsupportedFormatError()

            expected_block_align = (
                channels * sample_width
            )

            if block_align != expected_block_align:

                raise VoiceAudioValidationError()

            expected_byte_rate = (
                sample_rate * block_align
            )

            if byte_rate != expected_byte_rate:

                raise VoiceAudioValidationError()

            format_found = True

        elif chunk_id == b"data":

            if not format_found or data_found:

                raise VoiceAudioValidationError()

            if chunk_size == 0:

                raise VoiceAudioValidationError()

            if chunk_size % block_align != 0:

                raise VoiceAudioValidationError()

            data_size = chunk_size

            data_found = True

        # RIFF chunks are aligned to even byte boundaries.

        next_offset = (
            chunk_end + (chunk_size % 2)
        )

        if next_offset > total_size:

            raise VoiceAudioValidationError()

        offset = next_offset

    if offset != total_size:

        raise VoiceAudioValidationError()

    if not format_found or not data_found:

        raise VoiceAudioValidationError()

    frame_count = data_size // block_align

    if frame_count <= 0:

        raise VoiceAudioValidationError()

    return (
        sample_rate,
        channels,
        sample_width,
        frame_count,
        data_size,
    )


# --------------------------------------------------
# AUDIO DURATION VALIDATION
# --------------------------------------------------


def validate_audio_duration(
    *,
    frame_count: int,
    sample_rate: int,
    max_duration: int,
) -> float:
    """Calculate and enforce the audio duration."""

    if frame_count <= 0 or sample_rate <= 0:

        raise VoiceAudioValidationError()

    if frame_count > max_duration * sample_rate:

        raise VoiceAudioDurationError()

    duration = frame_count / sample_rate

    return duration


# --------------------------------------------------
# STANDARD LIBRARY WAV VERIFICATION
# --------------------------------------------------


def verify_wav_content(
    audio_data: bytes,
    *,
    sample_rate: int,
    channels: int,
    sample_width: int,
    frame_count: int,
    data_size: int,
) -> None:
    """Cross-check parsed audio using the WAV reader."""

    try:

        with wave.open(
            io.BytesIO(audio_data),
            "rb",
        ) as audio:

            if audio.getcomptype() != "NONE":

                raise VoiceUnsupportedFormatError()

            if audio.getframerate() != sample_rate:

                raise VoiceAudioValidationError()

            if audio.getnchannels() != channels:

                raise VoiceAudioValidationError()

            if audio.getsampwidth() != sample_width:

                raise VoiceAudioValidationError()

            if audio.getnframes() != frame_count:

                raise VoiceAudioValidationError()

            # Read in bounded blocks instead of copying
            # the entire decoded PCM payload at once.

            remaining_frames = frame_count

            actual_data_size = 0

            while remaining_frames > 0:

                requested_frames = min(
                    remaining_frames,
                    4096,
                )

                pcm_data = audio.readframes(
                    requested_frames,
                )

                expected_bytes = (
                    requested_frames
                    * channels
                    * sample_width
                )

                if len(pcm_data) != expected_bytes:

                    raise VoiceAudioValidationError()

                actual_data_size += len(pcm_data)

                remaining_frames -= requested_frames

            if actual_data_size != data_size:

                raise VoiceAudioValidationError()

            if audio.readframes(1):

                raise VoiceAudioValidationError()

    except (
        wave.Error,
        EOFError,
        OSError,
        ValueError,
        struct.error,
    ):

        raise VoiceAudioValidationError() from None


# --------------------------------------------------
# PUBLIC AUDIO VALIDATION SERVICE
# --------------------------------------------------


def validate_wav_audio(
    audio_data: bytes,
    *,
    configuration: Optional[Settings] = None,
) -> AudioMetadata:
    """
    Validate an untrusted PCM WAV payload.

    Validation is performed without writing audio to disk
    or invoking an external speech processing provider.

    Returns validated AudioMetadata.

    Raw audio and internal parser errors are not included
    in public exception messages.
    """

    active_configuration = (
        settings
        if configuration is None
        else configuration
    )

    if not isinstance(
        active_configuration,
        Settings,
    ):

        raise VoiceConfigurationError()

    max_bytes, max_duration = validate_audio_limits(
        active_configuration,
    )

    validate_audio_input(
        audio_data,
        max_bytes=max_bytes,
    )

    validate_riff_header(audio_data)

    (
        sample_rate,
        channels,
        sample_width,
        frame_count,
        data_size,
    ) = inspect_wav_chunks(audio_data)

    duration = validate_audio_duration(
        frame_count=frame_count,
        sample_rate=sample_rate,
        max_duration=max_duration,
    )

    verify_wav_content(
        audio_data,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        frame_count=frame_count,
        data_size=data_size,
    )

    try:

        return AudioMetadata(
            audio_format="wav",
            content_type="audio/wav",
            size_bytes=len(audio_data),
            duration_seconds=duration,
            sample_rate=sample_rate,
            channels=channels,
            sample_width_bytes=sample_width,
            frame_count=frame_count,
        )

    except ValidationError:

        raise VoiceAudioValidationError() from None
