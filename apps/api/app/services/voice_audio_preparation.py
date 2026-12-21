"""Prepare validated PCM16 audio for local speech engines."""

import io
import wave

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceRequestError,
)

from app.schemas.voice import (
    STTRequest,
    AudioMetadata,
)

from app.services.voice_deadline_context import (
    voice_deadline_context,
)


def prepare_pcm16_samples(
    request: STTRequest,
    metadata: AudioMetadata,
):

    """Convert validated mono 16 kHz PCM16 to float32."""

    voice_deadline_context.checkpoint()

    if not isinstance(request, STTRequest):
        raise VoiceRequestError()

    if not isinstance(metadata, AudioMetadata):
        raise VoiceRequestError()

    if (
        metadata.sample_rate != 16000
        or metadata.channels != 1
        or metadata.sample_width_bytes != 2
    ):
        raise VoiceRequestError()

    try:

        import numpy as np

    except ImportError:

        raise VoiceConfigurationError() from None

    try:

        with wave.open(
            io.BytesIO(request.audio_data),
            "rb",
        ) as audio:

            if (
                audio.getframerate() != 16000
                or audio.getnchannels() != 1
                or audio.getsampwidth() != 2
                or audio.getcomptype() != "NONE"
                or audio.getnframes() != metadata.frame_count
            ):
                raise VoiceRequestError()

            pcm = audio.readframes(
                metadata.frame_count
            )

    except (wave.Error, EOFError, OSError):

        raise VoiceRequestError() from None

    if len(pcm) != metadata.frame_count * 2:
        raise VoiceRequestError()

    voice_deadline_context.checkpoint()

    samples = (
        np.frombuffer(pcm, dtype="<i2")
        .astype(np.float32)
        / 32768.0
    )

    if (
        samples.size != metadata.frame_count
        or not np.isfinite(samples).all()
    ):
        raise VoiceRequestError()

    voice_deadline_context.checkpoint()

    return samples
