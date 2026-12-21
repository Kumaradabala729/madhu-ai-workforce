"""Local speech activity detection with strict output validation."""

from dataclasses import dataclass
from typing import Optional, Callable

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceRequestError,
    VoiceResponseError,
    VoiceProviderError,
    VoiceNoSpeechError,
    VoiceTimeoutError,
)

from app.services.voice_deadline_context import voice_deadline_context


SAMPLE_RATE = 16000
MIN_SPEECH_SAMPLES = 4000
MAX_AUDIO_SAMPLES = SAMPLE_RATE * 300
MAX_SPEECH_SEGMENTS = 2000


@dataclass(frozen=True)
class SpeechActivityResult:

    audio_samples: int
    speech_samples: int
    segment_count: int

    @property
    def speech_seconds(self):

        return self.speech_samples / SAMPLE_RATE

    @property
    def speech_ratio(self):

        return self.speech_samples / self.audio_samples


def validate_speech_segments(
    segments,
    audio_samples,
):

    if (
        type(audio_samples) is not int
        or not 1 <= audio_samples <= MAX_AUDIO_SAMPLES
    ):
        raise VoiceRequestError()

    if type(segments) is not list:
        raise VoiceResponseError()

    if len(segments) > MAX_SPEECH_SEGMENTS:
        raise VoiceResponseError()

    previous_end = 0
    speech_samples = 0

    for segment in segments:

        voice_deadline_context.checkpoint()

        if type(segment) is not dict:
            raise VoiceResponseError()

        if set(segment) != {"start", "end"}:
            raise VoiceResponseError()

        start = segment["start"]
        end = segment["end"]

        if (
            type(start) is not int
            or type(end) is not int
        ):
            raise VoiceResponseError()

        if not (
            previous_end <= start < end <= audio_samples
        ):
            raise VoiceResponseError()

        speech_samples += end - start

        previous_end = end

    if speech_samples < MIN_SPEECH_SAMPLES:
        raise VoiceNoSpeechError()

    return SpeechActivityResult(
        audio_samples=audio_samples,
        speech_samples=speech_samples,
        segment_count=len(segments),
    )


def _default_detector(samples):

    try:

        from faster_whisper.vad import (
            VadOptions,
            get_speech_timestamps,
        )

    except ImportError:

        raise VoiceConfigurationError() from None

    voice_deadline_context.checkpoint()

    return get_speech_timestamps(
        samples,
        vad_options=VadOptions(
            threshold=0.5,
            min_speech_duration_ms=250,
            min_silence_duration_ms=500,
            speech_pad_ms=0,
        ),
        sampling_rate=SAMPLE_RATE,
    )


def require_speech(
    samples,
    *,
    detector: Optional[Callable] = None,
) -> SpeechActivityResult:

    """Reject audio without sufficient detected speech."""

    voice_deadline_context.checkpoint()

    if detector is not None and not callable(detector):
        raise VoiceConfigurationError()

    try:

        import numpy as np

    except ImportError:

        raise VoiceConfigurationError() from None

    if (
        not isinstance(samples, np.ndarray)
        or samples.ndim != 1
        or samples.dtype != np.float32
        or not 1 <= samples.size <= MAX_AUDIO_SAMPLES
    ):
        raise VoiceRequestError()

    if not np.isfinite(samples).all():
        raise VoiceRequestError()

    if np.any(samples < -1.0) or np.any(samples > 1.0):
        raise VoiceRequestError()

    if not np.any(samples):
        raise VoiceNoSpeechError()

    voice_deadline_context.checkpoint()

    selected = (
        detector
        if detector is not None
        else _default_detector
    )

    try:

        segments = selected(samples)

    except (VoiceConfigurationError, VoiceTimeoutError) as error:

        if type(error) not in (
            VoiceConfigurationError,
            VoiceTimeoutError,
        ):
            raise VoiceProviderError() from None

        raise type(error)() from None

    except Exception:

        voice_deadline_context.checkpoint()

        raise VoiceProviderError() from None

    voice_deadline_context.checkpoint()

    result = validate_speech_segments(
        segments,
        int(samples.size),
    )

    voice_deadline_context.checkpoint()

    return result


def require_wav_speech(
    request,
    metadata,
) -> SpeechActivityResult:

    """Check validated WAV audio for sufficient speech."""

    from app.services.voice_audio_preparation import (
        prepare_pcm16_samples,
    )

    voice_deadline_context.checkpoint()

    samples = prepare_pcm16_samples(
        request,
        metadata,
    )

    voice_deadline_context.checkpoint()

    result = require_speech(samples)

    voice_deadline_context.checkpoint()

    return result


def validate_speech_activity_result(
    result,
    *,
    audio_samples: int,
) -> SpeechActivityResult:

    """Validate a request-scoped speech measurement."""

    voice_deadline_context.checkpoint()

    if (
        type(audio_samples) is not int
        or not 1 <= audio_samples <= MAX_AUDIO_SAMPLES
    ):
        raise VoiceRequestError()

    if type(result) is not SpeechActivityResult:
        raise VoiceResponseError()

    if (
        type(result.audio_samples) is not int
        or type(result.speech_samples) is not int
        or type(result.segment_count) is not int
        or result.audio_samples != audio_samples
        or not 0 <= result.speech_samples <= audio_samples
        or not 0 <= result.segment_count <= MAX_SPEECH_SEGMENTS
    ):
        raise VoiceResponseError()

    if result.speech_samples < MIN_SPEECH_SAMPLES:
        raise VoiceNoSpeechError()

    if (
        result.segment_count == 0
        or result.segment_count > result.speech_samples
    ):
        raise VoiceResponseError()

    voice_deadline_context.checkpoint()

    return result
