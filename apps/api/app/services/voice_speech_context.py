import asyncio

from hashlib import sha256
from hmac import compare_digest

from threading import current_thread
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Optional

from app.core.voice_exceptions import (
    VoiceRequestError,
    VoiceResponseError,
)

from app.schemas.voice import (
    STTRequest,
    AudioMetadata,
)

from app.services.voice_activity_detection import (
    SpeechActivityResult,
    validate_speech_activity_result,
)

from app.services.voice_deadline_context import (
    voice_deadline_context,
)


def _current_task():

    try:
        return asyncio.current_task()

    except RuntimeError:
        return None


@dataclass
class MeasurementLease:

    active: bool = True


@dataclass(frozen=True)
class SpeechMeasurement:

    audio_digest: bytes = field(repr=False)

    metadata: AudioMetadata

    activity: SpeechActivityResult

    owner_thread: object = field(repr=False)

    owner_task: object = field(repr=False)

    lease: MeasurementLease = field(repr=False)


_active_measurement: ContextVar[
    Optional[SpeechMeasurement]
] = ContextVar(
    "madhu_voice_speech_measurement",
    default=None,
)


@contextmanager
def activate_speech_measurement(
    request: STTRequest,
    metadata: AudioMetadata,
    activity: SpeechActivityResult,
):

    voice_deadline_context.checkpoint()

    if (
        not isinstance(request, STTRequest)
        or not isinstance(metadata, AudioMetadata)
        or metadata.sample_rate != 16000
        or metadata.channels != 1
        or metadata.sample_width_bytes != 2
    ):
        raise VoiceRequestError()

    if _active_measurement.get() is not None:
        raise VoiceRequestError()

    validated = validate_speech_activity_result(
        activity,
        audio_samples=metadata.frame_count,
    )

    measurement = SpeechMeasurement(
        audio_digest=sha256(request.audio_data).digest(),
        metadata=metadata,
        activity=validated,
        owner_thread=current_thread(),
        owner_task=_current_task(),
        lease=MeasurementLease(),
    )

    token = _active_measurement.set(measurement)

    try:

        voice_deadline_context.checkpoint()

        yield validated

        voice_deadline_context.checkpoint()

    finally:

        measurement.lease.active = False

        _active_measurement.reset(token)


def get_speech_measurement(
    request: STTRequest,
    metadata: AudioMetadata,
) -> Optional[SpeechActivityResult]:

    voice_deadline_context.checkpoint()

    measurement = _active_measurement.get()

    if measurement is None:
        return None

    if (
        not measurement.lease.active
        or measurement.owner_thread is not current_thread()
        or measurement.owner_task is not _current_task()
    ):
        raise VoiceResponseError()

    if (
        not isinstance(request, STTRequest)
        or not isinstance(metadata, AudioMetadata)
        or not compare_digest(
            sha256(request.audio_data).digest(),
            measurement.audio_digest,
        )
        or metadata != measurement.metadata
    ):
        raise VoiceResponseError()

    return validate_speech_activity_result(
        measurement.activity,
        audio_samples=metadata.frame_count,
    )
