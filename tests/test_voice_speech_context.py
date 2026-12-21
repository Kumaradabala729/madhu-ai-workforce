import io
import struct
import wave

from concurrent.futures import ThreadPoolExecutor

import pytest

from app.core.config import settings

from app.core.voice_exceptions import (
    VoiceRequestError,
    VoiceResponseError,
)

from app.schemas.voice import STTRequest

from app.services.audio_validation import (
    validate_wav_audio,
)

from app.services.voice_activity_detection import (
    SpeechActivityResult,
)

from app.services.voice_speech_context import (
    activate_speech_measurement,
    get_speech_measurement,
)


def make_audio(amplitude=8192):

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:

        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)

        audio.writeframes(
            struct.pack("<h", amplitude) * 16000
        )

    return buffer.getvalue()


@pytest.fixture
def measurement():

    data = make_audio()

    request = STTRequest(audio_data=data)

    metadata = validate_wav_audio(
        data,
        configuration=settings,
    )

    activity = SpeechActivityResult(
        16000,
        8000,
        1,
    )

    return request, metadata, activity


def test_no_active_measurement(measurement):

    request, metadata, _ = measurement

    assert get_speech_measurement(
        request,
        metadata,
    ) is None


def test_measurement_reuse(measurement):

    request, metadata, activity = measurement

    with activate_speech_measurement(
        request,
        metadata,
        activity,
    ):

        assert get_speech_measurement(
            request,
            metadata,
        ) is activity

        assert get_speech_measurement(
            request,
            metadata,
        ) is activity


def test_context_cleanup_after_success(measurement):

    request, metadata, activity = measurement

    with activate_speech_measurement(
        request,
        metadata,
        activity,
    ):
        pass

    assert get_speech_measurement(
        request,
        metadata,
    ) is None


def test_context_cleanup_after_failure(measurement):

    request, metadata, activity = measurement

    with pytest.raises(RuntimeError):

        with activate_speech_measurement(
            request,
            metadata,
            activity,
        ):

            raise RuntimeError("Test failure")

    assert get_speech_measurement(
        request,
        metadata,
    ) is None


def test_different_audio_rejected(measurement):

    request, metadata, activity = measurement

    other = STTRequest(
        audio_data=make_audio(4096),
    )

    with activate_speech_measurement(
        request,
        metadata,
        activity,
    ):

        with pytest.raises(VoiceResponseError):

            get_speech_measurement(
                other,
                metadata,
            )


def test_different_metadata_rejected(measurement):

    request, metadata, activity = measurement

    other = metadata.model_copy(
        update={"size_bytes": metadata.size_bytes + 1}
    )

    with activate_speech_measurement(
        request,
        metadata,
        activity,
    ):

        with pytest.raises(VoiceResponseError):

            get_speech_measurement(
                request,
                other,
            )


def test_nested_context_rejected(measurement):

    request, metadata, activity = measurement

    with activate_speech_measurement(
        request,
        metadata,
        activity,
    ):

        with pytest.raises(VoiceRequestError):

            with activate_speech_measurement(
                request,
                metadata,
                activity,
            ):
                pass

        assert get_speech_measurement(
            request,
            metadata,
        ) is activity


def test_thread_isolation(measurement):

    request, metadata, activity = measurement

    with activate_speech_measurement(
        request,
        metadata,
        activity,
    ):

        with ThreadPoolExecutor(
            max_workers=1
        ) as executor:

            result = executor.submit(
                get_speech_measurement,
                request,
                metadata,
            ).result(timeout=5)

        assert result is None

        assert get_speech_measurement(
            request,
            metadata,
        ) is activity


def test_sequential_measurements(measurement):

    request, metadata, activity = measurement

    for count in (4000, 8000, 16000):

        current = SpeechActivityResult(
            16000,
            count,
            1,
        )

        with activate_speech_measurement(
            request,
            metadata,
            current,
        ):

            assert get_speech_measurement(
                request,
                metadata,
            ).speech_samples == count

        assert get_speech_measurement(
            request,
            metadata,
        ) is None


def test_invalid_measurement_not_activated(measurement):

    request, metadata, _ = measurement

    invalid = SpeechActivityResult(
        16000,
        16001,
        1,
    )

    with pytest.raises(VoiceResponseError):

        with activate_speech_measurement(
            request,
            metadata,
            invalid,
        ):
            pass

    assert get_speech_measurement(
        request,
        metadata,
    ) is None


def test_expired_copied_context(measurement):

    from contextvars import copy_context

    request, metadata, activity = measurement

    with activate_speech_measurement(
        request,
        metadata,
        activity,
    ):

        copied = copy_context()

    with pytest.raises(VoiceResponseError):

        copied.run(
            get_speech_measurement,
            request,
            metadata,
        )


def test_copied_context_cannot_cross_threads(
    measurement,
):

    from contextvars import copy_context

    request, metadata, activity = measurement

    with activate_speech_measurement(
        request,
        metadata,
        activity,
    ):

        copied = copy_context()

        with ThreadPoolExecutor(
            max_workers=1
        ) as executor:

            future = executor.submit(
                copied.run,
                get_speech_measurement,
                request,
                metadata,
            )

            with pytest.raises(VoiceResponseError):

                future.result(timeout=5)


def test_async_owner_can_reuse_measurement(
    measurement,
):

    import asyncio

    request, metadata, activity = measurement

    async def scenario():

        with activate_speech_measurement(
            request,
            metadata,
            activity,
        ):

            await asyncio.sleep(0)

            assert get_speech_measurement(
                request,
                metadata,
            ) is activity

        assert get_speech_measurement(
            request,
            metadata,
        ) is None

    asyncio.run(scenario())


def test_async_child_cannot_reuse_active_measurement(
    measurement,
):

    import asyncio

    request, metadata, activity = measurement

    async def child():

        with pytest.raises(VoiceResponseError):

            get_speech_measurement(
                request,
                metadata,
            )

    async def scenario():

        with activate_speech_measurement(
            request,
            metadata,
            activity,
        ):

            await asyncio.create_task(child())

            assert get_speech_measurement(
                request,
                metadata,
            ) is activity

    asyncio.run(scenario())


def test_async_child_cannot_reuse_expired_measurement(
    measurement,
):

    import asyncio

    request, metadata, activity = measurement

    async def scenario():

        ready = asyncio.Event()

        async def child():

            await ready.wait()

            with pytest.raises(VoiceResponseError):

                get_speech_measurement(
                    request,
                    metadata,
                )

        with activate_speech_measurement(
            request,
            metadata,
            activity,
        ):

            task = asyncio.create_task(child())

        ready.set()

        await task

    asyncio.run(scenario())


def test_failed_execution_invalidates_copied_context(
    measurement,
):

    from contextvars import copy_context

    request, metadata, activity = measurement

    with pytest.raises(RuntimeError):

        with activate_speech_measurement(
            request,
            metadata,
            activity,
        ):

            copied = copy_context()

            raise RuntimeError("Test failure")

    with pytest.raises(VoiceResponseError):

        copied.run(
            get_speech_measurement,
            request,
            metadata,
        )


def test_async_independent_measurements(measurement):

    import asyncio

    request, metadata, activity = measurement

    async def worker(count):

        current = SpeechActivityResult(
            16000,
            count,
            1,
        )

        with activate_speech_measurement(
            request,
            metadata,
            current,
        ):

            await asyncio.sleep(0)

            result = get_speech_measurement(
                request,
                metadata,
            )

            assert result is current

            return result.speech_samples

    async def scenario():

        results = await asyncio.gather(
            worker(4000),
            worker(8000),
            worker(16000),
        )

        assert results == [4000, 8000, 16000]

    asyncio.run(scenario())


def test_context_does_not_retain_raw_audio(
    measurement,
):

    from hashlib import sha256

    from app.services.voice_speech_context import (
        _active_measurement,
    )

    request, metadata, activity = measurement

    with activate_speech_measurement(
        request,
        metadata,
        activity,
    ):

        active = _active_measurement.get()

        assert not hasattr(active, "audio_data")

        assert active.audio_digest == sha256(
            request.audio_data
        ).digest()

        assert len(active.audio_digest) == 32

        assert "audio_digest" not in repr(active)


def test_cancelled_task_invalidates_measurement(
    measurement,
):

    import asyncio

    from contextvars import copy_context

    request, metadata, activity = measurement

    async def scenario():

        ready = asyncio.Event()
        blocker = asyncio.Event()

        contexts = []

        async def worker():

            try:

                with activate_speech_measurement(
                    request,
                    metadata,
                    activity,
                ):

                    contexts.append(copy_context())

                    ready.set()

                    await blocker.wait()

            finally:

                assert get_speech_measurement(
                    request,
                    metadata,
                ) is None

        task = asyncio.create_task(worker())

        await ready.wait()

        task.cancel()

        with pytest.raises(asyncio.CancelledError):

            await task

        with pytest.raises(VoiceResponseError):

            contexts[0].run(
                get_speech_measurement,
                request,
                metadata,
            )

    asyncio.run(scenario())


def test_identical_audio_payload_can_reuse_measurement(
    measurement,
):

    request, metadata, activity = measurement

    equivalent = STTRequest(
        audio_data=bytes(bytearray(request.audio_data)),
        language="en",
    )

    with activate_speech_measurement(
        request,
        metadata,
        activity,
    ):

        assert get_speech_measurement(
            equivalent,
            metadata,
        ) is activity


def test_same_owner_copied_context_expires(
    measurement,
):

    from contextvars import copy_context

    request, metadata, activity = measurement

    with activate_speech_measurement(
        request,
        metadata,
        activity,
    ):

        copied = copy_context()

        assert copied.run(
            get_speech_measurement,
            request,
            metadata,
        ) is activity

    with pytest.raises(VoiceResponseError):

        copied.run(
            get_speech_measurement,
            request,
            metadata,
        )
