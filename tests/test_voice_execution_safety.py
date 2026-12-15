
"""
Permanent integration safety tests for MADHU Voice AI.

Verifies cooperative timeout enforcement, blocked
inference protection, runtime ownership, decoder
cleanup, exception privacy and execution recovery.

Uses simulated clocks and mocked speech models.

No real speech engines, network connections or
database operations are required.
"""

import io
import threading
import traceback
import wave

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.core.config import Settings, settings

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceNoSpeechError,
    VoiceProviderError,
    VoiceResourceBusyError,
    VoiceResponseError,
    VoiceTimeoutError,
)

from app.schemas.voice import STTRequest

from app.services.audio_validation import validate_wav_audio
from app.services.transcription_service import (
    TranscriptionService,
)

from app.services.voice_deadline_context import (
    voice_deadline_context,
)

from app.services.voice_runtime import voice_runtime

from app.services.voice_providers.faster_whisper_provider import (
    FasterWhisperSTTProvider,
)


# --------------------------------------------------
# TEST CONSTANTS
# --------------------------------------------------


PRIVATE_DETAILS = "PRIVATE_EXECUTION_FAILURE_DETAILS"

TIMEOUT_SECONDS = 60.0

BLOCKING_STAGES = (
    "model_initialization",
    "decoder_initialization",
    "segment_generation",
    "decoder_cleanup",
)


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


class FakeClock:

    def __init__(self):

        self._current = 100.0
        self._lock = threading.Lock()

    def __call__(self):

        with self._lock:

            return self._current

    def advance(self, seconds):

        with self._lock:

            self._current += seconds


def make_configuration():

    values = settings.model_dump()

    values.update(
        voice_enabled=True,
        voice_stt_enabled=True,
        voice_tts_enabled=False,
        voice_stt_provider="faster_whisper",
        voice_stt_model="base",
        voice_stt_device="cpu",
        voice_stt_compute_type="int8",
        voice_stt_cpu_threads=2,
        voice_max_concurrent_requests=1,
        voice_stt_timeout_seconds=TIMEOUT_SECONDS,
        voice_max_audio_bytes=5 * 1024 * 1024,
        voice_max_audio_duration_seconds=60,
    )

    return Settings.model_validate(values)


def make_audio():

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:

        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)

        audio.writeframes(
            b"\x00\x00" * 32000
        )

    return buffer.getvalue()


def make_request():

    return STTRequest(
        audio_data=make_audio(),
        audio_format="wav",
        language="en",
        include_timestamps=True,
    )


def make_segment(text="Hello, welcome to MADHU."):

    return SimpleNamespace(
        text=text,
        start=0.0,
        end=1.0,
    )


def make_info():

    return SimpleNamespace(
        language="en",
        language_probability=0.95,
    )


def assert_owned():

    assert voice_runtime.is_busy
    assert voice_runtime.active_count == 1
    assert voice_runtime.owned_by_current_thread
    assert voice_deadline_context.is_active


def assert_idle():

    assert not voice_runtime.is_busy
    assert voice_runtime.active_count == 0
    assert not voice_runtime.owned_by_current_thread

    assert voice_deadline_context.current is None
    assert not voice_deadline_context.is_active


def assert_private_error(error, expected):

    assert type(error) is expected

    assert PRIVATE_DETAILS not in str(error)

    formatted = "".join(
        traceback.format_exception(
            type(error),
            error,
            error.__traceback__,
        )
    )

    assert PRIVATE_DETAILS not in formatted


class TestDecoder:
    """
    Controlled lazy decoder with observable cleanup.
    """

    __test__ = False

    def __init__(
        self,
        *,
        segments=None,
        on_next=None,
        on_close=None,
        iteration_error=None,
        cleanup_error=None,
    ):

        self._segments = iter(
            segments
            if segments is not None
            else [make_segment()]
        )

        self._on_next = on_next
        self._on_close = on_close

        self._iteration_error = iteration_error
        self._cleanup_error = cleanup_error

        self.close_count = 0
        self.next_count = 0

    def __iter__(self):

        return self

    def __next__(self):

        assert_owned()

        self.next_count += 1

        if self._on_next is not None:

            self._on_next()

        if self._iteration_error is not None:

            raise self._iteration_error

        return next(self._segments)

    def close(self):

        assert_owned()

        self.close_count += 1

        if self._on_close is not None:

            self._on_close()

        if self._cleanup_error is not None:

            raise self._cleanup_error


class DecoderContainer:
    """
    Distinct iterable and iterator resources.
    """

    def __init__(
        self,
        iterator,
        *,
        cleanup_error=None,
    ):

        self.iterator = iterator
        self.cleanup_error = cleanup_error
        self.close_count = 0

    def __iter__(self):

        assert_owned()

        return self.iterator

    def close(self):

        assert_owned()

        self.close_count += 1

        if self.cleanup_error is not None:

            raise self.cleanup_error


def make_model(decoder_factory=None):

    if decoder_factory is None:

        decoder_factory = TestDecoder

    model = Mock()

    def transcribe(*args, **kwargs):

        assert_owned()

        return decoder_factory(), make_info()

    model.transcribe.side_effect = transcribe

    return model


def make_provider(
    configuration,
    *,
    model=None,
    loader=None,
):

    if model is None:

        model = make_model()

    if loader is None:

        loader = Mock(
            return_value=model,
        )

    provider = FasterWhisperSTTProvider(
        configuration=configuration,
        model_loader=loader,
    )

    return provider, model, loader


def make_service(configuration, provider):

    builder = Mock(
        return_value=provider,
    )

    service = TranscriptionService(
        configuration=configuration,
        provider_builder=builder,
    )

    return service, builder


def transcribe_direct(
    provider,
    request,
    configuration,
):

    metadata = validate_wav_audio(
        request.audio_data,
        configuration=configuration,
    )

    return provider.transcribe(
        request,
        audio_metadata=metadata,
    )


def assert_success(response):

    assert response.text == (
        "Hello, welcome to MADHU."
    )

    assert response.language == "en"
    assert response.provider == "faster_whisper"
    assert response.model == "base"

    assert len(response.segments) == 1


# --------------------------------------------------
# TEST FIXTURES
# --------------------------------------------------


@pytest.fixture
def configuration():

    return make_configuration()


@pytest.fixture
def stt_request():

    return make_request()


@pytest.fixture
def clock(monkeypatch):

    clock = FakeClock()

    monkeypatch.setattr(
        "app.services.voice_deadline.time.monotonic",
        clock,
    )

    return clock


@pytest.fixture(autouse=True)
def verify_runtime_isolation():

    assert_idle()

    yield

    assert_idle()


# --------------------------------------------------
# NORMAL EXECUTION
# --------------------------------------------------


def test_direct_provider_execution(
    configuration,
    stt_request,
    clock,
):

    provider, model, loader = make_provider(
        configuration,
    )

    response = transcribe_direct(
        provider,
        stt_request,
        configuration,
    )

    assert_success(response)

    loader.assert_called_once()

    model.transcribe.assert_called_once()

    assert_idle()


def test_service_and_provider_share_runtime(
    configuration,
    stt_request,
    clock,
):

    provider, model, loader = make_provider(
        configuration,
    )

    service, builder = make_service(
        configuration,
        provider,
    )

    response = service.transcribe(
        stt_request,
    )

    assert_success(response)

    builder.assert_called_once()
    loader.assert_called_once()

    assert_idle()


def test_successful_decoder_closed_exactly_once(
    configuration,
    stt_request,
    clock,
):

    decoder = TestDecoder()

    model = make_model(
        lambda: decoder,
    )

    provider, _, _ = make_provider(
        configuration,
        model=model,
    )

    response = transcribe_direct(
        provider,
        stt_request,
        configuration,
    )

    assert_success(response)

    assert decoder.close_count == 1

    assert_idle()


# --------------------------------------------------
# MODEL INITIALIZATION TIMEOUTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_type",
    [
        ImportError,
        RuntimeError,
        ValueError,
        VoiceConfigurationError,
    ],
)
def test_late_model_failure_becomes_timeout(
    configuration,
    stt_request,
    clock,
    error_type,
):

    model = make_model()

    def late_failure():

        assert_owned()

        clock.advance(TIMEOUT_SECONDS)

        if error_type is VoiceConfigurationError:

            error = error_type()

            error.args = (PRIVATE_DETAILS,)

            raise error

        raise error_type(PRIVATE_DETAILS)

    loader = Mock(
        side_effect=late_failure,
    )

    provider, _, _ = make_provider(
        configuration,
        model=model,
        loader=loader,
    )

    with pytest.raises(
        VoiceTimeoutError,
    ) as captured:

        transcribe_direct(
            provider,
            stt_request,
            configuration,
        )

    assert_private_error(
        captured.value,
        VoiceTimeoutError,
    )

    assert provider._model is None

    model.transcribe.assert_not_called()

    assert_idle()

    loader.side_effect = None
    loader.return_value = model

    response = transcribe_direct(
        provider,
        stt_request,
        configuration,
    )

    assert_success(response)

    assert loader.call_count == 2


def test_late_successful_model_initialization(
    configuration,
    stt_request,
    clock,
):

    model = make_model()

    def load_model():

        assert_owned()

        clock.advance(TIMEOUT_SECONDS)

        return model

    loader = Mock(
        side_effect=load_model,
    )

    provider, _, _ = make_provider(
        configuration,
        model=model,
        loader=loader,
    )

    with pytest.raises(VoiceTimeoutError):

        transcribe_direct(
            provider,
            stt_request,
            configuration,
        )

    model.transcribe.assert_not_called()

    assert_idle()

    response = transcribe_direct(
        provider,
        stt_request,
        configuration,
    )

    assert_success(response)

    loader.assert_called_once()


# --------------------------------------------------
# DECODER INITIALIZATION AND ITERATION
# --------------------------------------------------


def test_late_decoder_initialization_closed(
    configuration,
    stt_request,
    clock,
):

    decoder = TestDecoder()

    def create_decoder():

        clock.advance(TIMEOUT_SECONDS)

        return decoder

    model = make_model(
        create_decoder,
    )

    provider, _, _ = make_provider(
        configuration,
        model=model,
    )

    with pytest.raises(VoiceTimeoutError):

        transcribe_direct(
            provider,
            stt_request,
            configuration,
        )

    assert decoder.close_count == 1
    assert decoder.next_count == 0

    assert_idle()


def test_late_segment_generation_closed(
    configuration,
    stt_request,
    clock,
):

    decoder = TestDecoder(
        on_next=lambda: clock.advance(
            TIMEOUT_SECONDS,
        ),
    )

    model = make_model(
        lambda: decoder,
    )

    provider, _, _ = make_provider(
        configuration,
        model=model,
    )

    with pytest.raises(VoiceTimeoutError):

        transcribe_direct(
            provider,
            stt_request,
            configuration,
        )

    assert decoder.close_count == 1

    assert_idle()


def test_iteration_error_sanitized(
    configuration,
    stt_request,
    clock,
):

    decoder = TestDecoder(
        iteration_error=RuntimeError(
            PRIVATE_DETAILS,
        ),
    )

    model = make_model(
        lambda: decoder,
    )

    provider, _, _ = make_provider(
        configuration,
        model=model,
    )

    with pytest.raises(
        VoiceProviderError,
    ) as captured:

        transcribe_direct(
            provider,
            stt_request,
            configuration,
        )

    assert_private_error(
        captured.value,
        VoiceProviderError,
    )

    assert decoder.close_count == 1

    assert_idle()


# --------------------------------------------------
# DECODER CLEANUP AND PRIMARY ERROR PRESERVATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "scenario,expected",
    [
        ("success", VoiceProviderError),
        ("invalid_response", VoiceResponseError),
        ("no_speech", VoiceNoSpeechError),
        ("iteration_failure", VoiceProviderError),
    ],
)
def test_cleanup_failure_preserves_primary_error(
    configuration,
    stt_request,
    clock,
    scenario,
    expected,
):

    segments = [make_segment()]
    iteration_error = None

    if scenario == "invalid_response":

        segments = [
            make_segment(text=123),
        ]

    elif scenario == "no_speech":

        segments = []

    elif scenario == "iteration_failure":

        iteration_error = RuntimeError(
            PRIVATE_DETAILS,
        )

    decoder = TestDecoder(
        segments=segments,
        iteration_error=iteration_error,
        cleanup_error=RuntimeError(
            PRIVATE_DETAILS,
        ),
    )

    model = make_model(
        lambda: decoder,
    )

    recovered_model = make_model()

    loader = Mock(
        side_effect=[
            model,
            recovered_model,
        ],
    )

    provider, _, _ = make_provider(
        configuration,
        model=model,
        loader=loader,
    )

    with pytest.raises(
        expected,
    ) as captured:

        transcribe_direct(
            provider,
            stt_request,
            configuration,
        )

    assert_private_error(
        captured.value,
        expected,
    )

    assert decoder.close_count == 1

    assert provider._model is None

    assert_idle()

    response = transcribe_direct(
        provider,
        stt_request,
        configuration,
    )

    assert_success(response)

    assert loader.call_count == 2


def test_distinct_iterator_and_container_closed(
    configuration,
    stt_request,
    clock,
):

    decoder = TestDecoder()

    container = DecoderContainer(
        decoder,
    )

    model = make_model(
        lambda: container,
    )

    provider, _, _ = make_provider(
        configuration,
        model=model,
    )

    response = transcribe_direct(
        provider,
        stt_request,
        configuration,
    )

    assert_success(response)

    assert decoder.close_count == 1
    assert container.close_count == 1


def test_both_cleanup_attempts_complete_on_failure(
    configuration,
    stt_request,
    clock,
):

    decoder = TestDecoder(
        segments=[
            make_segment(text=123),
        ],
        cleanup_error=RuntimeError(
            PRIVATE_DETAILS,
        ),
    )

    container = DecoderContainer(
        decoder,
        cleanup_error=RuntimeError(
            PRIVATE_DETAILS,
        ),
    )

    model = make_model(
        lambda: container,
    )

    provider, _, _ = make_provider(
        configuration,
        model=model,
    )

    with pytest.raises(
        VoiceResponseError,
    ) as captured:

        transcribe_direct(
            provider,
            stt_request,
            configuration,
        )

    assert_private_error(
        captured.value,
        VoiceResponseError,
    )

    assert decoder.close_count == 1
    assert container.close_count == 1

    assert provider._model is None


@pytest.mark.parametrize(
    "cleanup_fails",
    [False, True],
)
def test_cleanup_deadline_enforced(
    configuration,
    stt_request,
    clock,
    cleanup_fails,
):

    cleanup_error = (
        RuntimeError(PRIVATE_DETAILS)
        if cleanup_fails
        else None
    )

    decoder = TestDecoder(
        on_close=lambda: clock.advance(
            TIMEOUT_SECONDS,
        ),
        cleanup_error=cleanup_error,
    )

    model = make_model(
        lambda: decoder,
    )

    provider, _, _ = make_provider(
        configuration,
        model=model,
    )

    with pytest.raises(
        VoiceTimeoutError,
    ) as captured:

        transcribe_direct(
            provider,
            stt_request,
            configuration,
        )

    assert_private_error(
        captured.value,
        VoiceTimeoutError,
    )

    assert decoder.close_count == 1

    assert_idle()


def test_existing_timeout_survives_cleanup_failure(
    configuration,
    stt_request,
    clock,
):

    decoder = TestDecoder(
        on_next=lambda: clock.advance(
            TIMEOUT_SECONDS,
        ),
        cleanup_error=RuntimeError(
            PRIVATE_DETAILS,
        ),
    )

    model = make_model(
        lambda: decoder,
    )

    provider, _, _ = make_provider(
        configuration,
        model=model,
    )

    with pytest.raises(
        VoiceTimeoutError,
    ) as captured:

        transcribe_direct(
            provider,
            stt_request,
            configuration,
        )

    assert_private_error(
        captured.value,
        VoiceTimeoutError,
    )

    assert decoder.close_count == 1
    assert provider._model is None


# --------------------------------------------------
# SHARED SERVICE DEADLINE
# --------------------------------------------------


def test_service_and_provider_use_cumulative_budget(
    configuration,
    stt_request,
    clock,
    monkeypatch,
):

    decoder = TestDecoder(
        on_close=lambda: clock.advance(30),
    )

    model = make_model(
        lambda: decoder,
    )

    provider, _, _ = make_provider(
        configuration,
        model=model,
    )

    service, _ = make_service(
        configuration,
        provider,
    )

    original_validate = service._validate_audio

    def slow_validation(*args, **kwargs):

        clock.advance(30)

        return original_validate(
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        service,
        "_validate_audio",
        slow_validation,
    )

    with pytest.raises(VoiceTimeoutError):

        service.transcribe(stt_request)

    assert decoder.close_count == 1

    assert_idle()


def test_service_late_validation_failure(
    configuration,
    stt_request,
    clock,
    monkeypatch,
):

    provider, model, loader = make_provider(
        configuration,
    )

    service, builder = make_service(
        configuration,
        provider,
    )

    original_validate = service._validate_audio

    def late_failure(*args, **kwargs):

        clock.advance(TIMEOUT_SECONDS)

        raise RuntimeError(
            PRIVATE_DETAILS,
        )

    monkeypatch.setattr(
        service,
        "_validate_audio",
        late_failure,
    )

    with pytest.raises(
        VoiceTimeoutError,
    ) as captured:

        service.transcribe(stt_request)

    assert_private_error(
        captured.value,
        VoiceTimeoutError,
    )

    builder.assert_not_called()
    loader.assert_not_called()
    model.transcribe.assert_not_called()

    assert_idle()

    monkeypatch.setattr(
        service,
        "_validate_audio",
        original_validate,
    )

    response = service.transcribe(
        stt_request,
    )

    assert_success(response)


# --------------------------------------------------
# BLOCKED INFERENCE AND RUNTIME OWNERSHIP
# --------------------------------------------------


@pytest.mark.parametrize(
    "stage",
    BLOCKING_STAGES,
)
def test_blocked_inference_retains_runtime(
    configuration,
    stt_request,
    clock,
    stage,
):

    entered = threading.Event()
    release = threading.Event()

    outcomes = []
    worker_states = []

    blocked_once = False

    def block_operation():

        nonlocal blocked_once

        assert_owned()

        if blocked_once:

            return

        blocked_once = True

        entered.set()

        if not release.wait(timeout=5):

            raise RuntimeError(
                "Test synchronization timed out"
            )

        assert_owned()

    def create_decoder():

        if stage == "decoder_initialization":

            block_operation()

        return TestDecoder(
            on_next=(
                block_operation
                if stage == "segment_generation"
                else None
            ),
            on_close=(
                block_operation
                if stage == "decoder_cleanup"
                else None
            ),
        )

    model = make_model(
        create_decoder,
    )

    def load_model():

        assert_owned()

        if stage == "model_initialization":

            block_operation()

        return model

    loader = Mock(
        side_effect=load_model,
    )

    provider, _, _ = make_provider(
        configuration,
        model=model,
        loader=loader,
    )

    service, _ = make_service(
        configuration,
        provider,
    )

    competitor_provider, _, competitor_loader = (
        make_provider(configuration)
    )

    competitor_service, competitor_builder = (
        make_service(
            configuration,
            competitor_provider,
        )
    )

    def worker():

        try:

            response = service.transcribe(
                stt_request,
            )

            outcomes.append(response)

        except BaseException as error:

            outcomes.append(error)

        finally:

            worker_states.append(
                (
                    voice_runtime.owned_by_current_thread,
                    voice_deadline_context.is_active,
                )
            )

            entered.set()

    thread = threading.Thread(
        target=worker,
        daemon=True,
    )

    thread.start()

    try:

        assert entered.wait(timeout=5)

        assert not outcomes

        assert thread.is_alive()

        assert voice_runtime.is_busy
        assert voice_runtime.active_count == 1

        assert not voice_runtime.owned_by_current_thread

        assert not voice_deadline_context.is_active

        clock.advance(TIMEOUT_SECONDS)

        assert thread.is_alive()

        assert voice_runtime.is_busy
        assert voice_runtime.active_count == 1

        # Same service must reject concurrent work.

        with pytest.raises(
            VoiceResourceBusyError,
        ):

            service.transcribe(stt_request)

        # A different service must also reject work.

        with pytest.raises(
            VoiceResourceBusyError,
        ):

            competitor_service.transcribe(
                stt_request,
            )

        # A direct provider cannot bypass the lock.

        with pytest.raises(
            VoiceResourceBusyError,
        ):

            transcribe_direct(
                competitor_provider,
                stt_request,
                configuration,
            )

        competitor_builder.assert_not_called()

        competitor_loader.assert_not_called()

        assert voice_runtime.is_busy

        assert thread.is_alive()

    finally:

        release.set()

        thread.join(timeout=5)

    assert not thread.is_alive()

    assert len(outcomes) == 1

    assert_private_error(
        outcomes[0],
        VoiceTimeoutError,
    )

    assert worker_states == [
        (False, False),
    ]

    assert_idle()

    # Original service recovers.

    response = service.transcribe(
        stt_request,
    )

    assert_success(response)

    assert_idle()

    # Previously rejected service recovers.

    response = competitor_service.transcribe(
        stt_request,
    )

    assert_success(response)

    competitor_builder.assert_called_once()
    competitor_loader.assert_called_once()

    assert_idle()


# --------------------------------------------------
# CONTEXT FAILURE PRIVACY
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        ValueError,
        OSError,
    ],
)
def test_late_context_failure_sanitized(
    clock,
    error_type,
):

    with pytest.raises(
        VoiceTimeoutError,
    ) as captured:

        with voice_deadline_context.activate(
            timeout_seconds=TIMEOUT_SECONDS,
        ):

            clock.advance(TIMEOUT_SECONDS)

            raise error_type(
                PRIVATE_DETAILS,
            )

    assert_private_error(
        captured.value,
        VoiceTimeoutError,
    )

    assert_idle()


# --------------------------------------------------
# GLOBAL CONFIGURATION SAFETY
# --------------------------------------------------


def test_global_ai_features_remain_disabled():

    assert settings.voice_enabled is False

    assert settings.voice_stt_enabled is False

    assert settings.voice_tts_enabled is False

    assert settings.llm_enabled is False
