
"""
Permanent unit tests for MADHU Voice AI runtime.

Verifies concurrency limits, thread ownership,
nested acquisition, competing requests, exception
recovery and deadline integration.

No real speech engines, network connections or
database operations are required.
"""

import threading

import pytest

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceResourceBusyError,
    VoiceTimeoutError,
)

from app.services.voice_runtime import (
    MAX_ACTIVE_TRANSCRIPTIONS,
    VoiceRuntimeController,
    voice_runtime,
)

from app.services.voice_deadline_context import (
    VoiceDeadlineContext,
)


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


def assert_idle(runtime):

    assert runtime.is_busy is False

    assert runtime.active_count == 0

    assert runtime.owned_by_current_thread is False


def assert_owned(runtime):

    assert runtime.is_busy is True

    assert runtime.active_count == 1

    assert runtime.owned_by_current_thread is True


@pytest.fixture
def runtime():

    controller = VoiceRuntimeController()

    yield controller

    assert_idle(controller)


class FakeClock:

    def __init__(self):

        self.current = 100.0

    def __call__(self):

        return self.current

    def advance(self, seconds):

        self.current += seconds


# --------------------------------------------------
# RUNTIME ARCHITECTURE
# --------------------------------------------------


def test_runtime_singleton():

    from app.services.voice_runtime import (
        voice_runtime as imported_runtime,
    )

    assert imported_runtime is voice_runtime

    assert isinstance(
        imported_runtime,
        VoiceRuntimeController,
    )


def test_maximum_active_transcriptions():

    assert MAX_ACTIVE_TRANSCRIPTIONS == 1


def test_initial_runtime_is_idle(runtime):

    assert_idle(runtime)


def test_runtime_instances_are_independent():

    first = VoiceRuntimeController()

    second = VoiceRuntimeController()

    with first.acquire():

        assert_owned(first)

        assert_idle(second)

        with second.acquire():

            assert_owned(first)

            assert_owned(second)

        assert_idle(second)

    assert_idle(first)


# --------------------------------------------------
# CONCURRENCY CONFIGURATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "limit",
    [
        None,
        True,
        False,
        "1",
        1.0,
        0.0,
        [],
        {},
        (),
        0,
        -1,
        -100,
        2,
        4,
        8,
        16,
        100,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_concurrency_limit_rejected(
    runtime,
    limit,
):

    with pytest.raises(
        VoiceConfigurationError,
    ):

        with runtime.acquire(
            max_concurrent_requests=limit,
        ):

            pytest.fail(
                "Invalid concurrency limit accepted"
            )

    assert_idle(runtime)


def test_valid_concurrency_limit(runtime):

    with runtime.acquire(
        max_concurrent_requests=1,
    ):

        assert_owned(runtime)

    assert_idle(runtime)


def test_default_concurrency_limit(runtime):

    with runtime.acquire():

        assert_owned(runtime)

    assert_idle(runtime)


@pytest.mark.parametrize(
    "limit",
    [
        None,
        True,
        False,
        0,
        2,
        1.0,
        "1",
    ],
)
def test_invalid_nested_limit_preserves_ownership(
    runtime,
    limit,
):

    with runtime.acquire():

        with pytest.raises(
            VoiceConfigurationError,
        ):

            with runtime.acquire(
                max_concurrent_requests=limit,
            ):

                pytest.fail(
                    "Invalid nested limit accepted"
                )

        assert_owned(runtime)

    assert_idle(runtime)


# --------------------------------------------------
# SINGLE ACQUISITION
# --------------------------------------------------


def test_runtime_acquisition(runtime):

    assert_idle(runtime)

    with runtime.acquire():

        assert_owned(runtime)

    assert_idle(runtime)


def test_runtime_released_after_success(runtime):

    with runtime.acquire():

        result = "completed"

        assert_owned(runtime)

    assert result == "completed"

    assert_idle(runtime)


def test_repeated_runtime_acquisition(runtime):

    for _ in range(50):

        with runtime.acquire():

            assert_owned(runtime)

        assert_idle(runtime)


def test_active_count_is_integer(runtime):

    assert type(runtime.active_count) is int

    with runtime.acquire():

        assert type(runtime.active_count) is int

        assert runtime.active_count == 1


# --------------------------------------------------
# NESTED RUNTIME OWNERSHIP
# --------------------------------------------------


def test_nested_acquisition_reuses_runtime(runtime):

    with runtime.acquire():

        assert_owned(runtime)

        with runtime.acquire():

            assert_owned(runtime)

        assert_owned(runtime)

    assert_idle(runtime)


def test_nested_acquisition_does_not_increase_count(
    runtime,
):

    with runtime.acquire():

        with runtime.acquire():

            with runtime.acquire():

                assert runtime.active_count == 1

    assert_idle(runtime)


def test_outermost_exit_releases_runtime(runtime):

    with runtime.acquire():

        with runtime.acquire():

            assert_owned(runtime)

        assert_owned(runtime)

        with runtime.acquire():

            assert_owned(runtime)

        assert_owned(runtime)

    assert_idle(runtime)


@pytest.mark.parametrize(
    "depth",
    [
        1,
        2,
        5,
        10,
        20,
    ],
)
def test_multiple_nested_acquisitions(
    runtime,
    depth,
):

    def acquire_nested(remaining):

        if remaining == 0:

            assert_owned(runtime)

            return

        with runtime.acquire():

            assert_owned(runtime)

            acquire_nested(
                remaining - 1,
            )

            assert_owned(runtime)

    acquire_nested(depth)

    assert_idle(runtime)


def test_repeated_nested_acquisition_has_no_leaks(
    runtime,
):

    for _ in range(20):

        with runtime.acquire():

            for _ in range(5):

                with runtime.acquire():

                    assert_owned(runtime)

                assert_owned(runtime)

        assert_idle(runtime)


# --------------------------------------------------
# FAILURE RECOVERY
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
        LookupError,
        VoiceConfigurationError,
        VoiceResourceBusyError,
        VoiceTimeoutError,
    ],
)
def test_runtime_released_after_exception(
    runtime,
    error_type,
):

    original = error_type()

    with pytest.raises(
        error_type,
    ) as captured:

        with runtime.acquire():

            assert_owned(runtime)

            raise original

    assert captured.value is original

    assert_idle(runtime)


@pytest.mark.parametrize(
    "error_type",
    [
        KeyboardInterrupt,
        SystemExit,
        GeneratorExit,
    ],
)
def test_runtime_released_after_base_exception(
    runtime,
    error_type,
):

    with pytest.raises(error_type):

        with runtime.acquire():

            assert_owned(runtime)

            raise error_type()

    assert_idle(runtime)


def test_nested_failure_preserves_outer_ownership(
    runtime,
):

    with runtime.acquire():

        with pytest.raises(RuntimeError):

            with runtime.acquire():

                assert_owned(runtime)

                raise RuntimeError(
                    "Expected nested failure"
                )

        assert_owned(runtime)

    assert_idle(runtime)


def test_unhandled_nested_failure_releases_runtime(
    runtime,
):

    with pytest.raises(RuntimeError):

        with runtime.acquire():

            with runtime.acquire():

                with runtime.acquire():

                    raise RuntimeError(
                        "Expected nested failure"
                    )

    assert_idle(runtime)


def test_nested_base_exception_preserves_outer_ownership(
    runtime,
):

    with runtime.acquire():

        with pytest.raises(KeyboardInterrupt):

            with runtime.acquire():

                raise KeyboardInterrupt()

        assert_owned(runtime)

    assert_idle(runtime)


def test_runtime_recovers_after_failure(runtime):

    with pytest.raises(RuntimeError):

        with runtime.acquire():

            raise RuntimeError(
                "Expected failure"
            )

    assert_idle(runtime)

    with runtime.acquire():

        assert_owned(runtime)

    assert_idle(runtime)


def test_runtime_recovers_after_repeated_failures(
    runtime,
):

    for _ in range(20):

        with pytest.raises(RuntimeError):

            with runtime.acquire():

                raise RuntimeError()

        assert_idle(runtime)

    with runtime.acquire():

        assert_owned(runtime)


# --------------------------------------------------
# THREAD OWNERSHIP
# --------------------------------------------------


def test_runtime_ownership_is_thread_local(
    runtime,
):

    entered = threading.Event()

    release = threading.Event()

    errors = []

    def worker():

        try:

            assert_idle(runtime)

            with runtime.acquire():

                assert_owned(runtime)

                entered.set()

                assert release.wait(timeout=5)

                assert_owned(runtime)

            assert_idle(runtime)

        except BaseException as error:

            errors.append(error)

        finally:

            entered.set()

    thread = threading.Thread(
        target=worker,
        daemon=True,
    )

    thread.start()

    try:

        assert entered.wait(timeout=5)

        assert not errors

        assert runtime.is_busy

        assert runtime.active_count == 1

        assert not runtime.owned_by_current_thread

    finally:

        release.set()

        thread.join(timeout=5)

    assert not thread.is_alive()

    assert not errors

    assert_idle(runtime)


def test_competing_thread_cannot_acquire_runtime(
    runtime,
):

    outcomes = []

    def competitor():

        try:

            assert not runtime.owned_by_current_thread

            with runtime.acquire():

                outcomes.append(
                    "Unexpected acquisition"
                )

        except BaseException as error:

            outcomes.append(error)

    with runtime.acquire():

        thread = threading.Thread(
            target=competitor,
            daemon=True,
        )

        thread.start()

        thread.join(timeout=5)

        assert not thread.is_alive()

        assert len(outcomes) == 1

        assert type(
            outcomes[0],
        ) is VoiceResourceBusyError

        assert_owned(runtime)

    assert_idle(runtime)


def test_competing_request_rejected_during_nested_execution(
    runtime,
):

    outcomes = []

    def competitor():

        try:

            with runtime.acquire():

                outcomes.append(
                    "Unexpected acquisition"
                )

        except BaseException as error:

            outcomes.append(error)

    with runtime.acquire():

        with runtime.acquire():

            thread = threading.Thread(
                target=competitor,
                daemon=True,
            )

            thread.start()

            thread.join(timeout=5)

            assert not thread.is_alive()

            assert len(outcomes) == 1

            assert type(
                outcomes[0],
            ) is VoiceResourceBusyError

            assert_owned(runtime)

        assert_owned(runtime)

    assert_idle(runtime)


@pytest.mark.parametrize(
    "competitor_count",
    [
        2,
        4,
        8,
    ],
)
def test_multiple_competing_threads_rejected(
    runtime,
    competitor_count,
):

    outcomes = []

    outcome_lock = threading.Lock()

    def competitor():

        try:

            with runtime.acquire():

                result = "Unexpected acquisition"

        except BaseException as error:

            result = error

        with outcome_lock:

            outcomes.append(result)

    threads = [
        threading.Thread(
            target=competitor,
            daemon=True,
        )
        for _ in range(competitor_count)
    ]

    with runtime.acquire():

        for thread in threads:

            thread.start()

        for thread in threads:

            thread.join(timeout=5)

        assert all(
            not thread.is_alive()
            for thread in threads
        )

        assert len(outcomes) == competitor_count

        assert all(
            type(result) is VoiceResourceBusyError
            for result in outcomes
        )

        assert_owned(runtime)

    assert_idle(runtime)


def test_rejected_thread_can_retry_after_release(
    runtime,
):

    rejected = threading.Event()

    retry = threading.Event()

    outcomes = []

    errors = []

    def competitor():

        try:

            try:

                with runtime.acquire():

                    pytest.fail(
                        "Unexpected acquisition"
                    )

            except VoiceResourceBusyError:

                outcomes.append("rejected")

            assert not runtime.owned_by_current_thread

            rejected.set()

            assert retry.wait(timeout=5)

            with runtime.acquire():

                assert_owned(runtime)

                outcomes.append("recovered")

            assert_idle(runtime)

        except BaseException as error:

            errors.append(error)

        finally:

            rejected.set()

    thread = threading.Thread(
        target=competitor,
        daemon=True,
    )

    try:

        with runtime.acquire():

            thread.start()

            assert rejected.wait(timeout=5)

            assert not errors

            assert outcomes == ["rejected"]

            assert_owned(runtime)

        assert_idle(runtime)

    finally:

        retry.set()

        thread.join(timeout=5)

    assert not thread.is_alive()

    assert not errors

    assert outcomes == [
        "rejected",
        "recovered",
    ]

    assert_idle(runtime)


def test_worker_failure_releases_runtime(
    runtime,
):

    outcomes = []

    def worker():

        try:

            with runtime.acquire():

                assert_owned(runtime)

                raise RuntimeError(
                    "Expected worker failure"
                )

        except BaseException as error:

            outcomes.append(error)

        finally:

            outcomes.append(
                runtime.owned_by_current_thread
            )

    thread = threading.Thread(
        target=worker,
        daemon=True,
    )

    thread.start()

    thread.join(timeout=5)

    assert not thread.is_alive()

    assert len(outcomes) == 2

    assert type(outcomes[0]) is RuntimeError

    assert outcomes[1] is False

    assert_idle(runtime)

    with runtime.acquire():

        assert_owned(runtime)


# --------------------------------------------------
# DEADLINE INTEGRATION
# --------------------------------------------------


@pytest.fixture
def deadline_environment(monkeypatch):

    clock = FakeClock()

    context = VoiceDeadlineContext()

    monkeypatch.setattr(
        "app.services.voice_deadline.time.monotonic",
        clock,
    )

    yield clock, context

    assert context.current is None

    assert not context.is_active


def test_deadline_does_not_release_runtime_early(
    runtime,
    deadline_environment,
):

    clock, context = deadline_environment

    with runtime.acquire():

        with pytest.raises(VoiceTimeoutError):

            with context.activate(
                timeout_seconds=60,
            ):

                clock.advance(60)

                assert_owned(runtime)

                context.checkpoint()

        assert_owned(runtime)

        assert not context.is_active

    assert_idle(runtime)


def test_runtime_released_after_unhandled_timeout(
    runtime,
    deadline_environment,
):

    clock, context = deadline_environment

    with pytest.raises(VoiceTimeoutError):

        with runtime.acquire():

            with context.activate(
                timeout_seconds=60,
            ):

                clock.advance(60)

                context.checkpoint()

    assert_idle(runtime)

    assert not context.is_active


def test_clock_failure_does_not_release_runtime_early(
    runtime,
    deadline_environment,
):

    clock, context = deadline_environment

    with runtime.acquire():

        with pytest.raises(
            VoiceConfigurationError,
        ):

            with context.activate(
                timeout_seconds=60,
            ):

                clock.current = 99.0

                context.checkpoint()

        assert_owned(runtime)

        assert not context.is_active

    assert_idle(runtime)


def test_nested_timeout_preserves_outer_runtime(
    runtime,
    deadline_environment,
):

    clock, context = deadline_environment

    with runtime.acquire():

        with context.activate(
            timeout_seconds=60,
        ) as parent:

            with pytest.raises(VoiceTimeoutError):

                with runtime.acquire():

                    with context.activate(
                        timeout_seconds=10,
                    ):

                        clock.advance(10)

                        context.checkpoint()

            assert_owned(runtime)

            assert context.current is parent

            assert parent.remaining_seconds == 50.0

            context.checkpoint()

    assert_idle(runtime)


def test_expired_deadline_still_rejects_competing_thread(
    runtime,
    deadline_environment,
):

    clock, context = deadline_environment

    outcomes = []

    def competitor():

        try:

            with runtime.acquire():

                outcomes.append(
                    "Unexpected acquisition"
                )

        except BaseException as error:

            outcomes.append(error)

    with pytest.raises(VoiceTimeoutError):

        with runtime.acquire():

            with context.activate(
                timeout_seconds=60,
            ):

                clock.advance(60)

                assert_owned(runtime)

                thread = threading.Thread(
                    target=competitor,
                    daemon=True,
                )

                thread.start()

                thread.join(timeout=5)

                assert not thread.is_alive()

                assert len(outcomes) == 1

                assert type(
                    outcomes[0],
                ) is VoiceResourceBusyError

                assert_owned(runtime)

                context.checkpoint()

    assert_idle(runtime)


def test_runtime_recovers_after_timeout(
    runtime,
    deadline_environment,
):

    clock, context = deadline_environment

    with pytest.raises(VoiceTimeoutError):

        with runtime.acquire():

            with context.activate(
                timeout_seconds=60,
            ):

                clock.advance(60)

                context.checkpoint()

    assert_idle(runtime)

    with runtime.acquire():

        with context.activate(
            timeout_seconds=60,
        ) as deadline:

            assert_owned(runtime)

            clock.advance(10)

            context.checkpoint()

            assert deadline.remaining_seconds == 50.0

    assert_idle(runtime)


def test_runtime_recovers_after_clock_failure(
    runtime,
    deadline_environment,
):

    clock, context = deadline_environment

    with pytest.raises(
        VoiceConfigurationError,
    ):

        with runtime.acquire():

            with context.activate(
                timeout_seconds=60,
            ):

                clock.current = 99.0

                context.checkpoint()

    assert_idle(runtime)

    clock.current = 200.0

    with runtime.acquire():

        with context.activate(
            timeout_seconds=60,
        ):

            assert_owned(runtime)

            context.checkpoint()

    assert_idle(runtime)


# --------------------------------------------------
# SHARED SINGLETON SAFETY
# --------------------------------------------------


def test_shared_runtime_acquisition():

    assert_idle(voice_runtime)

    with voice_runtime.acquire():

        assert_owned(voice_runtime)

        with voice_runtime.acquire():

            assert_owned(voice_runtime)

        assert_owned(voice_runtime)

    assert_idle(voice_runtime)


def test_shared_runtime_failure_recovery():

    assert_idle(voice_runtime)

    with pytest.raises(RuntimeError):

        with voice_runtime.acquire():

            raise RuntimeError(
                "Expected failure"
            )

    assert_idle(voice_runtime)

    with voice_runtime.acquire():

        assert_owned(voice_runtime)

    assert_idle(voice_runtime)
