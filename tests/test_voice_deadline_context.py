
"""
Permanent unit tests for MADHU shared voice deadlines.

Verifies nested deadline enforcement, thread isolation,
exception privacy, context restoration, clock integrity
and runtime ownership.

All tests use deterministic clocks.

No real speech engines, network connections or
database operations are required.
"""

import threading
import traceback

import pytest

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceTimeoutError,
)

from app.services.voice_deadline import VoiceDeadline

from app.services.voice_deadline_context import (
    VoiceDeadlineContext,
    voice_deadline_context,
)

from app.services.voice_runtime import voice_runtime


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


class FakeClock:

    def __init__(self, current=100.0):

        self._current = current
        self._lock = threading.Lock()

    def __call__(self):

        with self._lock:

            return self._current

    def advance(self, seconds):

        with self._lock:

            self._current += seconds

    def set(self, value):

        with self._lock:

            self._current = value


@pytest.fixture
def clock(monkeypatch):

    clock = FakeClock()

    monkeypatch.setattr(
        "app.services.voice_deadline.time.monotonic",
        clock,
    )

    return clock


@pytest.fixture
def context(clock):

    context = VoiceDeadlineContext()

    yield context

    assert context.current is None
    assert not context.is_active


def assert_inactive(context):

    assert context.current is None
    assert context.is_active is False


def format_error(error):

    return "".join(
        traceback.format_exception(
            type(error),
            error,
            error.__traceback__,
        )
    )


# --------------------------------------------------
# CONTEXT ARCHITECTURE
# --------------------------------------------------


def test_shared_context_singleton():

    from app.services.voice_deadline_context import (
        voice_deadline_context as imported_context,
    )

    assert imported_context is voice_deadline_context

    assert isinstance(
        imported_context,
        VoiceDeadlineContext,
    )


def test_initial_context_is_inactive(context):

    assert_inactive(context)


def test_inactive_checkpoint_is_safe(context):

    context.checkpoint()

    assert_inactive(context)


def test_activation_creates_deadline(context):

    with context.activate(
        timeout_seconds=60,
    ) as deadline:

        assert isinstance(
            deadline,
            VoiceDeadline,
        )

        assert context.current is deadline

        assert context.is_active is True

        assert deadline.timeout_seconds == 60.0

    assert_inactive(context)


def test_activation_starts_immediately(
    context,
    clock,
):

    with context.activate(
        timeout_seconds=60,
    ) as deadline:

        assert deadline.elapsed_seconds == 0.0

        clock.advance(10)

        assert deadline.elapsed_seconds == 10.0

        assert deadline.remaining_seconds == 50.0


def test_context_restored_after_success(context):

    with context.activate(
        timeout_seconds=60,
    ):

        context.checkpoint()

    assert_inactive(context)


def test_independent_context_instances(clock):

    first = VoiceDeadlineContext()
    second = VoiceDeadlineContext()

    with first.activate(
        timeout_seconds=60,
    ):

        assert first.is_active

        assert_inactive(second)

        with second.activate(
            timeout_seconds=30,
        ):

            assert first.is_active
            assert second.is_active

            assert first.current is not second.current

        assert_inactive(second)

        assert first.is_active

    assert_inactive(first)


# --------------------------------------------------
# CONFIGURATION VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "timeout",
    [
        None,
        True,
        False,
        "60",
        [],
        {},
        (),
        0,
        -1,
        -60,
        301,
        300.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        10 ** 400,
    ],
)
def test_invalid_timeout_rejected(
    context,
    timeout,
):

    with pytest.raises(
        VoiceConfigurationError,
    ):

        with context.activate(
            timeout_seconds=timeout,
        ):

            pytest.fail(
                "Invalid deadline was activated"
            )

    assert_inactive(context)


@pytest.mark.parametrize(
    "timeout",
    [
        0.001,
        0.1,
        1,
        30,
        60,
        120,
        300,
    ],
)
def test_valid_timeout_accepted(
    context,
    timeout,
):

    with context.activate(
        timeout_seconds=timeout,
    ) as deadline:

        assert deadline.timeout_seconds == float(
            timeout,
        )

        context.checkpoint()


def test_invalid_nested_timeout_preserves_parent(
    context,
):

    with context.activate(
        timeout_seconds=60,
    ) as parent:

        with pytest.raises(
            VoiceConfigurationError,
        ):

            with context.activate(
                timeout_seconds=0,
            ):

                pytest.fail(
                    "Invalid child was activated"
                )

        assert context.current is parent

        context.checkpoint()


# --------------------------------------------------
# SHARED EXECUTION BUDGET
# --------------------------------------------------


def test_equal_nested_timeout_reuses_parent(
    context,
):

    with context.activate(
        timeout_seconds=60,
    ) as parent:

        with context.activate(
            timeout_seconds=60,
        ) as child:

            assert child is parent

            assert context.current is parent

        assert context.current is parent


def test_longer_nested_timeout_reuses_parent(
    context,
):

    with context.activate(
        timeout_seconds=30,
    ) as parent:

        with context.activate(
            timeout_seconds=120,
        ) as child:

            assert child is parent

        assert context.current is parent


def test_nested_activation_does_not_reset_budget(
    context,
    clock,
):

    with context.activate(
        timeout_seconds=60,
    ) as parent:

        clock.advance(20)

        assert parent.remaining_seconds == 40.0

        with context.activate(
            timeout_seconds=60,
        ) as child:

            assert child is parent

            assert child.remaining_seconds == 40.0

            clock.advance(10)

            assert child.remaining_seconds == 30.0

        assert parent.remaining_seconds == 30.0


def test_nested_timeout_equal_to_remaining_budget(
    context,
    clock,
):

    with context.activate(
        timeout_seconds=60,
    ) as parent:

        clock.advance(20)

        with context.activate(
            timeout_seconds=40,
        ) as child:

            assert child is parent


def test_shorter_nested_timeout_creates_child(
    context,
):

    with context.activate(
        timeout_seconds=60,
    ) as parent:

        with context.activate(
            timeout_seconds=10,
        ) as child:

            assert child is not parent

            assert child.timeout_seconds == 10.0

            assert context.current is child

        assert context.current is parent


def test_child_budget_is_independent(
    context,
    clock,
):

    with context.activate(
        timeout_seconds=60,
    ) as parent:

        clock.advance(20)

        with context.activate(
            timeout_seconds=10,
        ) as child:

            clock.advance(5)

            assert child.remaining_seconds == 5.0

            assert parent.remaining_seconds == 35.0

        assert parent.remaining_seconds == 35.0


def test_multiple_nested_levels_restore_correctly(
    context,
):

    with context.activate(
        timeout_seconds=60,
    ) as first:

        with context.activate(
            timeout_seconds=30,
        ) as second:

            with context.activate(
                timeout_seconds=10,
            ) as third:

                assert context.current is third

                assert first is not second
                assert second is not third

            assert context.current is second

        assert context.current is first

    assert_inactive(context)


def test_longer_grandchild_reuses_limiting_deadline(
    context,
):

    with context.activate(
        timeout_seconds=60,
    ):

        with context.activate(
            timeout_seconds=20,
        ) as child:

            with context.activate(
                timeout_seconds=120,
            ) as grandchild:

                assert grandchild is child


# --------------------------------------------------
# TIMEOUT ENFORCEMENT
# --------------------------------------------------


@pytest.mark.parametrize(
    "elapsed",
    [
        0,
        1,
        30,
        59,
        59.999,
    ],
)
def test_checkpoint_before_deadline(
    context,
    clock,
    elapsed,
):

    with context.activate(
        timeout_seconds=60,
    ):

        clock.advance(elapsed)

        context.checkpoint()


@pytest.mark.parametrize(
    "elapsed",
    [
        60,
        60.001,
        61,
        120,
        300,
    ],
)
def test_checkpoint_rejects_expired_deadline(
    context,
    clock,
    elapsed,
):

    with pytest.raises(
        VoiceTimeoutError,
    ):

        with context.activate(
            timeout_seconds=60,
        ):

            clock.advance(elapsed)

            context.checkpoint()

    assert_inactive(context)


def test_successful_late_result_rejected_on_exit(
    context,
    clock,
):

    with pytest.raises(
        VoiceTimeoutError,
    ):

        with context.activate(
            timeout_seconds=60,
        ):

            clock.advance(60)

    assert_inactive(context)


def test_nested_operation_cannot_extend_parent(
    context,
    clock,
):

    with pytest.raises(
        VoiceTimeoutError,
    ):

        with context.activate(
            timeout_seconds=60,
        ):

            clock.advance(50)

            with context.activate(
                timeout_seconds=120,
            ):

                clock.advance(10)

                context.checkpoint()

    assert_inactive(context)


def test_expired_parent_rejects_new_child(
    context,
    clock,
):

    with pytest.raises(
        VoiceTimeoutError,
    ):

        with context.activate(
            timeout_seconds=60,
        ):

            clock.advance(60)

            with context.activate(
                timeout_seconds=120,
            ):

                pytest.fail(
                    "Expired parent allowed child"
                )

    assert_inactive(context)


def test_shorter_child_timeout_restores_parent(
    context,
    clock,
):

    with context.activate(
        timeout_seconds=60,
    ) as parent:

        with pytest.raises(
            VoiceTimeoutError,
        ):

            with context.activate(
                timeout_seconds=10,
            ):

                clock.advance(10)

                context.checkpoint()

        assert context.current is parent

        assert parent.remaining_seconds == 50.0

        context.checkpoint()


def test_caught_timeout_cannot_restore_expired_context(
    context,
    clock,
):

    with pytest.raises(
        VoiceTimeoutError,
    ):

        with context.activate(
            timeout_seconds=60,
        ):

            clock.advance(60)

            with pytest.raises(
                VoiceTimeoutError,
            ):

                context.checkpoint()

            assert context.is_active

    assert_inactive(context)


# --------------------------------------------------
# EXCEPTION HANDLING AND PRIVACY
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
        LookupError,
    ],
)
def test_non_expired_processing_error_preserved(
    context,
    clock,
    error_type,
):

    original = error_type(
        "Expected processing error"
    )

    with pytest.raises(
        error_type,
    ) as captured:

        with context.activate(
            timeout_seconds=60,
        ):

            clock.advance(10)

            raise original

    assert captured.value is original

    assert_inactive(context)


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
        LookupError,
    ],
)
def test_late_processing_error_becomes_timeout(
    context,
    clock,
    error_type,
):

    with pytest.raises(
        VoiceTimeoutError,
    ) as captured:

        with context.activate(
            timeout_seconds=60,
        ):

            clock.advance(60)

            raise error_type(
                "PRIVATE_FAILURE_DETAILS"
            )

    assert type(captured.value) is VoiceTimeoutError

    assert str(captured.value) == (
        "Voice processing timed out."
    )

    assert (
        "PRIVATE_FAILURE_DETAILS"
        not in format_error(captured.value)
    )

    assert captured.value.__suppress_context__

    assert_inactive(context)


def test_existing_timeout_is_sanitized(
    context,
):

    original = VoiceTimeoutError()

    original.args = (
        "PRIVATE_FAILURE_DETAILS",
    )

    with pytest.raises(
        VoiceTimeoutError,
    ) as captured:

        with context.activate(
            timeout_seconds=60,
        ):

            raise original

    assert captured.value is not original

    assert (
        "PRIVATE_FAILURE_DETAILS"
        not in str(captured.value)
    )

    assert (
        "PRIVATE_FAILURE_DETAILS"
        not in format_error(captured.value)
    )

    assert_inactive(context)


def test_nested_processing_failure_restores_parent(
    context,
):

    with context.activate(
        timeout_seconds=60,
    ) as parent:

        with pytest.raises(
            RuntimeError,
        ):

            with context.activate(
                timeout_seconds=10,
            ):

                raise RuntimeError(
                    "Expected failure"
                )

        assert context.current is parent

        context.checkpoint()


@pytest.mark.parametrize(
    "error_type",
    [
        KeyboardInterrupt,
        SystemExit,
    ],
)
def test_base_exception_restores_context(
    context,
    error_type,
):

    with pytest.raises(error_type):

        with context.activate(
            timeout_seconds=60,
        ):

            raise error_type()

    assert_inactive(context)


# --------------------------------------------------
# CLOCK INTEGRITY
# --------------------------------------------------


def test_clock_rollback_rejected(
    context,
    clock,
):

    with pytest.raises(
        VoiceConfigurationError,
    ):

        with context.activate(
            timeout_seconds=60,
        ):

            clock.advance(20)

            context.checkpoint()

            clock.set(110.0)

            context.checkpoint()

    assert_inactive(context)


def test_nested_clock_rollback_rejected(
    context,
    clock,
):

    with pytest.raises(
        VoiceConfigurationError,
    ):

        with context.activate(
            timeout_seconds=60,
        ):

            clock.advance(20)

            with context.activate(
                timeout_seconds=10,
            ):

                clock.advance(5)

                context.checkpoint()

                clock.set(124.0)

                context.checkpoint()

    assert_inactive(context)


@pytest.mark.parametrize(
    "invalid_value",
    [
        None,
        True,
        "120",
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_clock_rejected(
    context,
    clock,
    invalid_value,
):

    with pytest.raises(
        VoiceConfigurationError,
    ):

        with context.activate(
            timeout_seconds=60,
        ):

            clock.set(invalid_value)

            context.checkpoint()

    assert_inactive(context)


def test_invalid_clock_error_suppresses_private_failure(
    context,
    clock,
):

    with pytest.raises(
        VoiceConfigurationError,
    ) as captured:

        with context.activate(
            timeout_seconds=60,
        ):

            clock.set(float("nan"))

            raise RuntimeError(
                "PRIVATE_FAILURE_DETAILS"
            )

    assert (
        "PRIVATE_FAILURE_DETAILS"
        not in format_error(captured.value)
    )

    assert captured.value.__suppress_context__

    assert_inactive(context)


def test_invalid_parent_cannot_activate_child(
    context,
    clock,
):

    with pytest.raises(
        VoiceConfigurationError,
    ):

        with context.activate(
            timeout_seconds=60,
        ):

            clock.advance(20)

            context.checkpoint()

            clock.set(110.0)

            with pytest.raises(
                VoiceConfigurationError,
            ):

                context.checkpoint()

            clock.set(130.0)

            with context.activate(
                timeout_seconds=10,
            ):

                pytest.fail(
                    "Invalid parent allowed child"
                )

    assert_inactive(context)


def test_recovery_after_clock_failure(
    context,
    clock,
):

    with pytest.raises(
        VoiceConfigurationError,
    ):

        with context.activate(
            timeout_seconds=60,
        ):

            clock.set(99.0)

            context.checkpoint()

    assert_inactive(context)

    clock.set(200.0)

    with context.activate(
        timeout_seconds=60,
    ) as deadline:

        clock.advance(10)

        context.checkpoint()

        assert deadline.remaining_seconds == 50.0


# --------------------------------------------------
# THREAD ISOLATION
# --------------------------------------------------


def test_context_is_isolated_between_threads(
    context,
):

    entered = threading.Event()
    release = threading.Event()

    outcomes = []
    errors = []

    def worker():

        try:

            assert_inactive(context)

            with context.activate(
                timeout_seconds=30,
            ) as deadline:

                outcomes.append(deadline)

                entered.set()

                assert release.wait(timeout=5)

                assert context.current is deadline

                context.checkpoint()

            assert_inactive(context)

        except BaseException as error:

            errors.append(error)

        finally:

            entered.set()

    thread = threading.Thread(
        target=worker,
        daemon=True,
    )

    with context.activate(
        timeout_seconds=60,
    ) as parent:

        thread.start()

        try:

            assert entered.wait(timeout=5)

            assert not errors

            assert len(outcomes) == 1

            assert outcomes[0] is not parent

            assert context.current is parent

        finally:

            release.set()

            thread.join(timeout=5)

        assert not thread.is_alive()

        assert not errors

        assert context.current is parent

    assert_inactive(context)


def test_worker_activation_does_not_activate_main_thread(
    context,
):

    entered = threading.Event()
    release = threading.Event()

    errors = []

    def worker():

        try:

            with context.activate(
                timeout_seconds=60,
            ):

                entered.set()

                assert release.wait(timeout=5)

                assert context.is_active

            assert_inactive(context)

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

        assert_inactive(context)

        context.checkpoint()

    finally:

        release.set()

        thread.join(timeout=5)

    assert not thread.is_alive()

    assert not errors

    assert_inactive(context)


def test_worker_timeout_does_not_invalidate_main_deadline(
    context,
    clock,
):

    entered = threading.Event()
    release = threading.Event()

    outcomes = []

    def worker():

        try:

            with context.activate(
                timeout_seconds=10,
            ):

                entered.set()

                assert release.wait(timeout=5)

                context.checkpoint()

        except BaseException as error:

            outcomes.append(error)

        finally:

            outcomes.append(
                (
                    context.current,
                    context.is_active,
                )
            )

            entered.set()

    thread = threading.Thread(
        target=worker,
        daemon=True,
    )

    with context.activate(
        timeout_seconds=60,
    ) as parent:

        thread.start()

        try:

            assert entered.wait(timeout=5)

            clock.advance(10)

            context.checkpoint()

            assert parent.remaining_seconds == 50.0

        finally:

            release.set()

            thread.join(timeout=5)

        assert not thread.is_alive()

        assert len(outcomes) == 2

        assert type(
            outcomes[0],
        ) is VoiceTimeoutError

        assert outcomes[1] == (
            None,
            False,
        )

        assert context.current is parent

        context.checkpoint()


# --------------------------------------------------
# RUNTIME OWNERSHIP
# --------------------------------------------------


def test_context_does_not_acquire_runtime(context):

    assert not voice_runtime.is_busy

    with context.activate(
        timeout_seconds=60,
    ):

        assert not voice_runtime.is_busy

        assert voice_runtime.active_count == 0


def test_context_timeout_preserves_runtime_ownership(
    context,
    clock,
):

    with voice_runtime.acquire(
        max_concurrent_requests=1,
    ):

        with pytest.raises(
            VoiceTimeoutError,
        ):

            with context.activate(
                timeout_seconds=60,
            ):

                clock.advance(60)

                context.checkpoint()

        assert_inactive(context)

        assert voice_runtime.is_busy

        assert voice_runtime.active_count == 1

        assert voice_runtime.owned_by_current_thread

    assert not voice_runtime.is_busy

    assert voice_runtime.active_count == 0


def test_clock_failure_preserves_runtime_ownership(
    context,
    clock,
):

    with voice_runtime.acquire(
        max_concurrent_requests=1,
    ):

        with pytest.raises(
            VoiceConfigurationError,
        ):

            with context.activate(
                timeout_seconds=60,
            ):

                clock.set(99.0)

                context.checkpoint()

        assert_inactive(context)

        assert voice_runtime.is_busy

        assert voice_runtime.owned_by_current_thread

    assert not voice_runtime.is_busy

    assert voice_runtime.active_count == 0


# --------------------------------------------------
# EXECUTION RECOVERY
# --------------------------------------------------


def test_fresh_context_recovers_after_timeout(
    context,
    clock,
):

    with pytest.raises(
        VoiceTimeoutError,
    ):

        with context.activate(
            timeout_seconds=60,
        ):

            clock.advance(60)

            context.checkpoint()

    assert_inactive(context)

    with context.activate(
        timeout_seconds=60,
    ) as deadline:

        assert deadline.remaining_seconds == 60.0

        clock.advance(10)

        context.checkpoint()

        assert deadline.remaining_seconds == 50.0


def test_fresh_context_recovers_after_processing_error(
    context,
):

    with pytest.raises(
        RuntimeError,
    ):

        with context.activate(
            timeout_seconds=60,
        ):

            raise RuntimeError(
                "Expected failure"
            )

    assert_inactive(context)

    with context.activate(
        timeout_seconds=60,
    ):

        context.checkpoint()


def test_repeated_context_activation_has_no_leaks(
    context,
    clock,
):

    for _ in range(20):

        with context.activate(
            timeout_seconds=60,
        ):

            clock.advance(1)

            with context.activate(
                timeout_seconds=10,
            ):

                context.checkpoint()

        assert_inactive(context)
