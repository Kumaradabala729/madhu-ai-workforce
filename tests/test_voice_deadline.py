
"""
Permanent unit tests for MADHU Voice AI deadlines.

Verifies configuration validation, monotonic clock
integrity, timeout boundaries, exception privacy,
permanent invalidation and execution recovery.

All tests use deterministic clocks.

No real speech engines, network connections,
database operations or waiting are required.
"""

import traceback

import pytest

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceTimeoutError,
)

from app.services.voice_deadline import (
    MAX_TIMEOUT_SECONDS,
    VoiceDeadline,
)


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


class FakeClock:

    def __init__(self, current=100.0):

        self.current = current
        self.error = None
        self.read_count = 0

    def __call__(self):

        self.read_count += 1

        if self.error is not None:

            raise self.error

        return self.current

    def advance(self, seconds):

        self.current += seconds


@pytest.fixture
def clock():

    return FakeClock()


@pytest.fixture
def deadline(clock):

    return VoiceDeadline(
        60.0,
        clock=clock,
    )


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
        -60.0,
        300.01,
        301,
        float("nan"),
        float("inf"),
        float("-inf"),
        10 ** 400,
    ],
)
def test_invalid_timeout_rejected(timeout):

    with pytest.raises(VoiceConfigurationError):

        VoiceDeadline(
            timeout,
            clock=FakeClock(),
        )


@pytest.mark.parametrize(
    "timeout",
    [
        0.001,
        0.1,
        1,
        30,
        60,
        120,
        299.99,
        300,
    ],
)
def test_valid_timeout_accepted(timeout):

    deadline = VoiceDeadline(
        timeout,
        clock=FakeClock(),
    )

    assert deadline.timeout_seconds == float(timeout)


def test_maximum_timeout_constant():

    assert MAX_TIMEOUT_SECONDS == 300.0


@pytest.mark.parametrize(
    "invalid_clock",
    [
        True,
        False,
        100,
        "clock",
        [],
        {},
    ],
)
def test_non_callable_clock_rejected(invalid_clock):

    with pytest.raises(VoiceConfigurationError):

        VoiceDeadline(
            60,
            clock=invalid_clock,
        )


def test_default_monotonic_clock(monkeypatch):

    clock = FakeClock()

    monkeypatch.setattr(
        "app.services.voice_deadline.time.monotonic",
        clock,
    )

    deadline = VoiceDeadline(60)

    clock.advance(10)

    assert deadline.elapsed_seconds == 10.0
    assert deadline.remaining_seconds == 50.0


def test_deadline_begins_at_construction(clock):

    deadline = VoiceDeadline(
        60,
        clock=clock,
    )

    clock.advance(15)

    assert deadline.elapsed_seconds == 15.0
    assert deadline.remaining_seconds == 45.0


def test_unrepresentable_deadline_rejected():

    with pytest.raises(VoiceConfigurationError):

        VoiceDeadline(
            60,
            clock=FakeClock(1e308),
        )


# --------------------------------------------------
# INITIAL CLOCK VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "invalid_value",
    [
        None,
        True,
        False,
        "100",
        [],
        {},
        (),
        float("nan"),
        float("inf"),
        float("-inf"),
        10 ** 400,
    ],
)
def test_invalid_initial_clock_rejected(invalid_value):

    with pytest.raises(VoiceConfigurationError):

        VoiceDeadline(
            60,
            clock=FakeClock(invalid_value),
        )


@pytest.mark.parametrize(
    "initial_value",
    [
        -100.0,
        0.0,
        100,
        100.5,
    ],
)
def test_valid_initial_clock_accepted(initial_value):

    deadline = VoiceDeadline(
        60,
        clock=FakeClock(initial_value),
    )

    assert deadline.elapsed_seconds == 0.0
    assert deadline.remaining_seconds == 60.0
    assert not deadline.is_expired


def test_initial_clock_exception_sanitized():

    clock = FakeClock()

    clock.error = RuntimeError(
        "PRIVATE_CLOCK_DETAILS"
    )

    with pytest.raises(
        VoiceConfigurationError,
    ) as captured:

        VoiceDeadline(
            60,
            clock=clock,
        )

    assert (
        "PRIVATE_CLOCK_DETAILS"
        not in str(captured.value)
    )

    formatted = "".join(
        traceback.format_exception(
            type(captured.value),
            captured.value,
            captured.value.__traceback__,
        )
    )

    assert "PRIVATE_CLOCK_DETAILS" not in formatted


# --------------------------------------------------
# DEADLINE INSPECTION
# --------------------------------------------------


def test_original_timeout_preserved(deadline, clock):

    clock.advance(20)

    assert deadline.timeout_seconds == 60.0


def test_initial_elapsed_time(deadline):

    assert deadline.elapsed_seconds == 0.0


def test_initial_remaining_time(deadline):

    assert deadline.remaining_seconds == 60.0


def test_initial_deadline_not_expired(deadline):

    assert not deadline.is_expired


@pytest.mark.parametrize(
    "elapsed",
    [
        0,
        1,
        10,
        20,
        30,
        59,
        59.5,
    ],
)
def test_elapsed_time_progression(
    deadline,
    clock,
    elapsed,
):

    clock.advance(elapsed)

    assert deadline.elapsed_seconds == pytest.approx(
        elapsed,
    )

    assert deadline.remaining_seconds == pytest.approx(
        60 - elapsed,
    )

    assert not deadline.is_expired

    deadline.checkpoint()


def test_equal_consecutive_clock_readings(
    deadline,
    clock,
):

    clock.advance(20)

    for _ in range(20):

        assert deadline.elapsed_seconds == 20.0
        assert deadline.remaining_seconds == 40.0

        deadline.checkpoint()


def test_remaining_budget_never_increases(
    deadline,
    clock,
):

    previous = deadline.remaining_seconds

    for increment in (1, 2, 5, 10, 20, 30):

        clock.advance(increment)

        remaining = deadline.remaining_seconds

        assert remaining <= previous

        previous = remaining


# --------------------------------------------------
# TIMEOUT BOUNDARIES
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
    deadline,
    clock,
    elapsed,
):

    clock.advance(elapsed)

    deadline.checkpoint()


@pytest.mark.parametrize(
    "elapsed",
    [
        60,
        60.001,
        61,
        120,
        300,
        1000,
    ],
)
def test_checkpoint_at_or_after_deadline(
    deadline,
    clock,
    elapsed,
):

    clock.advance(elapsed)

    assert deadline.is_expired
    assert deadline.remaining_seconds == 0.0

    with pytest.raises(VoiceTimeoutError):

        deadline.checkpoint()


def test_timeout_exception_has_exact_type(
    deadline,
    clock,
):

    clock.advance(60)

    with pytest.raises(
        VoiceTimeoutError,
    ) as captured:

        deadline.checkpoint()

    assert type(captured.value) is VoiceTimeoutError

    assert str(captured.value) == (
        "Voice processing timed out."
    )


def test_repeated_expired_checkpoints(
    deadline,
    clock,
):

    clock.advance(60)

    for _ in range(5):

        with pytest.raises(VoiceTimeoutError):

            deadline.checkpoint()

        clock.advance(1)


def test_elapsed_time_continues_after_expiration(
    deadline,
    clock,
):

    clock.advance(120)

    assert deadline.elapsed_seconds == 120.0
    assert deadline.remaining_seconds == 0.0


def test_extreme_forward_clock_reading(
    deadline,
    clock,
):

    clock.current = 1e308

    assert deadline.is_expired
    assert deadline.remaining_seconds == 0.0

    with pytest.raises(VoiceTimeoutError):

        deadline.checkpoint()


# --------------------------------------------------
# CLOCK ROLLBACK PROTECTION
# --------------------------------------------------


def test_clock_rollback_before_start_rejected(
    deadline,
    clock,
):

    clock.current = 99.0

    with pytest.raises(VoiceConfigurationError):

        deadline.checkpoint()


def test_clock_rollback_after_progress_rejected(
    deadline,
    clock,
):

    clock.advance(20)

    assert deadline.remaining_seconds == 40.0

    clock.current = 110.0

    with pytest.raises(VoiceConfigurationError):

        deadline.checkpoint()


@pytest.mark.parametrize(
    "attribute",
    [
        "elapsed_seconds",
        "remaining_seconds",
        "is_expired",
    ],
)
def test_rollback_detected_by_all_inspection_properties(
    deadline,
    clock,
    attribute,
):

    clock.advance(20)

    getattr(deadline, attribute)

    clock.current = 119.0

    with pytest.raises(VoiceConfigurationError):

        getattr(deadline, attribute)


def test_expired_deadline_cannot_become_active(
    deadline,
    clock,
):

    clock.advance(60)

    assert deadline.is_expired

    clock.current = 150.0

    with pytest.raises(VoiceConfigurationError):

        assert deadline.is_expired


def test_clock_rollback_permanently_invalidates_deadline(
    deadline,
    clock,
):

    clock.advance(20)

    deadline.checkpoint()

    clock.current = 110.0

    with pytest.raises(VoiceConfigurationError):

        deadline.checkpoint()

    clock.current = 130.0

    with pytest.raises(VoiceConfigurationError):

        deadline.checkpoint()


def test_invalidated_deadline_rejects_all_operations(
    deadline,
    clock,
):

    clock.advance(20)

    deadline.checkpoint()

    clock.current = 110.0

    with pytest.raises(VoiceConfigurationError):

        deadline.checkpoint()

    clock.current = 140.0

    for operation in (
        lambda: deadline.elapsed_seconds,
        lambda: deadline.remaining_seconds,
        lambda: deadline.is_expired,
        deadline.checkpoint,
    ):

        with pytest.raises(VoiceConfigurationError):

            operation()

    assert deadline.timeout_seconds == 60.0


def test_invalidated_deadline_does_not_read_clock_again(
    deadline,
    clock,
):

    clock.current = 99.0

    with pytest.raises(VoiceConfigurationError):

        deadline.checkpoint()

    previous_reads = clock.read_count

    clock.current = 150.0

    for _ in range(5):

        with pytest.raises(VoiceConfigurationError):

            deadline.checkpoint()

    assert clock.read_count == previous_reads


# --------------------------------------------------
# INVALID CLOCK VALUES DURING EXECUTION
# --------------------------------------------------


@pytest.mark.parametrize(
    "invalid_value",
    [
        None,
        True,
        False,
        "120",
        [],
        {},
        (),
        float("nan"),
        float("inf"),
        float("-inf"),
        10 ** 400,
    ],
)
def test_invalid_runtime_clock_rejected(
    deadline,
    clock,
    invalid_value,
):

    clock.current = invalid_value

    with pytest.raises(VoiceConfigurationError):

        deadline.checkpoint()


@pytest.mark.parametrize(
    "invalid_value",
    [
        None,
        True,
        False,
        "120",
        [],
        {},
        (),
        float("nan"),
        float("inf"),
        float("-inf"),
        10 ** 400,
    ],
)
def test_invalid_runtime_clock_failure_is_permanent(
    deadline,
    clock,
    invalid_value,
):

    clock.current = invalid_value

    with pytest.raises(VoiceConfigurationError):

        deadline.checkpoint()

    clock.current = 120.0

    with pytest.raises(VoiceConfigurationError):

        deadline.checkpoint()


# --------------------------------------------------
# CLOCK EXCEPTION PRIVACY
# --------------------------------------------------


@pytest.mark.parametrize(
    "error_type",
    [
        RuntimeError,
        ValueError,
        TypeError,
        OSError,
        OverflowError,
    ],
)
def test_runtime_clock_exception_sanitized(
    deadline,
    clock,
    error_type,
):

    clock.error = error_type(
        "PRIVATE_CLOCK_DETAILS"
    )

    with pytest.raises(
        VoiceConfigurationError,
    ) as captured:

        deadline.checkpoint()

    assert type(captured.value) is VoiceConfigurationError

    assert (
        "PRIVATE_CLOCK_DETAILS"
        not in str(captured.value)
    )

    formatted = "".join(
        traceback.format_exception(
            type(captured.value),
            captured.value,
            captured.value.__traceback__,
        )
    )

    assert "PRIVATE_CLOCK_DETAILS" not in formatted

    assert captured.value.__suppress_context__ is True


def test_clock_exception_permanently_invalidates_deadline(
    deadline,
    clock,
):

    clock.error = RuntimeError(
        "PRIVATE_CLOCK_DETAILS"
    )

    with pytest.raises(VoiceConfigurationError):

        deadline.checkpoint()

    clock.error = None
    clock.current = 120.0

    with pytest.raises(VoiceConfigurationError):

        deadline.checkpoint()


# --------------------------------------------------
# DEADLINE RECOVERY AND ISOLATION
# --------------------------------------------------


def test_fresh_deadline_recovers_after_clock_rollback(
    deadline,
    clock,
):

    clock.current = 99.0

    with pytest.raises(VoiceConfigurationError):

        deadline.checkpoint()

    clock.current = 200.0

    recovered = VoiceDeadline(
        60,
        clock=clock,
    )

    clock.advance(10)

    recovered.checkpoint()

    assert recovered.remaining_seconds == 50.0

    with pytest.raises(VoiceConfigurationError):

        deadline.checkpoint()


def test_fresh_deadline_recovers_after_timeout(
    deadline,
    clock,
):

    clock.advance(60)

    with pytest.raises(VoiceTimeoutError):

        deadline.checkpoint()

    recovered = VoiceDeadline(
        60,
        clock=clock,
    )

    assert recovered.remaining_seconds == 60.0

    recovered.checkpoint()

    with pytest.raises(VoiceTimeoutError):

        deadline.checkpoint()


def test_independent_deadlines_do_not_share_state():

    first_clock = FakeClock()
    second_clock = FakeClock()

    first = VoiceDeadline(
        60,
        clock=first_clock,
    )

    second = VoiceDeadline(
        30,
        clock=second_clock,
    )

    first_clock.advance(60)

    with pytest.raises(VoiceTimeoutError):

        first.checkpoint()

    assert second.remaining_seconds == 30.0

    second.checkpoint()


def test_invalid_deadline_does_not_invalidate_another():

    first_clock = FakeClock()
    second_clock = FakeClock()

    first = VoiceDeadline(
        60,
        clock=first_clock,
    )

    second = VoiceDeadline(
        60,
        clock=second_clock,
    )

    first_clock.current = 99.0

    with pytest.raises(VoiceConfigurationError):

        first.checkpoint()

    second_clock.advance(10)

    second.checkpoint()

    assert second.remaining_seconds == 50.0


def test_inspection_does_not_reset_execution_budget(
    deadline,
    clock,
):

    clock.advance(20)

    assert deadline.elapsed_seconds == 20.0
    assert deadline.remaining_seconds == 40.0
    assert not deadline.is_expired

    clock.advance(40)

    with pytest.raises(VoiceTimeoutError):

        deadline.checkpoint()
