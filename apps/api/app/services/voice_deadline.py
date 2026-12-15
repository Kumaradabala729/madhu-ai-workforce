
"""
MADHU Voice AI execution deadline management.

Uses a monotonic clock to measure elapsed execution time.

Provides cooperative deadline enforcement without
interrupting native speech recognition operations.

Rejects invalid clock progression and prevents
expired deadlines from becoming active again.

No speech recognition engines are imported.
"""

import math
import time

from typing import Callable, Optional

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceTimeoutError,
)


# --------------------------------------------------
# DEADLINE CONFIGURATION
# --------------------------------------------------


MAX_TIMEOUT_SECONDS = 300.0


# --------------------------------------------------
# EXECUTION DEADLINE
# --------------------------------------------------


class VoiceDeadline:
    """
    Track a bounded voice execution deadline.

    The deadline begins immediately upon construction.

    Clock readings must remain finite and non-decreasing.

    Invalid clock progression permanently invalidates
    the current deadline.

    Checkpoints raise VoiceTimeoutError when the
    configured execution budget has been exhausted.

    This controller does not terminate running native
    operations or release runtime concurrency locks.

    Deadline instances are intended for synchronous,
    thread-local execution.
    """

    def __init__(
        self,
        timeout_seconds: float,
        *,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:

        self._timeout_seconds = (
            self._validate_timeout(
                timeout_seconds,
            )
        )

        if clock is not None and not callable(clock):

            raise VoiceConfigurationError()

        self._clock = (
            clock
            if clock is not None
            else time.monotonic
        )

        self._clock_invalid = False

        self._started_at = self._read_clock()

        self._last_observed_at = self._started_at

        self._expires_at = (
            self._started_at
            + self._timeout_seconds
        )

        if not math.isfinite(self._expires_at):

            raise VoiceConfigurationError()

        if self._expires_at <= self._started_at:

            raise VoiceConfigurationError()

    # --------------------------------------------------
    # CONFIGURATION VALIDATION
    # --------------------------------------------------

    @staticmethod
    def _validate_timeout(
        timeout_seconds: float,
    ) -> float:

        if type(timeout_seconds) not in (int, float):

            raise VoiceConfigurationError()

        if not (
            0 < timeout_seconds <= MAX_TIMEOUT_SECONDS
        ):

            raise VoiceConfigurationError()

        return float(timeout_seconds)

    # --------------------------------------------------
    # CLOCK VALIDATION
    # --------------------------------------------------

    def _read_clock(self) -> float:

        try:

            value = self._clock()

            if type(value) not in (int, float):

                raise VoiceConfigurationError()

            value = float(value)

            if not math.isfinite(value):

                raise VoiceConfigurationError()

            return value

        except Exception:

            raise VoiceConfigurationError() from None

    def _current_time(self) -> float:
        """
        Read and validate monotonic clock progression.

        A clock failure permanently invalidates this
        deadline instance.

        Recovery requires a fresh deadline.
        """

        if self._clock_invalid:

            raise VoiceConfigurationError() from None

        try:

            current = self._read_clock()

            if current < self._last_observed_at:

                raise VoiceConfigurationError()

            elapsed = current - self._started_at

            if not math.isfinite(elapsed):

                raise VoiceConfigurationError()

            self._last_observed_at = current

            return current

        except Exception:

            self._clock_invalid = True

            raise VoiceConfigurationError() from None

    # --------------------------------------------------
    # DEADLINE INSPECTION
    # --------------------------------------------------

    @property
    def timeout_seconds(self) -> float:
        """Return the original execution budget."""

        return self._timeout_seconds

    @property
    def elapsed_seconds(self) -> float:
        """Return elapsed execution time."""

        return (
            self._current_time()
            - self._started_at
        )

    @property
    def remaining_seconds(self) -> float:
        """Return the remaining execution budget."""

        return max(
            0.0,
            self._expires_at - self._current_time(),
        )

    @property
    def is_expired(self) -> bool:
        """Return whether the deadline has expired."""

        return (
            self._current_time()
            >= self._expires_at
        )

    # --------------------------------------------------
    # DEADLINE ENFORCEMENT
    # --------------------------------------------------

    def checkpoint(self) -> None:
        """
        Reject execution after the deadline expires.

        Reject execution if clock integrity has failed.

        This method must be called at safe execution
        boundaries by the service or provider.
        """

        if self.is_expired:

            raise VoiceTimeoutError() from None
