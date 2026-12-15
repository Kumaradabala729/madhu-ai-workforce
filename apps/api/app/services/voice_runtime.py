
"""
MADHU Voice AI runtime resource protection.

Provides process-wide concurrency control for synchronous
speech recognition operations.

Nested acquisitions by the owning thread are supported
so that a transcription service can invoke a concrete
provider without acquiring the shared lock twice.

No speech recognition engines are imported or initialized.
"""

from contextlib import contextmanager
from threading import Lock, local
from typing import Iterator

from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceResourceBusyError,
)


# --------------------------------------------------
# RUNTIME RESOURCE LIMITS
# --------------------------------------------------


MAX_ACTIVE_TRANSCRIPTIONS = 1


# --------------------------------------------------
# PROCESS-WIDE CONCURRENCY CONTROLLER
# --------------------------------------------------


class VoiceRuntimeController:
    """
    Control synchronous voice execution within one process.

    Only one thread may own the controller at a time.

    Nested acquisitions by the same thread are permitted.
    Other threads are rejected immediately.

    The controller does not terminate native inference
    or enforce execution deadlines.
    """

    def __init__(self) -> None:

        self._lock = Lock()

        self._thread_state = local()


    # --------------------------------------------------
    # OWNERSHIP INSPECTION
    # --------------------------------------------------


    def _get_depth(self) -> int:

        return getattr(
            self._thread_state,
            "depth",
            0,
        )


    @property
    def is_busy(self) -> bool:
        """Return an instantaneous runtime busy status."""

        return self._lock.locked()


    @property
    def active_count(self) -> int:
        """Return the number of occupied execution slots."""

        return int(self._lock.locked())


    @property
    def owned_by_current_thread(self) -> bool:
        """Check ownership for the calling thread."""

        return self._get_depth() > 0


    # --------------------------------------------------
    # CONFIGURATION VALIDATION
    # --------------------------------------------------


    @staticmethod
    def _validate_limit(
        max_concurrent_requests: int,
    ) -> None:

        if type(max_concurrent_requests) is not int:

            raise VoiceConfigurationError()

        if (
            max_concurrent_requests
            != MAX_ACTIVE_TRANSCRIPTIONS
        ):

            raise VoiceConfigurationError()


    # --------------------------------------------------
    # GUARDED EXECUTION
    # --------------------------------------------------


    @contextmanager
    def acquire(
        self,
        *,
        max_concurrent_requests: int = 1,
    ) -> Iterator[None]:
        """
        Acquire a runtime execution slot.

        Raises VoiceResourceBusyError immediately when
        another thread owns the runtime.

        Nested acquisition by the current owner does
        not consume an additional execution slot.

        The outermost acquisition releases the lock
        after execution completes or raises an error.
        """

        self._validate_limit(
            max_concurrent_requests,
        )

        current_depth = self._get_depth()

        # Allow nested synchronous execution by the
        # thread that already owns the runtime.
        if current_depth > 0:

            self._thread_state.depth = (
                current_depth + 1
            )

            try:

                yield

            finally:

                self._thread_state.depth = (
                    current_depth
                )

            return

        # Reject competing threads without waiting.
        if not self._lock.acquire(
            blocking=False,
        ):

            raise VoiceResourceBusyError()

        try:

            self._thread_state.depth = 1

            yield

        finally:

            try:

                self._thread_state.depth = 0

            finally:

                self._lock.release()


# --------------------------------------------------
# SHARED PROCESS RUNTIME
# --------------------------------------------------


voice_runtime = VoiceRuntimeController()
