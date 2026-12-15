
"""
MADHU Voice AI shared execution deadline context.

Shares execution budgets across nested synchronous
service and provider operations.

All active parent deadlines remain enforced.

Deadline ownership is isolated between threads.

No speech recognition engines are imported.
"""

from contextlib import contextmanager
from threading import local
from typing import Iterator, Optional, Tuple
from app.core.voice_exceptions import (
    VoiceConfigurationError,
    VoiceTimeoutError,
)
from app.services.voice_deadline import VoiceDeadline
class VoiceDeadlineContext:
    """
    Manage thread-local execution deadlines.

    Nested operations cannot bypass or extend
    any active parent deadline.
    """

    def __init__(self) -> None:

        self._thread_state = local()

    def _get_deadlines(
        self,
    ) -> Tuple[VoiceDeadline, ...]:

        return getattr(
            self._thread_state,
            "deadlines",
            (),
        )

    @property
    def current(self) -> Optional[VoiceDeadline]:

        deadlines = self._get_deadlines()

        if not deadlines:
            return None

        return deadlines[-1]

    @property
    def is_active(self) -> bool:

        return bool(self._get_deadlines())

    def checkpoint(self) -> None:
        """
        Enforce every active deadline, including
        deadlines inherited from parent operations.
        """

        for deadline in self._get_deadlines():

            deadline.checkpoint()



    @contextmanager
    def activate(
        self,
        *,
        timeout_seconds: float,
    ) -> Iterator[VoiceDeadline]:
        """
        Activate a cooperative execution deadline.

        Nested operations cannot extend parent deadlines.
        Failed operations are checked for expiration.

        Internal exception details are suppressed when
        a deadline error supersedes a processing error.

        Thread-local state is restored on every exit.
        """

        requested_timeout = VoiceDeadline._validate_timeout(
            timeout_seconds,
        )

        previous_deadlines = self._get_deadlines()

        self.checkpoint()

        if previous_deadlines:
            limiting_deadline = min(
                previous_deadlines,
                key=lambda item: item.remaining_seconds,
            )

            if requested_timeout >= limiting_deadline.remaining_seconds:
                deadline = limiting_deadline
            else:
                deadline = VoiceDeadline(requested_timeout)
        else:
            deadline = VoiceDeadline(requested_timeout)

        self._thread_state.deadlines = (
            previous_deadlines + (deadline,)
        )

        try:
            self.checkpoint()

            try:
                yield deadline

            except VoiceTimeoutError:
                raise VoiceTimeoutError() from None

            except Exception:
                try:
                    self.checkpoint()

                except VoiceTimeoutError:
                    raise VoiceTimeoutError() from None

                except VoiceConfigurationError:
                    raise VoiceConfigurationError() from None

                raise

            else:
                self.checkpoint()

        finally:
            self._thread_state.deadlines = previous_deadlines

# --------------------------------------------------
# SHARED DEADLINE CONTEXT
# --------------------------------------------------


voice_deadline_context = VoiceDeadlineContext()
