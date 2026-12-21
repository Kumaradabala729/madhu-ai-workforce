"""Process-wide customer voice request capacity."""

from contextlib import contextmanager
from threading import BoundedSemaphore


class CustomerVoiceCapacityError(Exception):

    def __init__(self):

        super().__init__(
            "Customer voice service is busy."
        )


class CustomerVoiceCapacity:

    def __init__(self, *, limit=1):

        if type(limit) is not int or not 1 <= limit <= 16:

            raise ValueError("Invalid customer voice capacity")

        self._semaphore = BoundedSemaphore(limit)

    @contextmanager
    def acquire(self):

        acquired = self._semaphore.acquire(
            blocking=False
        )

        if not acquired:

            raise CustomerVoiceCapacityError()

        try:

            yield

        finally:

            self._semaphore.release()


customer_voice_capacity = CustomerVoiceCapacity()

customer_voice_admission_capacity = CustomerVoiceCapacity(
    limit=2
)
