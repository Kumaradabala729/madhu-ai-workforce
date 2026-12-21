import asyncio
import threading

from concurrent.futures import ThreadPoolExecutor

import pytest

from app.services.customer_voice_capacity import (
    CustomerVoiceCapacity,
    CustomerVoiceCapacityError,
)


def test_capacity_acquisition():

    capacity = CustomerVoiceCapacity()

    with capacity.acquire():
        pass

    with capacity.acquire():
        pass


def test_nested_acquisition_rejected():

    capacity = CustomerVoiceCapacity()

    with capacity.acquire():

        with pytest.raises(CustomerVoiceCapacityError):

            with capacity.acquire():
                pytest.fail("Unexpected acquisition")


def test_exception_releases_capacity():

    capacity = CustomerVoiceCapacity()

    with pytest.raises(RuntimeError):

        with capacity.acquire():

            raise RuntimeError("Request failed")

    with capacity.acquire():
        pass


def test_concurrent_thread_rejected():

    capacity = CustomerVoiceCapacity()

    def compete():

        with pytest.raises(CustomerVoiceCapacityError):

            with capacity.acquire():
                pytest.fail("Concurrent acquisition")

        return True

    with ThreadPoolExecutor(max_workers=1) as executor:

        with capacity.acquire():

            assert executor.submit(compete).result(
                timeout=5
            ) is True


def test_concurrent_requests_have_single_owner():

    capacity = CustomerVoiceCapacity()

    barrier = threading.Barrier(8)

    def compete():

        try:

            with capacity.acquire():

                barrier.wait(timeout=5)

                return True

        except CustomerVoiceCapacityError:

            barrier.wait(timeout=5)

            return False

    with ThreadPoolExecutor(max_workers=8) as executor:

        results = list(
            executor.map(
                lambda _: compete(),
                range(8),
            )
        )

    assert results.count(True) == 1
    assert results.count(False) == 7


def test_async_cancellation_releases_capacity():

    capacity = CustomerVoiceCapacity()

    async def scenario():

        entered = asyncio.Event()

        async def request():

            with capacity.acquire():

                entered.set()

                await asyncio.Event().wait()

        task = asyncio.create_task(request())

        await entered.wait()

        task.cancel()

        with pytest.raises(asyncio.CancelledError):

            await task

        with capacity.acquire():
            pass

    asyncio.run(scenario())


def test_capacity_reusable_after_rejection():

    capacity = CustomerVoiceCapacity()

    for _ in range(100):

        with capacity.acquire():

            with pytest.raises(CustomerVoiceCapacityError):

                with capacity.acquire():
                    pass

    with capacity.acquire():
        pass
