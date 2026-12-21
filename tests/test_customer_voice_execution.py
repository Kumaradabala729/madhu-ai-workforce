import asyncio
import threading

import pytest

from app.services.customer_voice_execution import (
    execute_customer_voice_work,
)

from app.services.customer_voice_capacity import (
    CustomerVoiceCapacity,
    CustomerVoiceCapacityError,
)


def test_successful_execution():

    async def scenario():

        result = await execute_customer_voice_work(
            lambda value: value + 1,
            10,
        )

        assert result == 11

    asyncio.run(scenario())


def test_keyword_arguments():

    async def scenario():

        result = await execute_customer_voice_work(
            lambda *, value: value,
            value=25,
        )

        assert result == 25

    asyncio.run(scenario())


def test_worker_exception():

    def fail():
        raise RuntimeError("Worker failed")

    async def scenario():

        with pytest.raises(RuntimeError):

            await execute_customer_voice_work(fail)

    asyncio.run(scenario())


@pytest.mark.parametrize("repeat_cancel", [False, True])
def test_cancelled_request_retains_capacity(repeat_cancel):

    capacity = CustomerVoiceCapacity()

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def work():

        started.set()

        try:

            if not release.wait(timeout=10):
                raise RuntimeError("Test worker timed out")

        finally:

            finished.set()

    async def scenario():

        async def request():

            with capacity.acquire():

                await execute_customer_voice_work(work)

        task = asyncio.create_task(request())

        try:

            for _ in range(500):

                if started.is_set():
                    break

                await asyncio.sleep(0.01)

            assert started.is_set()

            task.cancel()

            await asyncio.sleep(0.05)

            if repeat_cancel:

                task.cancel()

                await asyncio.sleep(0.05)

            assert not task.done()
            assert not finished.is_set()

            with pytest.raises(CustomerVoiceCapacityError):

                with capacity.acquire():
                    pytest.fail("Capacity released early")

        finally:

            release.set()

            with pytest.raises(asyncio.CancelledError):

                await asyncio.wait_for(task, timeout=5)

        assert finished.is_set()

        with capacity.acquire():
            pass

    asyncio.run(scenario())


def test_invalid_execution_function():

    async def scenario():

        with pytest.raises(TypeError):

            await execute_customer_voice_work(None)

    asyncio.run(scenario())


def test_context_variables_propagated():

    from contextvars import ContextVar

    marker = ContextVar(
        "execution_marker",
        default=None,
    )

    async def scenario():

        token = marker.set("trusted-context")

        try:

            result = await execute_customer_voice_work(
                marker.get
            )

            assert result == "trusted-context"

        finally:

            marker.reset(token)

    asyncio.run(scenario())


def test_anyio_cancellation_retains_capacity():

    import anyio

    capacity = CustomerVoiceCapacity()

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def work():

        started.set()

        try:

            if not release.wait(timeout=5):
                raise RuntimeError("Worker timed out")

        finally:

            finished.set()

    async def scenario():

        scope_ready = anyio.Event()
        request_finished = anyio.Event()

        scopes = []

        async def request():

            try:

                with anyio.CancelScope() as scope:

                    scopes.append(scope)

                    scope_ready.set()

                    with capacity.acquire():

                        await execute_customer_voice_work(
                            work
                        )

                        pytest.fail(
                            "Cancelled request returned a result"
                        )

            finally:

                request_finished.set()

        async with anyio.create_task_group() as group:

            group.start_soon(request)

            try:

                with anyio.fail_after(3):

                    await scope_ready.wait()

                    while not started.is_set():

                        await anyio.sleep(0.01)

                scopes[0].cancel()

                await anyio.sleep(0.05)

                assert not request_finished.is_set()
                assert not finished.is_set()

                with pytest.raises(CustomerVoiceCapacityError):

                    with capacity.acquire():

                        pytest.fail("Capacity released early")

            finally:

                release.set()

            with anyio.fail_after(3):

                await request_finished.wait()

            assert finished.is_set()

            with capacity.acquire():

                pass

    anyio.run(scenario)


def test_cancelled_scope_does_not_submit_work():

    import anyio

    from unittest.mock import Mock

    work = Mock()

    async def scenario():

        with anyio.CancelScope() as scope:

            scope.cancel()

            await execute_customer_voice_work(work)

            pytest.fail(
                "Cancelled operation unexpectedly executed"
            )

        work.assert_not_called()

    anyio.run(scenario)


def test_cancelled_worker_exception_is_not_returned():

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def work():

        started.set()

        try:

            if not release.wait(timeout=5):
                raise RuntimeError("Worker timed out")

            raise RuntimeError("Internal worker failure")

        finally:

            finished.set()

    async def scenario():

        task = asyncio.create_task(
            execute_customer_voice_work(work)
        )

        try:

            for _ in range(300):

                if started.is_set():
                    break

                await asyncio.sleep(0.01)

            assert started.is_set()

            task.cancel()

            await asyncio.sleep(0.05)

            assert not task.done()

        finally:

            release.set()

        with pytest.raises(asyncio.CancelledError):

            await asyncio.wait_for(
                task,
                timeout=3,
            )

        assert finished.is_set()

    asyncio.run(scenario())
