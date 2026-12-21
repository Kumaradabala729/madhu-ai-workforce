"""Cancellation-safe execution of synchronous voice work."""

import asyncio

from contextvars import copy_context
from functools import partial

import anyio


async def execute_customer_voice_work(
    function,
    *args,
    **kwargs,
):

    if not callable(function):
        raise TypeError("Invalid voice execution function")

    await anyio.lowlevel.checkpoint_if_cancelled()

    loop = asyncio.get_running_loop()

    context = copy_context()

    operation = partial(
        context.run,
        function,
        *args,
        **kwargs,
    )

    future = loop.run_in_executor(
        None,
        operation,
    )

    cancelled = False

    with anyio.CancelScope(shield=True):

        while True:

            try:

                result = await asyncio.shield(future)

            except asyncio.CancelledError:

                cancelled = True

                if future.done():

                    if not future.cancelled():
                        future.exception()

                    raise

                continue

            except Exception:

                if cancelled:
                    raise asyncio.CancelledError() from None

                await anyio.lowlevel.checkpoint_if_cancelled()

                raise

            break

    if cancelled:
        raise asyncio.CancelledError()

    await anyio.lowlevel.checkpoint_if_cancelled()

    return result
