"""Bounded customer voice audio ingestion."""

import asyncio
import re

from typing import Optional

from starlette.requests import Request, ClientDisconnect


MAX_ALLOWED_BYTES = 25 * 1024 * 1024


class CustomerUploadError(Exception):

    status_code = 400
    message = "Invalid audio upload."

    def __init__(self):

        super().__init__(self.message)


class CustomerUploadTooLargeError(CustomerUploadError):

    status_code = 413
    message = "Audio upload exceeds the permitted size."


class CustomerUploadFormatError(CustomerUploadError):

    status_code = 415
    message = "Only WAV audio uploads are supported."


class CustomerUploadTimeoutError(CustomerUploadError):

    status_code = 408
    message = "Audio upload timed out."


def validate_upload_headers(
    request: Request,
    *,
    max_bytes: int,
) -> Optional[int]:

    if (
        type(max_bytes) is not int
        or not 1 <= max_bytes <= MAX_ALLOWED_BYTES
    ):

        raise CustomerUploadError()

    content_types = request.headers.getlist(
        "content-type"
    )

    if (
        len(content_types) != 1
        or content_types[0].strip().lower() != "audio/wav"
    ):

        raise CustomerUploadFormatError()

    encodings = request.headers.getlist(
        "content-encoding"
    )

    if encodings:

        raise CustomerUploadFormatError()

    lengths = request.headers.getlist(
        "content-length"
    )

    transfers = request.headers.getlist(
        "transfer-encoding"
    )

    if len(lengths) > 1 or len(transfers) > 1:

        raise CustomerUploadError()

    if transfers:

        if (
            lengths
            or transfers[0].strip().lower() != "chunked"
        ):

            raise CustomerUploadError()

    if not lengths:

        return None

    raw = lengths[0]

    if re.fullmatch(r"[0-9]{1,10}", raw) is None:

        raise CustomerUploadError()

    length = int(raw)

    if length > max_bytes:

        raise CustomerUploadTooLargeError()

    if length == 0:

        raise CustomerUploadError()

    return length


async def read_bounded_audio(
    request: Request,
    *,
    max_bytes: int,
    timeout_seconds: int,
) -> bytes:

    if (
        type(timeout_seconds) is not int
        or not 1 <= timeout_seconds <= 120
    ):

        raise CustomerUploadError()

    expected_length = validate_upload_headers(
        request,
        max_bytes=max_bytes,
    )

    async def collect() -> bytes:

        buffer = bytearray()

        try:

            async for chunk in request.stream():

                if type(chunk) is not bytes:

                    raise CustomerUploadError()

                next_size = len(buffer) + len(chunk)

                if next_size > max_bytes:

                    raise CustomerUploadTooLargeError()

                if (
                    expected_length is not None
                    and next_size > expected_length
                ):

                    raise CustomerUploadError()

                buffer.extend(chunk)

            if not buffer:

                raise CustomerUploadError()

            if (
                expected_length is not None
                and len(buffer) != expected_length
            ):

                raise CustomerUploadError()

            return bytes(buffer)

        finally:

            buffer.clear()

    try:

        return await asyncio.wait_for(
            collect(),
            timeout=timeout_seconds,
        )

    except asyncio.TimeoutError:

        raise CustomerUploadTimeoutError() from None

    except ClientDisconnect:

        raise CustomerUploadError() from None

    except CustomerUploadError:

        raise

    except Exception:

        raise CustomerUploadError() from None
