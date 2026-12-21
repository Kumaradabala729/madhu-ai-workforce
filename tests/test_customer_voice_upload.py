import asyncio

import pytest

from starlette.requests import Request

from app.services import customer_voice_upload as upload


def make_request(
    *,
    chunks=(),
    headers=None,
    disconnect=False,
    delay=0,
):

    if headers is None:

        headers = [
            (b"content-type", b"audio/wav"),
        ]

    events = [
        {
            "type": "http.request",
            "body": chunk,
            "more_body": True,
        }
        for chunk in chunks
    ]

    events.append(
        {"type": "http.disconnect"}
        if disconnect
        else {
            "type": "http.request",
            "body": b"",
            "more_body": False,
        }
    )

    async def receive():

        if delay:

            await asyncio.sleep(delay)

        return events.pop(0)

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/customer-voice",
            "headers": headers,
        },
        receive=receive,
    )


def read(request, max_bytes=100, timeout=2):

    return asyncio.run(
        upload.read_bounded_audio(
            request,
            max_bytes=max_bytes,
            timeout_seconds=timeout,
        )
    )


def test_valid_streaming_upload():

    request = make_request(
        chunks=[b"RIFF", b"WAVE", b"audio"],
    )

    assert read(request) == b"RIFFWAVEaudio"


def test_exact_size_allowed():

    request = make_request(
        chunks=[b"a" * 50, b"b" * 50],
    )

    assert len(read(request)) == 100


def test_streaming_size_exceeded():

    request = make_request(
        chunks=[b"a" * 60, b"b" * 41],
    )

    with pytest.raises(
        upload.CustomerUploadTooLargeError
    ):

        read(request)


def test_declared_size_exceeded():

    request = make_request(
        headers=[
            (b"content-type", b"audio/wav"),
            (b"content-length", b"101"),
        ],
    )

    with pytest.raises(
        upload.CustomerUploadTooLargeError
    ):

        read(request)


@pytest.mark.parametrize(
    "value",
    [
        b"application/json",
        b"multipart/form-data",
        b"audio/mp3",
        b"audio/wav; charset=utf-8",
    ],
)
def test_invalid_content_type(value):

    request = make_request(
        headers=[
            (b"content-type", value),
        ],
    )

    with pytest.raises(
        upload.CustomerUploadFormatError
    ):

        read(request)


def test_missing_content_type():

    request = make_request(headers=[])

    with pytest.raises(
        upload.CustomerUploadFormatError
    ):

        read(request)


def test_duplicate_content_type():

    request = make_request(
        headers=[
            (b"content-type", b"audio/wav"),
            (b"content-type", b"audio/wav"),
        ],
    )

    with pytest.raises(
        upload.CustomerUploadFormatError
    ):

        read(request)


@pytest.mark.parametrize(
    "value",
    [b"-1", b"+1", b"1.5", b"abc", b"0", b"1,2"],
)
def test_invalid_content_length(value):

    request = make_request(
        headers=[
            (b"content-type", b"audio/wav"),
            (b"content-length", value),
        ],
    )

    with pytest.raises(upload.CustomerUploadError):

        read(request)


def test_duplicate_content_length():

    request = make_request(
        headers=[
            (b"content-type", b"audio/wav"),
            (b"content-length", b"4"),
            (b"content-length", b"4"),
        ],
    )

    with pytest.raises(upload.CustomerUploadError):

        read(request)


def test_content_length_transfer_conflict():

    request = make_request(
        headers=[
            (b"content-type", b"audio/wav"),
            (b"content-length", b"4"),
            (b"transfer-encoding", b"chunked"),
        ],
    )

    with pytest.raises(upload.CustomerUploadError):

        read(request)


def test_chunked_upload():

    request = make_request(
        chunks=[b"audio"],
        headers=[
            (b"content-type", b"audio/wav"),
            (b"transfer-encoding", b"chunked"),
        ],
    )

    assert read(request) == b"audio"


@pytest.mark.parametrize(
    "declared",
    [b"3", b"5"],
)
def test_content_length_mismatch(declared):

    request = make_request(
        chunks=[b"1234"],
        headers=[
            (b"content-type", b"audio/wav"),
            (b"content-length", declared),
        ],
    )

    with pytest.raises(upload.CustomerUploadError):

        read(request)


def test_compressed_upload_rejected():

    request = make_request(
        headers=[
            (b"content-type", b"audio/wav"),
            (b"content-encoding", b"gzip"),
        ],
    )

    with pytest.raises(
        upload.CustomerUploadFormatError
    ):

        read(request)


def test_empty_audio_rejected():

    with pytest.raises(upload.CustomerUploadError):

        read(make_request())


def test_client_disconnect():

    request = make_request(
        chunks=[b"partial audio"],
        disconnect=True,
    )

    with pytest.raises(upload.CustomerUploadError):

        read(request)


def test_upload_timeout():

    request = make_request(
        chunks=[b"audio"],
        delay=2,
    )

    with pytest.raises(
        upload.CustomerUploadTimeoutError
    ):

        read(request, timeout=1)


@pytest.mark.parametrize(
    "limit",
    [0, -1, True, None, "100", 26 * 1024 * 1024],
)
def test_invalid_size_configuration(limit):

    with pytest.raises(upload.CustomerUploadError):

        read(make_request(), max_bytes=limit)


@pytest.mark.parametrize(
    "timeout",
    [0, -1, True, None, "30", 121],
)
def test_invalid_timeout_configuration(timeout):

    with pytest.raises(upload.CustomerUploadError):

        read(make_request(), timeout=timeout)
