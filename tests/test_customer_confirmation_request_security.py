
import asyncio

from unittest.mock import Mock

import pytest

from fastapi import HTTPException

from starlette.requests import Request

from app.api import customer_language_confirmations as api


def make_request(headers=(), receive=None):

    async def empty():

        return {
            "type": "http.request",
            "body": b"",
            "more_body": False,
        }

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/confirmation",
            "headers": list(headers),
        },
        receive=receive or empty,
    )


def test_empty_body_accepted():

    asyncio.run(
        api._require_empty_body(make_request())
    )


@pytest.mark.parametrize(
    "headers",
    [
        [(b"content-encoding", b"gzip")],
        [(b"content-encoding", b"identity")],
        [(b"content-length", b"1")],
        [
            (b"content-length", b"0"),
            (b"content-length", b"0"),
        ],
        [(b"transfer-encoding", b"chunked")],
    ],
)
def test_invalid_headers_rejected(headers):

    with pytest.raises(HTTPException) as error:

        asyncio.run(
            api._require_empty_body(
                make_request(headers)
            )
        )

    assert error.value.status_code == 400
    assert error.value.headers["Cache-Control"] == "no-store"
    assert error.value.headers["Pragma"] == "no-cache"


def test_hidden_body_rejected():

    async def receive():

        return {
            "type": "http.request",
            "body": b"unexpected",
            "more_body": False,
        }

    with pytest.raises(HTTPException) as error:

        asyncio.run(
            api._require_empty_body(
                make_request(
                    [(b"content-length", b"0")],
                    receive,
                )
            )
        )

    assert error.value.status_code == 400


def test_body_timeout(monkeypatch):

    monkeypatch.setattr(
        api,
        "CONFIRMATION_BODY_TIMEOUT_SECONDS",
        0.01,
    )

    async def receive():

        await asyncio.sleep(10)

    with pytest.raises(HTTPException) as error:

        asyncio.run(
            api._require_empty_body(
                make_request(receive=receive)
            )
        )

    assert error.value.status_code == 408
    assert error.value.headers["Cache-Control"] == "no-store"


def test_client_disconnect():

    async def receive():

        return {"type": "http.disconnect"}

    with pytest.raises(HTTPException) as error:

        asyncio.run(
            api._require_empty_body(
                make_request(receive=receive)
            )
        )

    assert error.value.status_code == 400


def test_internal_error_sanitized():

    async def receive():

        raise RuntimeError("private-internal-information")

    with pytest.raises(HTTPException) as error:

        asyncio.run(
            api._require_empty_body(
                make_request(receive=receive)
            )
        )

    assert error.value.status_code == 503

    assert "private-" not in str(error.value.detail)


def test_invalid_token_does_not_read_body(monkeypatch):

    from fastapi.security import HTTPAuthorizationCredentials

    capacity = Mock()

    monkeypatch.setattr(
        api,
        "confirmation_capacity",
        capacity,
    )

    monkeypatch.setattr(
        api,
        "confirmation_pre_auth",
        Mock(),
    )

    async def receive():

        pytest.fail("Unauthorized request read body")

    request = make_request(
        [(b"authorization", b"Bearer invalid")],
        receive,
    )

    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer",
        credentials="invalid",
    )

    async def scenario():

        dependency = api._protect_confirmation_request(
            request,
            credentials,
        )

        try:

            await dependency.__anext__()

        finally:

            await dependency.aclose()

    with pytest.raises(HTTPException) as error:

        asyncio.run(scenario())

    assert error.value.status_code == 401

    capacity.acquire.assert_not_called()


def valid_credentials():

    from fastapi.security import HTTPAuthorizationCredentials

    from app.services.customer_credentials import (
        generate_customer_credential,
    )

    token = generate_customer_credential().raw_token

    credentials = HTTPAuthorizationCredentials(
        scheme="Bearer",
        credentials=token,
    )

    headers = [
        (
            b"authorization",
            ("Bearer " + token).encode("ascii"),
        ),
    ]

    return credentials, headers


def run_protection(request, credentials):

    async def scenario():

        dependency = api._protect_confirmation_request(
            request,
            credentials,
        )

        try:

            await dependency.__anext__()

        finally:

            await dependency.aclose()

    asyncio.run(scenario())


def test_confirmation_rate_limit(monkeypatch):

    from app.services.customer_voice_pre_auth import (
        PreAuthRateLimitError,
    )

    limiter = Mock()
    limiter.admit.side_effect = PreAuthRateLimitError(25)

    capacity = Mock()

    monkeypatch.setattr(
        api, "confirmation_pre_auth", limiter
    )

    monkeypatch.setattr(
        api, "confirmation_capacity", capacity
    )

    credentials, headers = valid_credentials()

    async def receive():

        pytest.fail("Rate-limited request read body")

    with pytest.raises(HTTPException) as error:

        run_protection(
            make_request(headers, receive),
            credentials,
        )

    assert error.value.status_code == 429
    assert error.value.headers["Retry-After"] == "25"

    capacity.acquire.assert_not_called()


def test_confirmation_admission_unavailable(monkeypatch):

    from app.services.customer_voice_pre_auth import (
        PreAuthCapacityError,
    )

    limiter = Mock()
    limiter.admit.side_effect = PreAuthCapacityError()

    monkeypatch.setattr(
        api, "confirmation_pre_auth", limiter
    )

    credentials, headers = valid_credentials()

    async def receive():

        pytest.fail("Unavailable admission read body")

    with pytest.raises(HTTPException) as error:

        run_protection(
            make_request(headers, receive),
            credentials,
        )

    assert error.value.status_code == 503
    assert error.value.headers["Retry-After"] == "5"


def test_confirmation_capacity_exhausted(monkeypatch):

    from app.services.customer_voice_capacity import (
        CustomerVoiceCapacity,
    )

    capacity = CustomerVoiceCapacity(limit=1)

    monkeypatch.setattr(
        api, "confirmation_capacity", capacity
    )

    monkeypatch.setattr(
        api, "confirmation_pre_auth", Mock()
    )

    credentials, headers = valid_credentials()

    async def receive():

        pytest.fail("Busy confirmation read body")

    with capacity.acquire():

        with pytest.raises(HTTPException) as error:

            run_protection(
                make_request(headers, receive),
                credentials,
            )

    assert error.value.status_code == 503
    assert error.value.headers["Retry-After"] == "5"


def test_confirmation_capacity_released(monkeypatch):

    from app.services.customer_voice_capacity import (
        CustomerVoiceCapacity,
    )

    capacity = CustomerVoiceCapacity(limit=1)

    monkeypatch.setattr(
        api, "confirmation_capacity", capacity
    )

    monkeypatch.setattr(
        api, "confirmation_pre_auth", Mock()
    )

    credentials, headers = valid_credentials()

    run_protection(
        make_request(headers),
        credentials,
    )

    with capacity.acquire():

        pass


def test_confirmation_body_failure_releases_capacity(
    monkeypatch,
):

    from app.services.customer_voice_capacity import (
        CustomerVoiceCapacity,
    )

    capacity = CustomerVoiceCapacity(limit=1)

    monkeypatch.setattr(
        api, "confirmation_capacity", capacity
    )

    monkeypatch.setattr(
        api, "confirmation_pre_auth", Mock()
    )

    credentials, headers = valid_credentials()

    async def receive():

        return {
            "type": "http.request",
            "body": b"unexpected",
            "more_body": False,
        }

    with pytest.raises(HTTPException) as error:

        run_protection(
            make_request(headers, receive),
            credentials,
        )

    assert error.value.status_code == 400

    with capacity.acquire():

        pass
