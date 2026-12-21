import pytest

from starlette.requests import Request

from app.services import customer_voice_http_request as service

from app.services.customer_credentials import (
    generate_customer_credential,
)


@pytest.fixture
def token():

    return generate_customer_credential().raw_token


def make_request(headers, query=b""):

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/customer-voice",
            "headers": headers,
            "query_string": query,
        }
    )


def valid_headers(token):

    return [
        (
            b"authorization",
            ("Bearer " + token).encode("ascii"),
        ),
        (
            b"idempotency-key",
            b"operation_123456789",
        ),
    ]


@pytest.mark.parametrize(
    "language,expected",
    [
        (None, None),
        (b"auto", None),
        (b"en", "en"),
        (b"te", "te"),
        (b"hi", "hi"),
    ],
)
def test_supported_languages(token, language, expected):

    headers = valid_headers(token)

    if language is not None:

        headers.append(
            (b"x-voice-language", language)
        )

    result = service.parse_customer_voice_metadata(
        make_request(headers)
    )

    assert result.token == token
    assert result.language == expected

    assert token not in repr(result)
    assert result.idempotency_key not in repr(result)


@pytest.mark.parametrize(
    "language",
    [b"fr", b"EN", b"", b" en", b"en,te"],
)
def test_invalid_language(token, language):

    headers = valid_headers(token)

    headers.append(
        (b"x-voice-language", language)
    )

    with pytest.raises(service.CustomerOperationRequestError):

        service.parse_customer_voice_metadata(
            make_request(headers)
        )


def test_duplicate_language(token):

    headers = valid_headers(token) + [
        (b"x-voice-language", b"en"),
        (b"x-voice-language", b"te"),
    ]

    with pytest.raises(service.CustomerOperationRequestError):

        service.parse_customer_voice_metadata(
            make_request(headers)
        )


def test_duplicate_authorization(token):

    headers = valid_headers(token)

    headers.append(headers[0])

    with pytest.raises(service.CustomerAuthenticationError):

        service.parse_customer_voice_metadata(
            make_request(headers)
        )


def test_missing_authorization(token):

    with pytest.raises(service.CustomerAuthenticationError):

        service.parse_customer_voice_metadata(
            make_request(valid_headers(token)[1:])
        )


@pytest.mark.parametrize(
    "value",
    [
        b"Basic invalid",
        b"Bearer invalid",
        b"Bearer",
        b"Bearer  invalid",
    ],
)
def test_invalid_authorization(token, value):

    headers = valid_headers(token)

    headers[0] = (b"authorization", value)

    with pytest.raises(service.CustomerAuthenticationError):

        service.parse_customer_voice_metadata(
            make_request(headers)
        )


def test_duplicate_idempotency_key(token):

    headers = valid_headers(token)

    headers.append(headers[1])

    with pytest.raises(service.CustomerOperationRequestError):

        service.parse_customer_voice_metadata(
            make_request(headers)
        )


def test_missing_idempotency_key(token):

    with pytest.raises(service.CustomerOperationRequestError):

        service.parse_customer_voice_metadata(
            make_request(valid_headers(token)[:1])
        )


@pytest.mark.parametrize(
    "key",
    [b"short", b"a" * 129, b"invalid key 12345678"],
)
def test_invalid_idempotency_key(token, key):

    headers = valid_headers(token)

    headers[1] = (b"idempotency-key", key)

    with pytest.raises(service.CustomerOperationRequestError):

        service.parse_customer_voice_metadata(
            make_request(headers)
        )


def test_unexpected_query_parameters(token):

    with pytest.raises(service.CustomerOperationRequestError):

        service.parse_customer_voice_metadata(
            make_request(
                valid_headers(token),
                query=b"conversation_language=te",
            )
        )
