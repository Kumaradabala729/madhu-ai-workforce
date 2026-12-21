"""Customer operation fingerprint security tests."""

import re

import pytest

from app.schemas.voice import STTRequest

from app.services.customer_operation_fingerprint import (
    CustomerOperationFingerprint,
    CustomerOperationRequestError,
    build_operation_fingerprint,
    fingerprint_voice_request,
    hash_idempotency_key,
)


KEY = "customer-operation-123456789"


def make_request(**changes):

    values = {
        "audio_data": b"sample-audio-content",
        "audio_format": "wav",
        "language": "en",
        "include_timestamps": False,
    }

    values.update(changes)

    return STTRequest(**values)


def test_fingerprint_is_deterministic():

    assert fingerprint_voice_request(
        make_request()
    ) == fingerprint_voice_request(
        make_request()
    )


def test_key_hash_is_deterministic():

    assert hash_idempotency_key(KEY) == (
        hash_idempotency_key(KEY)
    )


def test_key_hash_is_not_raw_key():

    result = hash_idempotency_key(KEY)

    assert result != KEY

    assert re.fullmatch(
        r"[0-9a-f]{64}",
        result,
    )


def test_different_keys_have_different_hashes():

    assert hash_idempotency_key(KEY) != (
        hash_idempotency_key(KEY + "2")
    )


@pytest.mark.parametrize(
    "key",
    [
        None,
        True,
        False,
        123,
        b"customer-operation-123456",
        [],
        {},
        "",
        "a" * 15,
        "a" * 129,
        "a" * 16 + " ",
        " " + "a" * 16,
        "a" * 16 + "\n",
        "a" * 16 + "\r",
        "a" * 16 + "\t",
        "a" * 16 + "/",
        "a" * 16 + ".",
        "a" * 16 + "+",
        "a" * 16 + "=",
        "a" * 16 + "\x00",
        "a" * 16 + "\u00e9",
    ],
)
def test_invalid_key_rejected(key):

    with pytest.raises(CustomerOperationRequestError):
        hash_idempotency_key(key)


@pytest.mark.parametrize(
    "key",
    [
        "a" * 16,
        "a" * 128,
        "A" * 32,
        "0123456789012345",
        "abc_DEF-123456789",
    ],
)
def test_valid_key_boundaries(key):

    assert len(hash_idempotency_key(key)) == 64


@pytest.mark.parametrize(
    "changes",
    [
        {"audio_data": b"different-audio-content"},
        {"audio_data": b"sample-audio-content2"},
        {"language": "te"},
        {"language": "hi"},
        {"language": None},
        {"include_timestamps": True},
    ],
)
def test_changed_request_changes_fingerprint(changes):

    assert fingerprint_voice_request(
        make_request()
    ) != fingerprint_voice_request(
        make_request(**changes)
    )


@pytest.mark.parametrize(
    "language",
    ["en", "te", "hi"],
)
def test_internal_language_override_rejected(language):

    request = make_request(
        conversation_language=language
    )

    with pytest.raises(CustomerOperationRequestError):
        fingerprint_voice_request(request)


@pytest.mark.parametrize(
    "invalid_request",
    [None, {}, [], True, "invalid", 123],
)
def test_invalid_request_type(invalid_request):

    with pytest.raises(CustomerOperationRequestError):
        fingerprint_voice_request(invalid_request)


def test_invalid_constructed_request_rejected():

    request = STTRequest.model_construct(
        audio_data=b"",
        audio_format="wav",
        language="en",
        include_timestamps=False,
    )

    with pytest.raises(CustomerOperationRequestError):
        fingerprint_voice_request(request)


def test_operation_fingerprint_contract():

    request = make_request()

    result = build_operation_fingerprint(
        idempotency_key=KEY,
        request=request,
    )

    assert type(result) is CustomerOperationFingerprint

    assert result.idempotency_key_hash == (
        hash_idempotency_key(KEY)
    )

    assert result.request_fingerprint == (
        fingerprint_voice_request(request)
    )


def test_key_does_not_change_request_fingerprint():

    request = make_request()

    first = build_operation_fingerprint(
        idempotency_key=KEY,
        request=request,
    )

    second = build_operation_fingerprint(
        idempotency_key=KEY + "2",
        request=request,
    )

    assert first.request_fingerprint == (
        second.request_fingerprint
    )

    assert first.idempotency_key_hash != (
        second.idempotency_key_hash
    )


def test_fingerprint_repr_is_private():

    result = build_operation_fingerprint(
        idempotency_key=KEY,
        request=make_request(),
    )

    representation = repr(result)

    assert KEY not in representation

    assert result.idempotency_key_hash not in representation

    assert result.request_fingerprint not in representation


def test_invalid_key_error_does_not_expose_input():

    invalid = "private invalid customer key"

    with pytest.raises(
        CustomerOperationRequestError
    ) as error:

        hash_idempotency_key(invalid)

    assert invalid not in str(error.value)
