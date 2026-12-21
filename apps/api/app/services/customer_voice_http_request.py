"""Strict customer voice HTTP request metadata."""

from dataclasses import dataclass, field
from typing import Optional

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    hash_customer_token,
)

from app.services.customer_operation_fingerprint import (
    CustomerOperationRequestError,
    hash_idempotency_key,
)


@dataclass(frozen=True)
class CustomerVoiceHTTPMetadata:

    token: str = field(repr=False)

    idempotency_key: str = field(repr=False)

    language: Optional[str] = None


def parse_customer_voice_metadata(
    request,
) -> CustomerVoiceHTTPMetadata:

    authorization = request.headers.getlist(
        "authorization"
    )

    if len(authorization) != 1:

        raise CustomerAuthenticationError()

    parts = authorization[0].split(" ")

    if (
        len(parts) != 2
        or parts[0].lower() != "bearer"
    ):

        raise CustomerAuthenticationError()

    token = parts[1]

    hash_customer_token(token)

    keys = request.headers.getlist(
        "idempotency-key"
    )

    if len(keys) != 1:

        raise CustomerOperationRequestError()

    key = keys[0]

    hash_idempotency_key(key)

    languages = request.headers.getlist(
        "x-voice-language"
    )

    if len(languages) > 1:

        raise CustomerOperationRequestError()

    language = languages[0] if languages else None

    if language not in (None, "en", "te", "hi", "auto"):

        raise CustomerOperationRequestError()

    if language == "auto":

        language = None

    if request.query_params:

        raise CustomerOperationRequestError()

    return CustomerVoiceHTTPMetadata(
        token=token,
        idempotency_key=key,
        language=language,
    )
