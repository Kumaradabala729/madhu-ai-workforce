"""Deterministic customer voice request identity."""

import hashlib
import json
import re

from dataclasses import dataclass, field

from app.schemas.voice import STTRequest


FINGERPRINT_VERSION = "madhu-customer-voice-v1"

KEY_PATTERN = re.compile(
    r"[A-Za-z0-9_-]{16,128}",
    flags=re.ASCII,
)


class CustomerOperationRequestError(Exception):

    def __init__(self):

        super().__init__(
            "Invalid customer operation request."
        )


@dataclass(frozen=True)
class CustomerOperationFingerprint:

    idempotency_key_hash: str = field(repr=False)

    request_fingerprint: str = field(repr=False)


def hash_idempotency_key(key: str) -> str:

    if (
        type(key) is not str
        or not 16 <= len(key) <= 128
        or KEY_PATTERN.fullmatch(key) is None
    ):
        raise CustomerOperationRequestError()

    return hashlib.sha256(
        b"madhu-customer-operation-key-v1:"
        + key.encode("ascii")
    ).hexdigest()


def fingerprint_voice_request(
    request: STTRequest,
) -> str:

    if type(request) is not STTRequest:
        raise CustomerOperationRequestError()

    try:

        validated = STTRequest.model_validate(request)

        if validated.conversation_language is not None:
            raise CustomerOperationRequestError()

        metadata = {
            "version": FINGERPRINT_VERSION,
            "audio_format": validated.audio_format,
            "language": validated.language,
            "include_timestamps": validated.include_timestamps,
            "audio_size": len(validated.audio_data),
            "audio_sha256": hashlib.sha256(
                validated.audio_data
            ).hexdigest(),
        }

        encoded = json.dumps(
            metadata,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")

        return hashlib.sha256(encoded).hexdigest()

    except Exception:
        raise CustomerOperationRequestError() from None


def build_operation_fingerprint(
    *,
    idempotency_key: str,
    request: STTRequest,
) -> CustomerOperationFingerprint:

    return CustomerOperationFingerprint(
        idempotency_key_hash=hash_idempotency_key(
            idempotency_key
        ),
        request_fingerprint=fingerprint_voice_request(
            request
        ),
    )
