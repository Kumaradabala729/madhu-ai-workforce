"""Strict persistent customer operation response contracts."""

import json

from datetime import datetime, timezone
from uuid import UUID

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)

from app.schemas.customer_language_confirmation import (
    CustomerConfirmationIssuedResponse,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services.voice_language_confirmation import (
    MESSAGES,
)


RESPONSE_VERSION = 1

MAX_RESPONSE_BYTES = 1024 * 1024


class CustomerOperationResponseError(Exception):

    def __init__(self):
        super().__init__("Invalid customer operation response.")


def _validate_identity(identity):

    if type(identity) is not CustomerSessionIdentity:
        raise CustomerOperationResponseError()

    for value in (
        identity.session_id,
        identity.organization_id,
        identity.employee_id,
        identity.conversation_id,
    ):
        if type(value) is not UUID:
            raise CustomerOperationResponseError()

    if (
        not isinstance(identity.expires_at, datetime)
        or identity.expires_at.tzinfo is None
        or identity.expires_at.utcoffset() is None
        or identity.expires_at <= datetime.now(timezone.utc)
    ):
        raise CustomerOperationResponseError()


def _encode(value):

    encoded = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )

    if len(encoded.encode("utf-8")) > MAX_RESPONSE_BYTES:
        raise CustomerOperationResponseError()

    return encoded


def deserialize_operation_response(
    response,
    *,
    identity: CustomerSessionIdentity,
):

    try:

        _validate_identity(identity)

        if (
            type(response) is not dict
            or set(response) != {
                "version",
                "status",
                "payload",
            }
            or type(response["version"]) is not int
            or response["version"] != RESPONSE_VERSION
            or type(response["status"]) is not str
            or type(response["payload"]) is not dict
        ):
            raise CustomerOperationResponseError()

        _encode(response)

        encoded = _encode(response["payload"])

        if response["status"] == "generated":

            payload = (
                CustomerVoiceGeneratedResponse
                .model_validate_json(encoded)
            )

            if (
                payload.conversation_id
                != identity.conversation_id
                or payload.created_at
                > datetime.now(timezone.utc)
                or payload.created_at >= identity.expires_at
            ):
                raise CustomerOperationResponseError()

        elif response["status"] == "confirmation_required":

            payload = (
                CustomerConfirmationIssuedResponse
                .model_validate_json(encoded)
            )

            if (
                payload.message
                != MESSAGES.get(payload.proposed_language)
                or payload.expires_at
                <= datetime.now(timezone.utc)
                or payload.expires_at > identity.expires_at
            ):
                raise CustomerOperationResponseError()

        else:

            raise CustomerOperationResponseError()

        if (
            payload.model_dump(mode="json")
            != response["payload"]
        ):
            raise CustomerOperationResponseError()

        return payload

    except Exception:
        raise CustomerOperationResponseError() from None


def serialize_operation_response(
    payload,
    *,
    identity: CustomerSessionIdentity,
) -> dict:

    try:

        _validate_identity(identity)

        if type(payload) is CustomerVoiceGeneratedResponse:

            status = "generated"

        elif type(payload) is CustomerConfirmationIssuedResponse:

            status = "confirmation_required"

        else:

            raise CustomerOperationResponseError()

        response = {
            "version": RESPONSE_VERSION,
            "status": status,
            "payload": payload.model_dump(mode="json"),
        }

        validated = deserialize_operation_response(
            response,
            identity=identity,
        )

        if validated != payload:
            raise CustomerOperationResponseError()

        return response

    except Exception:
        raise CustomerOperationResponseError() from None
