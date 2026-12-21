"""Prepare customer-safe generation responses."""

from uuid import UUID

from app.schemas.conversation_generation import (
    ConversationGenerationResponse,
)

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)


class CustomerVoiceResponseError(Exception):

    def __init__(self):

        super().__init__(
            "Unable to prepare customer voice response."
        )


def prepare_customer_voice_response(
    result: ConversationGenerationResponse,
    *,
    conversation_id: UUID,
    language: str,
) -> CustomerVoiceGeneratedResponse:

    try:

        if type(result) is not ConversationGenerationResponse:
            raise CustomerVoiceResponseError()

        if type(conversation_id) is not UUID:
            raise CustomerVoiceResponseError()

        if (
            type(language) is not str
            or language not in ("en", "te", "hi")
        ):
            raise CustomerVoiceResponseError()

        if result.conversation_id != conversation_id:
            raise CustomerVoiceResponseError()

        message = result.assistant_message

        if (
            message.conversation_id != conversation_id
            or message.role != "assistant"
            or type(message.id) is not UUID
        ):
            raise CustomerVoiceResponseError()

        payload = CustomerVoiceGeneratedResponse(
            conversation_id=conversation_id,
            message_id=message.id,
            language=language,
            message=message.content,
            created_at=message.created_at,
        )

        # Verify JSON serialization before persistence.
        serialized = payload.model_dump_json()

        restored = (
            CustomerVoiceGeneratedResponse
            .model_validate_json(serialized)
        )

        if restored != payload:
            raise CustomerVoiceResponseError()

        return payload

    except CustomerVoiceResponseError:
        raise

    except Exception:
        raise CustomerVoiceResponseError() from None



class CustomerVoiceResponseCapture:
    """Single-use customer response preparation."""

    def __init__(
        self,
        *,
        conversation_id: UUID,
        language: str,
    ):

        if type(conversation_id) is not UUID:
            raise CustomerVoiceResponseError()

        if (
            type(language) is not str
            or language not in ("en", "te", "hi")
        ):
            raise CustomerVoiceResponseError()

        self._conversation_id = conversation_id
        self._language = language
        self._payload = None
        self._attempted = False

    def __call__(
        self,
        result: ConversationGenerationResponse,
    ) -> None:

        if self._attempted:
            raise CustomerVoiceResponseError()

        self._attempted = True

        self._payload = prepare_customer_voice_response(
            result,
            conversation_id=self._conversation_id,
            language=self._language,
        )

    def require_payload(
        self,
    ) -> CustomerVoiceGeneratedResponse:

        if (
            type(self._payload)
            is not CustomerVoiceGeneratedResponse
        ):
            raise CustomerVoiceResponseError()

        return self._payload
