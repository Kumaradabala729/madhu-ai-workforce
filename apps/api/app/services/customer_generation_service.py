"""Session-bound customer voice generation."""

from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.services.customer_credentials import (
    CustomerAuthenticationError,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services.customer_voice_service import (
    AuthenticatedCustomerTranscription,
)

from app.services.conversation_voice_service import (
    ConversationVoiceResult,
    require_trusted_language_state,
    require_actionable_transcription,
    require_pending_automatic_language,
)

from app.services.customer_generation_authorization import (
    CustomerGenerationAuthorization,
)

from app.services.voice_generation_service import (
    VoiceGenerationResult,
    generate_from_trusted_voice,
)


from app.services.customer_voice_response import (
    CustomerVoiceResponseCapture,
    CustomerVoiceResponseError,
)

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)


@dataclass(frozen=True)
class AuthenticatedCustomerGeneration:

    generation: VoiceGenerationResult = field(repr=False)

    payload: CustomerVoiceGeneratedResponse = field(repr=False)


def generate_authenticated_customer_response(
    db: Session,
    *,
    transcription: AuthenticatedCustomerTranscription,
    token: str,
    ownership=None,
) -> AuthenticatedCustomerGeneration:

    if type(transcription) is not AuthenticatedCustomerTranscription:
        raise CustomerAuthenticationError()

    identity = transcription.identity
    result = transcription.voice_result

    if (
        type(identity) is not CustomerSessionIdentity
        or type(result) is not ConversationVoiceResult
    ):
        raise CustomerAuthenticationError()

    from app.services.customer_operation_service import (
        CustomerOperationOwnership,
        CustomerOperationOwnershipError,
        require_operation_ownership,
        complete_customer_operation,
    )

    if ownership is not None:

        if (
            type(ownership) is not CustomerOperationOwnership
            or ownership.identity != identity
        ):
            raise CustomerOperationOwnershipError()

    authorize = CustomerGenerationAuthorization(
        identity=identity,
        token=token,
    )

    state = require_trusted_language_state(
        result.language_state
    )

    if (
        result.organization_id != identity.organization_id
        or result.employee_id != identity.employee_id
        or state.conversation_id != identity.conversation_id
        or state.employee_lifecycle_version
        != identity.employee_lifecycle_version
        or state.conversation_lifecycle_version
        != identity.conversation_lifecycle_version
    ):
        raise CustomerAuthenticationError()

    pending = result.automatic_language_pending

    if type(pending) is not bool:
        raise CustomerAuthenticationError()

    if pending:

        if ownership is None:
            raise CustomerOperationOwnershipError()

        response = require_pending_automatic_language(
            result
        )

        response_language = response.language

    else:

        require_actionable_transcription(result)

        response_language = state.preferred_language

    class OrderedResponseCapture(CustomerVoiceResponseCapture):

        def __call__(self, response):

            if authorize.checks != 2:
                raise CustomerAuthenticationError()

            super().__call__(response)

    capture = OrderedResponseCapture(
        conversation_id=identity.conversation_id,
        language=response_language,
    )

    def authorize_generation(session):

        if authorize.checks >= 3:
            raise CustomerAuthenticationError()

        final_checkpoint = authorize.checks == 2

        if final_checkpoint:
            payload = capture.require_payload()

        authorize(session)

        if ownership is not None:

            if final_checkpoint:

                if pending:

                    require_operation_ownership(
                        session,
                        ownership=ownership,
                        token=token,
                    )

                    from app.services.voice_pending_language import (
                        persist_pending_automatic_language,
                    )

                    persist_pending_automatic_language(
                        session,
                        organization_id=identity.organization_id,
                        employee_id=identity.employee_id,
                        conversation_id=identity.conversation_id,
                        result=result,
                    )

                complete_customer_operation(
                    session,
                    ownership=ownership,
                    token=token,
                    payload=payload,
                )

            else:

                require_operation_ownership(
                    session,
                    ownership=ownership,
                    token=token,
                )

    generation_options = {}

    if pending:
        generation_options[
            "allow_pending_automatic_language"
        ] = True

    generation = generate_from_trusted_voice(
        db,
        organization_id=identity.organization_id,
        employee_id=identity.employee_id,
        conversation_id=identity.conversation_id,
        voice_result=result,
        authorize=authorize_generation,
        validate_response=capture,
        **generation_options,
    )

    if authorize.checks != 3:
        raise CustomerAuthenticationError()

    return AuthenticatedCustomerGeneration(
        generation=generation,
        payload=capture.require_payload(),
    )
