"""Authenticated customer voice orchestration."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Literal, Optional
from uuid import UUID

from app.db.session import SessionLocal

from app.schemas.voice import STTRequest

from app.schemas.customer_language_confirmation import (
    CustomerConfirmationIssuedResponse,
)

from app.services.customer_voice_service import (
    CustomerVoiceService,
    AuthenticatedCustomerTranscription,
)

from app.services.conversation_voice_service import (
    ConversationVoiceResult,
    require_actionable_transcription,
    require_pending_automatic_language,
)

from app.services.customer_language_confirmation import (
    IssuedLanguageConfirmation,
    CustomerConfirmationError,
    issue_language_confirmation,
)

from app.services.voice_language_confirmation import (
    build_language_confirmation,
)


from app.services.customer_credentials import (
    CustomerAuthenticationError,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
    authenticate_customer_session,
)

from app.services.customer_generation_service import (
    AuthenticatedCustomerGeneration,
    generate_authenticated_customer_response,
)

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)

from app.services.voice_generation_service import (
    VoiceGenerationResult,
)


@dataclass(frozen=True)
class CustomerVoiceOutcome:

    status: Literal[
        "confirmation_required",
        "generated",
    ]

    confirmation: Optional[
        CustomerConfirmationIssuedResponse
    ] = None

    generation: Optional[
        CustomerVoiceGeneratedResponse
    ] = field(default=None, repr=False)


class CustomerVoiceOrchestration:

    def __init__(
        self,
        *,
        voice_service: Optional[CustomerVoiceService] = None,
        session_factory: Optional[Callable] = None,
    ):

        self._voice_service = (
            voice_service
            if voice_service is not None
            else CustomerVoiceService()
        )

        self._session_factory = (
            session_factory
            if session_factory is not None
            else SessionLocal
        )

    def execute_owned(
        self,
        *,
        organization_id: UUID,
        employee_id: UUID,
        conversation_id: UUID,
        token: str,
        request: STTRequest,
        ownership,
    ):

        from app.services.customer_operation_service import (
            CustomerOperationOwnership,
            CustomerOperationOwnershipError,
        )

        if type(ownership) is not CustomerOperationOwnership:
            raise CustomerOperationOwnershipError()

        outcome = self.process(
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
            token=token,
            request=request,
            ownership=ownership,
        )

        if (
            outcome.status == "generated"
            and type(outcome.generation)
            is CustomerVoiceGeneratedResponse
            and outcome.confirmation is None
        ):
            return outcome.generation

        if (
            outcome.status == "confirmation_required"
            and type(outcome.confirmation)
            is CustomerConfirmationIssuedResponse
            and outcome.generation is None
        ):
            return outcome.confirmation

        raise CustomerConfirmationError()

    def process(
        self,
        *,
        organization_id: UUID,
        employee_id: UUID,
        conversation_id: UUID,
        token: str,
        request: STTRequest,
        ownership=None,
    ) -> CustomerVoiceOutcome:

        scope = {
            "organization_id": organization_id,
            "employee_id": employee_id,
            "conversation_id": conversation_id,
        }

        from app.services.customer_operation_service import (
            CustomerOperationOwnership,
            CustomerOperationOwnershipError,
            require_operation_ownership,
            complete_customer_operation,
        )

        from app.services.customer_operation_fingerprint import (
            fingerprint_voice_request,
        )

        ownership_arguments = {}

        if ownership is not None:

            if (
                type(ownership) is not CustomerOperationOwnership
                or type(ownership.identity)
                is not CustomerSessionIdentity
                or ownership.identity.organization_id
                != organization_id
                or ownership.identity.employee_id
                != employee_id
                or ownership.identity.conversation_id
                != conversation_id
                or ownership.fingerprint.request_fingerprint
                != fingerprint_voice_request(request)
            ):
                raise CustomerOperationOwnershipError()

            ownership_arguments["ownership"] = ownership

        bound = self._voice_service.transcribe_authenticated(
            **scope,
            token=token,
            request=request,
            **ownership_arguments,
        )

        if type(bound) is not AuthenticatedCustomerTranscription:
            raise CustomerAuthenticationError()

        identity = bound.identity
        result = bound.voice_result

        if (
            type(identity) is not CustomerSessionIdentity
            or identity.organization_id != organization_id
            or identity.employee_id != employee_id
            or identity.conversation_id != conversation_id
        ):
            raise CustomerAuthenticationError()

        if (
            type(result) is not ConversationVoiceResult
            or result.organization_id != organization_id
            or result.employee_id != employee_id
            or result.language_state.conversation_id
            != conversation_id
        ):
            raise CustomerConfirmationError()

        if (
            ownership is not None
            and identity != ownership.identity
        ):
            raise CustomerOperationOwnershipError()

        pending = result.automatic_language_pending

        if type(pending) is not bool:

            raise CustomerConfirmationError()

        if pending:

            if ownership is None:

                raise CustomerOperationOwnershipError()

            if result.confirmation_required:

                raise CustomerConfirmationError()

            require_pending_automatic_language(result)

        elif (
            ownership is not None
            and result.language_decision.action == "persist"
        ):

            raise CustomerOperationOwnershipError()

        if not result.confirmation_required:

            if not pending:

                require_actionable_transcription(result)

            with self._session_factory() as db:

                generation = generate_authenticated_customer_response(
                    db,
                    transcription=bound,
                    token=token,
                    **ownership_arguments,
                )

            if (
                type(generation)
                is not AuthenticatedCustomerGeneration
                or type(generation.payload)
                is not CustomerVoiceGeneratedResponse
            ):
                raise CustomerConfirmationError()

            return CustomerVoiceOutcome(
                status="generated",
                generation=generation.payload,
            )

        prompt = build_language_confirmation(result)

        with self._session_factory() as db:

            with db.begin():

                current = authenticate_customer_session(
                    db,
                    **scope,
                    token=token,
                )

                if (
                    type(current) is not CustomerSessionIdentity
                    or current != identity
                    or current.expires_at
                    <= datetime.now(timezone.utc)
                ):
                    raise CustomerAuthenticationError()

                if ownership is not None:

                    require_operation_ownership(
                        db,
                        ownership=ownership,
                        token=token,
                    )

                issued = issue_language_confirmation(
                    db,
                    **scope,
                    token=token,
                    voice_result=result,
                )

                if type(issued) is not IssuedLanguageConfirmation:
                    raise CustomerConfirmationError()

                payload = CustomerConfirmationIssuedResponse(
                    confirmation_id=issued.confirmation_id,
                    proposed_language=issued.proposed_language,
                    expected_version=issued.expected_version,
                    message=issued.message,
                    expires_at=issued.expires_at,
                )

                if (
                    payload.proposed_language
                    != prompt.proposed_language
                    or payload.expected_version
                    != prompt.expected_version
                    or payload.message != prompt.message
                    or payload.expires_at
                    <= datetime.now(timezone.utc)
                    or payload.expires_at > identity.expires_at
                ):
                    raise CustomerConfirmationError()

                outcome = CustomerVoiceOutcome(
                    status="confirmation_required",
                    confirmation=payload,
                )

                if ownership is not None:

                    complete_customer_operation(
                        db,
                        ownership=ownership,
                        token=token,
                        payload=payload,
                    )

        return outcome
