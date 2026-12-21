"""Authenticated customer voice transcription."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
from uuid import UUID

from app.schemas.voice import STTRequest

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    hash_customer_token,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
    authenticate_customer_session,
)

from app.services.conversation_voice_service import (
    ConversationVoiceService,
    ConversationVoiceResult,
    require_trusted_language_state,
)


@dataclass(frozen=True)
class AuthenticatedCustomerTranscription:

    identity: CustomerSessionIdentity = field(repr=False)

    voice_result: ConversationVoiceResult = field(repr=False)


class CustomerVoiceService:

    def __init__(
        self,
        *,
        voice_service: Optional[
            ConversationVoiceService
        ] = None,
    ):

        if (
            voice_service is not None
            and not isinstance(
                voice_service,
                ConversationVoiceService,
            )
        ):
            raise ValueError("Invalid voice service")

        self._voice_service = (
            voice_service
            if voice_service is not None
            else ConversationVoiceService()
        )

    def transcribe(
        self,
        *,
        organization_id: UUID,
        employee_id: UUID,
        conversation_id: UUID,
        token: str,
        request: STTRequest,
    ) -> ConversationVoiceResult:

        bound = self.transcribe_authenticated(
            organization_id=organization_id,
            employee_id=employee_id,
            conversation_id=conversation_id,
            token=token,
            request=request,
        )

        return bound.voice_result

    def transcribe_authenticated(
        self,
        *,
        organization_id: UUID,
        employee_id: UUID,
        conversation_id: UUID,
        token: str,
        request: STTRequest,
        ownership=None,
    ) -> AuthenticatedCustomerTranscription:

        scope = {
            "organization_id": organization_id,
            "employee_id": employee_id,
            "conversation_id": conversation_id,
        }

        if any(
            type(value) is not UUID
            for value in scope.values()
        ):
            raise CustomerAuthenticationError()

        hash_customer_token(token)

        from app.services.customer_operation_service import (
            CustomerOperationOwnership,
            CustomerOperationOwnershipError,
            require_operation_ownership,
        )

        from app.services.customer_operation_fingerprint import (
            fingerprint_voice_request,
        )

        if ownership is not None:

            if (
                type(ownership) is not CustomerOperationOwnership
                or type(ownership.identity) is not CustomerSessionIdentity
                or ownership.identity.organization_id != organization_id
                or ownership.identity.employee_id != employee_id
                or ownership.identity.conversation_id != conversation_id
            ):
                raise CustomerOperationOwnershipError()

            if (
                fingerprint_voice_request(request)
                != ownership.fingerprint.request_fingerprint
            ):
                raise CustomerOperationOwnershipError()

        initial_identity = None
        authorization_count = 0

        def authorize(db):

            nonlocal initial_identity
            nonlocal authorization_count

            identity = authenticate_customer_session(
                db,
                **scope,
                token=token,
            )

            if (
                type(identity) is not CustomerSessionIdentity
                or type(identity.session_id) is not UUID
                or identity.organization_id != organization_id
                or identity.employee_id != employee_id
                or identity.conversation_id != conversation_id
            ):
                raise CustomerAuthenticationError()

            for revision in (
                identity.employee_lifecycle_version,
                identity.conversation_lifecycle_version,
            ):

                if (
                    type(revision) is not int
                    or not 0 <= revision <= 9223372036854775807
                ):
                    raise CustomerAuthenticationError()

            if (
                type(identity.expires_at) is not datetime
                or identity.expires_at.tzinfo is None
                or identity.expires_at.utcoffset() is None
                or identity.expires_at
                <= datetime.now(timezone.utc)
            ):
                raise CustomerAuthenticationError()

            if initial_identity is None:

                initial_identity = identity

            elif identity != initial_identity:

                raise CustomerAuthenticationError()

            if authorization_count >= 2:
                raise CustomerAuthenticationError()

            if ownership is not None:

                if identity != ownership.identity:
                    raise CustomerOperationOwnershipError()

                require_operation_ownership(
                    db,
                    ownership=ownership,
                    token=token,
                )

            authorization_count += 1

        transcription_options = {}

        if ownership is not None:

            transcription_options[
                "defer_automatic_language"
            ] = True

        result = self._voice_service.transcribe(
            **scope,
            request=request,
            authorize=authorize,
            **transcription_options,
        )

        if (
            authorization_count != 2
            or initial_identity is None
            or type(result) is not ConversationVoiceResult
            or result.organization_id != organization_id
            or result.employee_id != employee_id
        ):
            raise CustomerAuthenticationError()

        state = require_trusted_language_state(
            result.language_state
        )

        if (
            state.conversation_id != conversation_id
            or state.employee_lifecycle_version
            != initial_identity.employee_lifecycle_version
            or state.conversation_lifecycle_version
            != initial_identity.conversation_lifecycle_version
        ):
            raise CustomerAuthenticationError()

        if type(result.automatic_language_pending) is not bool:

            raise CustomerAuthenticationError()

        if result.automatic_language_pending:

            if ownership is None:
                raise CustomerOperationOwnershipError()

            from app.services.conversation_voice_service import (
                require_pending_automatic_language,
            )

            require_pending_automatic_language(result)

        elif (
            ownership is not None
            and result.language_decision.action == "persist"
        ):

            raise CustomerOperationOwnershipError()

        return AuthenticatedCustomerTranscription(
            identity=initial_identity,
            voice_result=result,
        )
