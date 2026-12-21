"""Idempotent customer voice execution entry point."""

from dataclasses import dataclass, field
from typing import Literal, Optional
from uuid import UUID

from app.db.session import SessionLocal
from app.schemas.voice import STTRequest

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)

from app.schemas.customer_language_confirmation import (
    CustomerConfirmationIssuedResponse,
)

from app.services.customer_operation_coordinator import (
    CustomerOperationCoordinator,
    CustomerOperationPayload,
    CustomerOperationStart,
)

from app.services.customer_operation_service import (
    CustomerOperationOwnership,
    CustomerOperationPersistenceError,
    CustomerOperationReservation,
)

from app.services.customer_operation_fingerprint import (
    build_operation_fingerprint,
)


@dataclass(frozen=True)
class IdempotentCustomerVoiceOutcome:

    operation_id: UUID

    status: Literal[
        "completed",
        "processing",
        "failed",
        "recovery_required",
    ]

    payload: Optional[CustomerOperationPayload] = field(
        default=None,
        repr=False,
    )

    replayed: bool = False


class IdempotentCustomerVoiceService:

    def __init__(
        self,
        *,
        executor,
        session_factory=None,
    ):

        if not callable(executor):
            raise CustomerOperationPersistenceError()

        self._executor = executor

        self._coordinator = CustomerOperationCoordinator(
            session_factory=(
                SessionLocal
                if session_factory is None
                else session_factory
            ),
        )

    def process(
        self,
        *,
        organization_id: UUID,
        employee_id: UUID,
        conversation_id: UUID,
        token: str,
        idempotency_key: str,
        request: STTRequest,
    ) -> IdempotentCustomerVoiceOutcome:

        fingerprint = build_operation_fingerprint(
            idempotency_key=idempotency_key,
            request=request,
        )

        scope = {
            "organization_id": organization_id,
            "employee_id": employee_id,
            "conversation_id": conversation_id,
        }

        start = self._coordinator.begin(
            **scope,
            token=token,
            idempotency_key=idempotency_key,
            request=request,
        )

        if type(start) is not CustomerOperationStart:
            raise CustomerOperationPersistenceError()

        reservation = start.reservation

        if (
            type(reservation) is not CustomerOperationReservation
            or type(reservation.operation_id) is not UUID
        ):
            raise CustomerOperationPersistenceError()

        if reservation.status == "reserved":

            ownership = reservation.ownership

            if (
                type(ownership) is not CustomerOperationOwnership
                or ownership.operation_id != reservation.operation_id
                or ownership.fingerprint != fingerprint
                or start.replay is not None
            ):
                raise CustomerOperationPersistenceError()

            payload = self._executor(
                **scope,
                token=token,
                request=request,
                ownership=ownership,
            )

            if type(payload) not in (
                CustomerVoiceGeneratedResponse,
                CustomerConfirmationIssuedResponse,
            ):
                raise CustomerOperationPersistenceError()

            # Read the committed operation instead of trusting
            # the executor's return value alone.

            verified = self._coordinator.begin(
                **scope,
                token=token,
                idempotency_key=idempotency_key,
                request=request,
            )

            if (
                type(verified) is not CustomerOperationStart
                or type(verified.reservation)
                is not CustomerOperationReservation
                or verified.reservation.status != "completed"
                or verified.reservation.operation_id
                != reservation.operation_id
                or verified.reservation.ownership is not None
                or type(verified.replay) is not type(payload)
                or verified.replay != payload
            ):
                raise CustomerOperationPersistenceError()

            return IdempotentCustomerVoiceOutcome(
                operation_id=reservation.operation_id,
                status="completed",
                payload=verified.replay,
            )

        if reservation.ownership is not None:
            raise CustomerOperationPersistenceError()

        if reservation.status == "completed":

            if type(start.replay) not in (
                CustomerVoiceGeneratedResponse,
                CustomerConfirmationIssuedResponse,
            ):
                raise CustomerOperationPersistenceError()

            return IdempotentCustomerVoiceOutcome(
                operation_id=reservation.operation_id,
                status="completed",
                payload=start.replay,
                replayed=True,
            )

        if (
            reservation.status in (
                "processing",
                "failed",
                "recovery_required",
            )
            and start.replay is None
        ):

            return IdempotentCustomerVoiceOutcome(
                operation_id=reservation.operation_id,
                status=reservation.status,
            )

        raise CustomerOperationPersistenceError()

def create_idempotent_customer_voice_service(
    *,
    voice_service=None,
    session_factory=None,
) -> IdempotentCustomerVoiceService:

    """Construct the ownership-protected customer voice pipeline."""

    from app.services.customer_voice_orchestration import (
        CustomerVoiceOrchestration,
    )

    factory = (
        SessionLocal
        if session_factory is None
        else session_factory
    )

    if not callable(factory):
        raise CustomerOperationPersistenceError()

    orchestration = CustomerVoiceOrchestration(
        voice_service=voice_service,
        session_factory=factory,
    )

    return IdempotentCustomerVoiceService(
        executor=orchestration.execute_owned,
        session_factory=factory,
    )
