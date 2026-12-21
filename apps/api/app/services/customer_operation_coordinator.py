"""Customer operation transaction coordination."""

from dataclasses import dataclass, field
from typing import Optional, Union
from uuid import UUID

from app.db.session import SessionLocal

from app.schemas.voice import STTRequest

from app.schemas.customer_voice import (
    CustomerVoiceGeneratedResponse,
)

from app.schemas.customer_language_confirmation import (
    CustomerConfirmationIssuedResponse,
)

from app.services.customer_operation_service import (
    CustomerOperationOwnership,
    CustomerOperationReservation,
    CustomerOperationPersistenceError,
    reserve_customer_operation,
    replay_customer_operation,
    recover_interrupted_customer_operation,
)


CustomerOperationPayload = Union[
    CustomerVoiceGeneratedResponse,
    CustomerConfirmationIssuedResponse,
]


@dataclass(frozen=True)
class CustomerOperationStart:

    reservation: CustomerOperationReservation

    replay: Optional[CustomerOperationPayload] = field(
        default=None,
        repr=False,
    )


class CustomerOperationCoordinator:

    def __init__(self, *, session_factory=None):

        if session_factory is not None and not callable(
            session_factory
        ):
            raise CustomerOperationPersistenceError()

        self._session_factory = (
            SessionLocal
            if session_factory is None
            else session_factory
        )

    def begin(
        self,
        *,
        organization_id: UUID,
        employee_id: UUID,
        conversation_id: UUID,
        token: str,
        idempotency_key: str,
        request: STTRequest,
    ) -> CustomerOperationStart:

        arguments = {
            "organization_id": organization_id,
            "employee_id": employee_id,
            "conversation_id": conversation_id,
            "token": token,
            "idempotency_key": idempotency_key,
            "request": request,
        }

        with self._session_factory() as db:

            with db.begin():

                reservation = reserve_customer_operation(
                    db,
                    **arguments,
                )

                if type(reservation) is not (
                    CustomerOperationReservation
                ):
                    raise CustomerOperationPersistenceError()

                if type(reservation.operation_id) is not UUID:
                    raise CustomerOperationPersistenceError()

                if reservation.status == "reserved":

                    ownership = reservation.ownership

                    if (
                        type(ownership)
                        is not CustomerOperationOwnership
                        or ownership.operation_id
                        != reservation.operation_id
                        or ownership.identity.organization_id
                        != organization_id
                        or ownership.identity.employee_id
                        != employee_id
                        or ownership.identity.conversation_id
                        != conversation_id
                    ):
                        raise CustomerOperationPersistenceError()

                    return CustomerOperationStart(
                        reservation=reservation,
                    )

                if reservation.ownership is not None:
                    raise CustomerOperationPersistenceError()

                if reservation.status == "recovery_required":

                    operation_id = reservation.operation_id

                    reservation = (
                        recover_interrupted_customer_operation(
                            db,
                            operation_id=operation_id,
                            **arguments,
                        )
                    )

                    if (
                        type(reservation)
                        is not CustomerOperationReservation
                        or reservation.operation_id != operation_id
                        or reservation.ownership is not None
                        or reservation.status not in (
                            "processing",
                            "completed",
                            "failed",
                        )
                    ):

                        raise CustomerOperationPersistenceError()

                if reservation.status == "completed":

                    payload = replay_customer_operation(
                        db,
                        operation_id=reservation.operation_id,
                        **arguments,
                    )

                    if type(payload) not in (
                        CustomerVoiceGeneratedResponse,
                        CustomerConfirmationIssuedResponse,
                    ):
                        raise CustomerOperationPersistenceError()

                    return CustomerOperationStart(
                        reservation=reservation,
                        replay=payload,
                    )

                if reservation.status in (
                    "processing",
                    "failed",
                ):

                    return CustomerOperationStart(
                        reservation=reservation,
                    )

                raise CustomerOperationPersistenceError()
