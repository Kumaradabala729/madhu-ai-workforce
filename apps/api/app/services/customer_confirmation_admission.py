
"""Authenticated confirmation admission and DB protection."""

from uuid import UUID

from sqlalchemy import text

from app.core.config import settings
from app.db.session import SessionLocal

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    hash_customer_token,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
    authenticate_customer_session,
)

from app.services.customer_voice_admission import (
    _validate_identity,
)

from app.services.customer_voice_rate_limit import (
    CustomerRateLimitAdmission,
    CustomerRateLimitError,
    admit_customer_confirmation_request,
)


class CustomerConfirmationAdmissionError(Exception):

    def __init__(self):

        super().__init__(
            "Language confirmation admission unavailable."
        )


def configure_confirmation_transaction(
    db,
    configuration=None,
):

    configuration = (
        settings
        if configuration is None
        else configuration
    )

    try:

        lock_timeout = (
            configuration
            .customer_confirmation_db_lock_timeout_ms
        )

        statement_timeout = (
            configuration
            .customer_confirmation_db_statement_timeout_ms
        )

        if (
            type(lock_timeout) is not int
            or not 100 <= lock_timeout <= 10000
            or type(statement_timeout) is not int
            or not 1000 <= statement_timeout <= 30000
            or lock_timeout > statement_timeout
        ):

            raise CustomerConfirmationAdmissionError()

        db.execute(
            text(
                "SELECT set_config("
                "'lock_timeout', :value, true)"
            ),
            {"value": f"{lock_timeout}ms"},
        )

        db.execute(
            text(
                "SELECT set_config("
                "'statement_timeout', :value, true)"
            ),
            {"value": f"{statement_timeout}ms"},
        )

    except CustomerConfirmationAdmissionError:

        raise

    except Exception:

        raise CustomerConfirmationAdmissionError() from None


def admit_authenticated_customer_confirmation(
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    token: str,
    session_factory=None,
    configuration=None,
) -> CustomerSessionIdentity:

    configuration = (
        settings
        if configuration is None
        else configuration
    )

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

    factory = (
        SessionLocal
        if session_factory is None
        else session_factory
    )

    if not callable(factory):

        raise CustomerConfirmationAdmissionError()

    try:

        with factory() as db:

            with db.begin():

                configure_confirmation_transaction(
                    db,
                    configuration,
                )

                identity = authenticate_customer_session(
                    db,
                    **scope,
                    token=token,
                )

                _validate_identity(identity, **scope)

                admission = (
                    admit_customer_confirmation_request(
                        db,
                        organization_id=organization_id,
                        session_id=identity.session_id,
                        session_limit=(
                            configuration
                            .customer_confirmation_session_rate_limit
                        ),
                        organization_limit=(
                            configuration
                            .customer_confirmation_organization_rate_limit
                        ),
                    )
                )

                if type(admission) is not CustomerRateLimitAdmission:

                    raise CustomerConfirmationAdmissionError()

                _validate_identity(identity, **scope)

            return identity

    except (
        CustomerAuthenticationError,
        CustomerRateLimitError,
        CustomerConfirmationAdmissionError,
    ):

        raise

    except Exception:

        raise CustomerConfirmationAdmissionError() from None
