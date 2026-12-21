"""Authenticated customer voice admission."""

from datetime import datetime, timezone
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

from app.services.customer_voice_rate_limit import (
    CustomerRateLimitError,
    CustomerRateLimitPersistenceError,
    CustomerRateLimitAdmission,
    admit_customer_voice_request,
)


class CustomerVoiceAdmissionError(Exception):

    def __init__(self):

        super().__init__(
            "Customer voice admission unavailable."
        )


class CustomerVoiceDisabledError(Exception):

    def __init__(self):

        super().__init__(
            "Customer voice service unavailable."
        )


def _configure_transaction(db, configuration):

    lock_timeout = (
        configuration.customer_voice_db_lock_timeout_ms
    )

    statement_timeout = (
        configuration.customer_voice_db_statement_timeout_ms
    )

    if (
        type(lock_timeout) is not int
        or not 100 <= lock_timeout <= 10000
        or type(statement_timeout) is not int
        or not 1000 <= statement_timeout <= 30000
        or lock_timeout > statement_timeout
    ):

        raise CustomerVoiceAdmissionError()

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


def _validate_identity(
    identity,
    *,
    organization_id,
    employee_id,
    conversation_id,
):

    if type(identity) is not CustomerSessionIdentity:

        raise CustomerVoiceAdmissionError()

    if type(identity.session_id) is not UUID:

        raise CustomerVoiceAdmissionError()

    if (
        identity.organization_id != organization_id
        or identity.employee_id != employee_id
        or identity.conversation_id != conversation_id
    ):

        raise CustomerAuthenticationError()

    for version in (
        identity.employee_lifecycle_version,
        identity.conversation_lifecycle_version,
    ):

        if (
            type(version) is not int
            or not 0 <= version <= 9223372036854775807
        ):

            raise CustomerVoiceAdmissionError()

    expiry = identity.expires_at

    if (
        type(expiry) is not datetime
        or expiry.tzinfo is None
        or expiry.utcoffset() is None
    ):

        raise CustomerVoiceAdmissionError()

    if datetime.now(timezone.utc) >= expiry:

        raise CustomerAuthenticationError()


def admit_authenticated_customer_voice(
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

    if (
        configuration.customer_voice_api_enabled is not True
        or configuration.voice_enabled is not True
        or configuration.voice_stt_enabled is not True
        or configuration.voice_stt_provider != "multilingual"
    ):

        raise CustomerVoiceDisabledError()

    if any(
        type(value) is not UUID
        for value in (
            organization_id,
            employee_id,
            conversation_id,
        )
    ):

        raise CustomerAuthenticationError()

    hash_customer_token(token)

    factory = (
        SessionLocal
        if session_factory is None
        else session_factory
    )

    if not callable(factory):

        raise CustomerVoiceAdmissionError()

    try:

        with factory() as db:

            with db.begin():

                _configure_transaction(
                    db,
                    configuration,
                )

                identity = authenticate_customer_session(
                    db,
                    organization_id=organization_id,
                    employee_id=employee_id,
                    conversation_id=conversation_id,
                    token=token,
                )

                scope = {
                    "organization_id": organization_id,
                    "employee_id": employee_id,
                    "conversation_id": conversation_id,
                }

                _validate_identity(identity, **scope)

                admission = admit_customer_voice_request(
                    db,
                    organization_id=organization_id,
                    session_id=identity.session_id,
                    session_limit=(
                        configuration
                        .customer_voice_session_rate_limit
                    ),
                    organization_limit=(
                        configuration
                        .customer_voice_organization_rate_limit
                    ),
                )

                if type(admission) is not CustomerRateLimitAdmission:

                    raise CustomerVoiceAdmissionError()

                _validate_identity(identity, **scope)

            return identity

    except (
        CustomerAuthenticationError,
        CustomerRateLimitError,
        CustomerVoiceAdmissionError,
    ):

        raise

    except CustomerRateLimitPersistenceError:

        raise CustomerVoiceAdmissionError() from None

    except Exception:

        raise CustomerVoiceAdmissionError() from None
