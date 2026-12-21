"""Internal customer generation authorization guard."""

from datetime import datetime, timezone
from uuid import UUID

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    hash_customer_token,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
    authenticate_customer_session,
)


class CustomerGenerationAuthorization:

    def __init__(
        self,
        *,
        identity: CustomerSessionIdentity,
        token: str,
    ):

        if type(identity) is not CustomerSessionIdentity:
            raise CustomerAuthenticationError()

        hash_customer_token(token)

        for value in (
            identity.session_id,
            identity.organization_id,
            identity.employee_id,
            identity.conversation_id,
        ):

            if type(value) is not UUID:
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
            or identity.expires_at <= datetime.now(timezone.utc)
        ):
            raise CustomerAuthenticationError()

        self._identity = identity
        self._token = token
        self._checks = 0

    @property
    def checks(self) -> int:

        return self._checks

    def __call__(self, db):

        if self._checks >= 3:
            raise CustomerAuthenticationError()

        current = authenticate_customer_session(
            db,
            organization_id=self._identity.organization_id,
            employee_id=self._identity.employee_id,
            conversation_id=self._identity.conversation_id,
            token=self._token,
        )

        if (
            type(current) is not CustomerSessionIdentity
            or current != self._identity
            or current.expires_at <= datetime.now(timezone.utc)
        ):
            raise CustomerAuthenticationError()

        self._checks += 1
