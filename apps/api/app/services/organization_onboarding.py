"""Atomic trusted organization and initial owner creation."""

from uuid import uuid4

from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError

from app.core.security import hash_password
from app.db.session import SessionLocal
from app.models.organization import Organization
from app.models.user import User

from app.schemas.organization_onboarding import (
    OrganizationOnboardingRequest,
    OrganizationOnboardingResult,
)


class OrganizationOnboardingError(Exception):

    def __init__(self):

        super().__init__("Organization onboarding failed.")


class OrganizationOnboardingValidationError(
    OrganizationOnboardingError
):
    pass


class OrganizationOnboardingConflictError(
    OrganizationOnboardingError
):
    pass


class OrganizationOnboardingPersistenceError(
    OrganizationOnboardingError
):
    pass


def create_organization_with_owner(
    request: OrganizationOnboardingRequest,
    *,
    session_factory=None,
) -> OrganizationOnboardingResult:

    if type(request) is not OrganizationOnboardingRequest:
        raise OrganizationOnboardingValidationError()

    try:

        validated = OrganizationOnboardingRequest.model_validate(
            request
        )

    except (ValidationError, ValueError, TypeError):

        raise OrganizationOnboardingValidationError() from None

    factory = (
        SessionLocal
        if session_factory is None
        else session_factory
    )

    if not callable(factory):
        raise OrganizationOnboardingValidationError()

    try:

        encoded_password = hash_password(
            validated.password.get_secret_value()
        )

        if (
            type(encoded_password) is not str
            or not 1 <= len(encoded_password) <= 255
            or encoded_password
            == validated.password.get_secret_value()
        ):
            raise OrganizationOnboardingPersistenceError()

        organization_id = uuid4()
        owner_id = uuid4()

        with factory() as db:

            with db.begin():

                organization = Organization(
                    id=organization_id,
                    name=validated.organization_name,
                    slug=validated.organization_slug,
                )

                db.add(organization)
                db.flush()

                owner = User(
                    id=owner_id,
                    organization_id=organization_id,
                    name=validated.owner_name,
                    email=validated.owner_email,
                    password_hash=encoded_password,
                    role="admin",
                )

                db.add(owner)
                db.flush()

                if (
                    organization.id != organization_id
                    or owner.id != owner_id
                    or owner.organization_id != organization_id
                    or owner.role != "admin"
                    or organization.name
                    != validated.organization_name
                    or organization.slug
                    != validated.organization_slug
                    or owner.name != validated.owner_name
                    or owner.email != validated.owner_email
                    or owner.password_hash != encoded_password
                ):
                    raise OrganizationOnboardingPersistenceError()

                result = OrganizationOnboardingResult(
                    organization_id=organization.id,
                    organization_name=organization.name,
                    organization_slug=organization.slug,
                    owner_id=owner.id,
                    owner_name=owner.name,
                    owner_email=owner.email,
                    owner_role=owner.role,
                )

                result.model_dump_json()

        return result

    except IntegrityError:

        raise OrganizationOnboardingConflictError() from None

    except OrganizationOnboardingPersistenceError:

        raise

    except Exception:

        raise OrganizationOnboardingPersistenceError() from None
