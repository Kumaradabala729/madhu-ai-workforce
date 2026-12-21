from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from uuid import UUID, uuid4

import pytest

from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError

from app.models.organization import Organization
from app.models.user import User

from app.schemas.organization_onboarding import (
    OrganizationOnboardingRequest,
)

from app.services import organization_onboarding as service


@pytest.fixture
def payload():

    return {
        "organization_name": "MADHU Test Institute",
        "organization_slug": "madhu-test-institute",
        "owner_name": "Test Administrator",
        "owner_email": "OWNER@example.com",
        "password": "Test-password-12345",
    }


@pytest.fixture
def context(monkeypatch, payload):

    request = OrganizationOnboardingRequest(**payload)

    db = MagicMock()
    db.__enter__.return_value = db

    transaction = db.begin.return_value
    transaction.__exit__.return_value = False

    factory = Mock(return_value=db)

    hasher = Mock(return_value="test-encoded-password")

    monkeypatch.setattr(
        service,
        "hash_password",
        hasher,
    )

    return SimpleNamespace(
        request=request,
        db=db,
        factory=factory,
        transaction=transaction,
        hasher=hasher,
    )


def execute(context):

    return service.create_organization_with_owner(
        context.request,
        session_factory=context.factory,
    )


def test_successful_atomic_onboarding(context):

    result = execute(context)

    assert context.db.add.call_count == 2
    assert context.db.flush.call_count == 2

    organization = context.db.add.call_args_list[0].args[0]
    owner = context.db.add.call_args_list[1].args[0]

    assert isinstance(organization, Organization)
    assert isinstance(owner, User)

    assert type(organization.id) is UUID
    assert type(owner.id) is UUID
    assert owner.id != organization.id

    assert owner.organization_id == organization.id
    assert owner.role == "admin"
    assert owner.email == "owner@example.com"

    assert owner.password_hash == "test-encoded-password"

    assert result.organization_id == organization.id
    assert result.owner_id == owner.id
    assert result.owner_role == "admin"

    context.db.begin.assert_called_once()

    context.transaction.__exit__.assert_called_once_with(
        None, None, None
    )

    context.db.commit.assert_not_called()

    context.hasher.assert_called_once_with(
        context.request.password.get_secret_value()
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("organization_id", str(uuid4())),
        ("owner_id", str(uuid4())),
        ("role", "admin"),
        ("owner_role", "admin"),
        ("password_hash", "injected-hash"),
        ("is_superuser", True),
        ("permissions", ["all"]),
    ],
)
def test_privilege_and_tenant_injection_rejected(
    payload,
    field,
    value,
):

    payload[field] = value

    with pytest.raises(ValidationError):

        OrganizationOnboardingRequest(**payload)


@pytest.mark.parametrize(
    "slug",
    [
        "",
        "a",
        "UpperCase",
        "invalid slug",
        "../admin",
        "-leading",
        "trailing-",
        "double--hyphen",
        "a" * 101,
    ],
)
def test_invalid_slug(payload, slug):

    payload["organization_slug"] = slug

    with pytest.raises(ValidationError):

        OrganizationOnboardingRequest(**payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("organization_name", "   "),
        ("organization_name", "a" * 256),
        ("owner_name", " "),
        ("owner_name", "name\ninvalid"),
        ("owner_email", "invalid-email"),
        ("password", "short"),
        ("password", " " * 12),
        ("password", "x" * 129),
    ],
)
def test_invalid_fields(payload, field, value):

    payload[field] = value

    with pytest.raises(ValidationError):

        OrganizationOnboardingRequest(**payload)


def test_password_not_serialized(payload):

    request = OrganizationOnboardingRequest(**payload)

    assert "password" not in request.model_dump()
    assert payload["password"] not in repr(request)
    assert payload["password"] not in request.model_dump_json()


def test_name_normalization(payload):

    payload["owner_name"] = "  Test Owner  "

    request = OrganizationOnboardingRequest(**payload)

    assert request.owner_name == "Test Owner"
    assert request.owner_email == "owner@example.com"


def test_invalid_request_never_opens_database(context):

    with pytest.raises(
        service.OrganizationOnboardingValidationError
    ):

        service.create_organization_with_owner(
            {},
            session_factory=context.factory,
        )

    context.factory.assert_not_called()
    context.hasher.assert_not_called()


def test_constructed_invalid_schema_rejected(context):

    request = context.request.model_copy(
        update={"organization_slug": "../invalid"}
    )

    with pytest.raises(
        service.OrganizationOnboardingValidationError
    ):

        service.create_organization_with_owner(
            request,
            session_factory=context.factory,
        )

    context.factory.assert_not_called()
    context.hasher.assert_not_called()


def test_hashing_failure_never_opens_database(context):

    context.hasher.side_effect = RuntimeError(
        "private-password-details"
    )

    with pytest.raises(
        service.OrganizationOnboardingPersistenceError
    ) as error:

        execute(context)

    assert "private-" not in str(error.value)

    context.factory.assert_not_called()


@pytest.mark.parametrize(
    "encoded",
    [None, "", "x" * 256, "Test-password-12345"],
)
def test_invalid_password_hash(context, encoded):

    context.hasher.return_value = encoded

    with pytest.raises(
        service.OrganizationOnboardingPersistenceError
    ):

        execute(context)

    context.factory.assert_not_called()


@pytest.mark.parametrize("failed_flush", [1, 2])
def test_integrity_conflict_exits_transaction(
    context,
    failed_flush,
):

    failure = IntegrityError(
        "private-statement",
        {},
        Exception("private-database-details"),
    )

    context.db.flush.side_effect = (
        [failure]
        if failed_flush == 1
        else [None, failure]
    )

    with pytest.raises(
        service.OrganizationOnboardingConflictError
    ) as error:

        execute(context)

    assert "private-" not in str(error.value)

    assert context.transaction.__exit__.call_args.args[0] is (
        IntegrityError
    )

    assert context.db.add.call_count == failed_flush

    context.db.commit.assert_not_called()


def test_second_insert_failure(context):

    context.db.flush.side_effect = [
        None,
        RuntimeError("private-database-details"),
    ]

    with pytest.raises(
        service.OrganizationOnboardingPersistenceError
    ) as error:

        execute(context)

    assert "private-" not in str(error.value)

    assert context.transaction.__exit__.call_args.args[0] is (
        RuntimeError
    )


def test_commit_failure_does_not_return_success(context):

    context.transaction.__exit__.side_effect = RuntimeError(
        "private-commit-details"
    )

    with pytest.raises(
        service.OrganizationOnboardingPersistenceError
    ) as error:

        execute(context)

    assert "private-" not in str(error.value)


def test_modified_owner_scope_rejected(context):

    def flush():

        if context.db.add.call_count == 2:

            owner = context.db.add.call_args.args[0]
            owner.organization_id = uuid4()

    context.db.flush.side_effect = flush

    with pytest.raises(
        service.OrganizationOnboardingPersistenceError
    ):

        execute(context)


def test_modified_owner_role_rejected(context):

    def flush():

        if context.db.add.call_count == 2:

            owner = context.db.add.call_args.args[0]
            owner.role = "member"

    context.db.flush.side_effect = flush

    with pytest.raises(
        service.OrganizationOnboardingPersistenceError
    ):

        execute(context)


def test_response_contains_no_credentials(context):

    result = execute(context)

    serialized = result.model_dump_json()

    assert "password" not in serialized
    assert "token" not in serialized
    assert "test-encoded-password" not in serialized
