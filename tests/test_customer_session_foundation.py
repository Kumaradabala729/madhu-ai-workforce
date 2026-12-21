import hashlib
import re

from datetime import timedelta

import pytest

from sqlalchemy import ForeignKeyConstraint, UniqueConstraint
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from app.models import AIEmployee, Conversation, CustomerSession

from app.services.customer_credentials import (
    CUSTOMER_SESSION_TTL,
    CustomerAuthenticationError,
    generate_customer_credential,
    hash_customer_token,
)


def test_customer_token_format():

    credential = generate_customer_credential()

    assert len(credential.raw_token) == 48

    assert re.fullmatch(
        r"mdcs_[A-Za-z0-9_-]{43}",
        credential.raw_token,
    )


def test_customer_token_hash():

    credential = generate_customer_credential()

    expected = hashlib.sha256(
        credential.raw_token.encode("ascii")
    ).hexdigest()

    assert credential.token_hash == expected
    assert len(expected) == 64


def test_customer_token_hash_is_deterministic():

    credential = generate_customer_credential()

    assert hash_customer_token(
        credential.raw_token
    ) == credential.token_hash


def test_customer_tokens_are_unique():

    credentials = [
        generate_customer_credential()
        for _ in range(1000)
    ]

    assert len({
        item.raw_token for item in credentials
    }) == 1000

    assert len({
        item.token_hash for item in credentials
    }) == 1000


def test_credential_repr_redacts_secrets():

    credential = generate_customer_credential()

    assert credential.raw_token not in repr(credential)
    assert credential.token_hash not in repr(credential)


def test_customer_session_lifetime():

    assert CUSTOMER_SESSION_TTL == timedelta(minutes=60)


@pytest.mark.parametrize(
    "token",
    [
        None,
        True,
        123,
        b"invalid",
        "",
        " ",
        "mdcs_",
        "mdcs_" + "A" * 42,
        "mdcs_" + "A" * 44,
        "mdcs_" + "!" * 43,
        "mdcs_" + "A" * 42 + "B",
        "mdcs_" + "A" * 42 + "=",
        "mdcs_" + "A" * 42 + chr(233),
        "mdcs_" + "A" * 42 + "\n",
        "Bearer " + "A" * 43,
        "eyJhbGciOiJIUzI1NiJ9.invalid.invalid",
        pytest.param(
            "A" * 100000,
            id="oversized-token-100000",
        ),
    ],
)
def test_invalid_customer_token_rejected(token):

    with pytest.raises(
        CustomerAuthenticationError,
        match="^Invalid customer credentials[.]$",
    ):
        hash_customer_token(token)


def test_token_error_does_not_expose_input():

    invalid = "private-invalid-credential"

    with pytest.raises(
        CustomerAuthenticationError
    ) as error:

        hash_customer_token(invalid)

    assert invalid not in str(error.value)


@pytest.mark.parametrize(
    "model,name,columns",
    [
        (
            AIEmployee,
            "uq_ai_employee_org_id",
            ["organization_id", "id"],
        ),
        (
            Conversation,
            "uq_conversation_org_employee_id",
            ["organization_id", "ai_employee_id", "id"],
        ),
    ],
)
def test_composite_unique_constraints(
    model,
    name,
    columns,
):

    constraint = next(
        item
        for item in model.__table__.constraints
        if item.name == name
    )

    assert isinstance(constraint, UniqueConstraint)
    assert list(constraint.columns.keys()) == columns


@pytest.mark.parametrize(
    "model,name,columns,targets,ondelete",
    [
        (
            Conversation,
            "fk_conversation_employee_scope",
            ["organization_id", "ai_employee_id"],
            [
                "ai_employees.organization_id",
                "ai_employees.id",
            ],
            None,
        ),
        (
            CustomerSession,
            "fk_customer_session_employee_scope",
            ["organization_id", "ai_employee_id"],
            [
                "ai_employees.organization_id",
                "ai_employees.id",
            ],
            "CASCADE",
        ),
        (
            CustomerSession,
            "fk_customer_session_conversation_scope",
            [
                "organization_id",
                "ai_employee_id",
                "conversation_id",
            ],
            [
                "conversations.organization_id",
                "conversations.ai_employee_id",
                "conversations.id",
            ],
            "CASCADE",
        ),
    ],
)
def test_composite_scope_foreign_keys(
    model,
    name,
    columns,
    targets,
    ondelete,
):

    constraint = next(
        item
        for item in model.__table__.constraints
        if item.name == name
    )

    assert isinstance(
        constraint,
        ForeignKeyConstraint,
    )

    assert list(constraint.columns.keys()) == columns

    assert [
        item.target_fullname
        for item in constraint.elements
    ] == targets

    assert constraint.ondelete == ondelete


@pytest.mark.parametrize(
    "model",
    [AIEmployee, Conversation, CustomerSession],
)
def test_postgresql_model_compilation(model):

    sql = str(
        CreateTable(model.__table__).compile(
            dialect=postgresql.dialect()
        )
    )

    assert "CREATE TABLE" in sql


def test_no_plaintext_token_database_column():

    columns = CustomerSession.__table__.columns

    assert "token_hash" in columns
    assert "raw_token" not in columns
    assert "token" not in columns
    assert columns.token_hash.type.length == 64
