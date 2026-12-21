from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient
import jwt
from jwt import InvalidTokenError as JWTError
from pydantic import ValidationError
from app.core.config import Settings

from app.api import auth
from app.core import security
from app.db.session import get_db


@pytest.fixture
def configuration(monkeypatch):

    configuration = SimpleNamespace(
        jwt_secret_key="test-only-signing-key-" * 4,
        jwt_algorithm="HS256",
    )

    monkeypatch.setattr(
        security,
        "settings",
        configuration,
    )

    return configuration


def sign(configuration, payload):

    return jwt.encode(
        payload,
        configuration.jwt_secret_key,
        algorithm=configuration.jwt_algorithm,
    )


def valid_payload():

    return {
        "sub": str(uuid4()),
        "exp": int(
            (
                datetime.now(timezone.utc)
                + timedelta(minutes=10)
            ).timestamp()
        ),
    }


def test_valid_token(configuration):

    user_id = str(uuid4())

    token = security.create_access_token(user_id)

    assert (
        security.decode_access_token(token)["sub"]
        == user_id
    )


@pytest.mark.parametrize("claim", ["sub", "exp"])
def test_required_claims(configuration, claim):

    payload = valid_payload()

    del payload[claim]

    with pytest.raises(JWTError):

        security.decode_access_token(
            sign(configuration, payload)
        )


@pytest.mark.parametrize(
    "subject",
    [
        "",
        "invalid",
        None,
        123,
        True,
        "00000000-0000-0000-0000-000000000000",
        str(uuid4()).upper(),
    ],
)
def test_invalid_subject(configuration, subject):

    payload = valid_payload()
    payload["sub"] = subject

    with pytest.raises(JWTError):

        security.decode_access_token(
            sign(configuration, payload)
        )


@pytest.mark.parametrize(
    "expiration",
    [0, -1, None, True, "9999999999", 9999999999.5],
)
def test_invalid_expiration(configuration, expiration):

    payload = valid_payload()
    payload["exp"] = expiration

    with pytest.raises(JWTError):

        security.decode_access_token(
            sign(configuration, payload)
        )


def test_expired_token(configuration):

    payload = valid_payload()

    payload["exp"] = int(
        (
            datetime.now(timezone.utc)
            - timedelta(minutes=1)
        ).timestamp()
    )

    with pytest.raises(JWTError):

        security.decode_access_token(
            sign(configuration, payload)
        )


def test_wrong_signing_key(configuration):

    token = jwt.encode(
        valid_payload(),
        "different-test-signing-key-" * 3,
        algorithm="HS256",
    )

    with pytest.raises(JWTError):

        security.decode_access_token(token)


def test_wrong_algorithm(configuration):

    token = jwt.encode(
        valid_payload(),
        configuration.jwt_secret_key,
        algorithm="HS384",
    )

    with pytest.raises(JWTError):

        security.decode_access_token(token)


@pytest.mark.parametrize(
    "token",
    [None, "", 123, "invalid", "a" * 8193],
)
def test_invalid_token(configuration, token):

    with pytest.raises(JWTError):

        security.decode_access_token(token)


@pytest.mark.parametrize(
    "minutes",
    [0, -1, 1441, True, "60", 1.5],
)
def test_invalid_issuance_lifetime(
    configuration,
    minutes,
):

    with pytest.raises(ValueError):

        security.create_access_token(
            str(uuid4()),
            expires_minutes=minutes,
        )


def test_invalid_issuance_subject(configuration):

    with pytest.raises(ValueError):

        security.create_access_token("invalid-user")


@pytest.mark.parametrize("algorithm", ["HS384", "RS256", "none", ""])
def test_configuration_rejects_unapproved_algorithm(configuration, algorithm):
    with pytest.raises(ValidationError) as error:
        Settings(
            _env_file=None,
            database_url="postgresql://localhost/test",
            jwt_secret_key=configuration.jwt_secret_key,
            jwt_algorithm=algorithm,
        )
    assert [item["loc"] for item in error.value.errors()] == [("jwt_algorithm",)]


def test_short_signing_secret_fails_closed(configuration):
    token = sign(configuration, valid_payload())
    configuration.jwt_secret_key = "too-short"
    with pytest.raises(jwt.InvalidKeyError):
        security.create_access_token(str(uuid4()))
    with pytest.raises(JWTError, match="Invalid or expired token"):
        security.decode_access_token(token)


def test_signed_token_with_unexpected_audience_is_rejected(configuration):
    payload = dict(valid_payload(), aud="another-application")
    with pytest.raises(JWTError, match="Invalid or expired token"):
        security.decode_access_token(sign(configuration, payload))


@pytest.mark.parametrize("minutes", [1, 60, 1440])
def test_access_token_wire_contract(configuration, minutes):
    subject = str(uuid4())
    before = int(datetime.now(timezone.utc).timestamp())
    token = security.create_access_token(subject, expires_minutes=minutes)
    claims = jwt.decode(token, configuration.jwt_secret_key, algorithms=["HS256"])
    after = int(datetime.now(timezone.utc).timestamp())
    assert set(claims) == {"sub", "exp"}
    assert claims["sub"] == subject
    assert type(claims["exp"]) is int
    assert before <= claims["exp"] - minutes * 60 <= after


@pytest.fixture
def registration_client():

    app = FastAPI()
    app.include_router(auth.router)

    database = Mock()

    app.dependency_overrides[get_db] = database

    with TestClient(app) as client:

        yield client, database


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {
            "organization_id": str(uuid4()),
            "name": "Test user",
            "email": "test@example.com",
            "password": "test-password",
        },
        {
            "organization_id": str(uuid4()),
            "role": "admin",
        },
    ],
)
def test_direct_registration_blocked(
    registration_client,
    payload,
):

    client, database = registration_client

    response = client.post(
        "/api/auth/register",
        json=payload,
    )

    assert response.status_code == 403

    assert response.json() == {
        "detail": "An organization invitation is required."
    }

    assert response.headers["cache-control"] == "no-store"

    database.assert_not_called()


def test_invitation_route_preserved(registration_client):

    client, _ = registration_client

    schema = client.get("/openapi.json").json()

    assert "/api/auth/accept-invitation" in schema["paths"]
    assert "/api/auth/login" in schema["paths"]
