
from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import UUID

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from jwt import InvalidTokenError
from pwdlib import PasswordHash
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.repositories.user_repository import get_user_by_id


password_hash = PasswordHash.recommended()

security = HTTPBearer()
access_tokens = jwt.PyJWT(options={"enforce_minimum_key_length": True})


def hash_password(password: str) -> str:
    return password_hash.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    return password_hash.verify(password, hashed_password)


def _validate_user_identifier(value: str) -> str:

    if type(value) is not str or len(value) != 36:
        raise ValueError("Invalid user identifier")

    parsed = UUID(value)

    if str(parsed) != value or parsed.int == 0:
        raise ValueError("Invalid user identifier")

    return value


def create_access_token(
    user_id: str,
    expires_minutes: int = 60,
) -> str:

    user_id = _validate_user_identifier(user_id)

    if (
        type(expires_minutes) is not int
        or not 1 <= expires_minutes <= 1440
    ):
        raise ValueError("Invalid access token lifetime")

    expire = datetime.now(timezone.utc) + timedelta(
        minutes=expires_minutes
    )

    payload = {
        "sub": user_id,
        "exp": expire,
    }

    return access_tokens.encode(
        payload,
        settings.jwt_secret_key,
        algorithm="HS256",
    )


def decode_access_token(token: str) -> dict:

    if (
        type(token) is not str
        or not 1 <= len(token) <= 8192
    ):
        raise InvalidTokenError("Invalid access token")

    try:

        payload = access_tokens.decode(
            token,
            settings.jwt_secret_key,
            algorithms=["HS256"],
            options={
                "require": ["exp", "sub"],
                "verify_exp": True,
                "verify_sub": True,
            },
        )

        _validate_user_identifier(payload.get("sub"))

        expiration = payload.get("exp")

        if (
            type(expiration) is not int
            or expiration <= datetime.now(
                timezone.utc
            ).timestamp()
        ):
            raise ValueError("Invalid expiration")

        return payload

    except (jwt.PyJWTError, ValueError, TypeError, OverflowError, RecursionError):

        raise InvalidTokenError("Invalid or expired token") from None


def get_current_user_id(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> str:
    token = credentials.credentials

    try:
        payload = decode_access_token(token)
    except InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id: Optional[str] = payload.get("sub")

    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user_id


def get_current_user(
    user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    user = get_user_by_id(db, user_id)

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user

def require_admin(
    current_user=Depends(get_current_user),
):
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )

    return current_user
def require_same_organization(
    organization_id: str,
    current_user=Depends(get_current_user),
):
    if str(current_user.organization_id) != organization_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied for this organization",
        )

    return current_user
