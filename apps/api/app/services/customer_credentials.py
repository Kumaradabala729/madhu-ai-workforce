"""Secure opaque customer session credentials."""

import base64
import hashlib
import re
import secrets

from dataclasses import dataclass, field
from datetime import timedelta


CUSTOMER_TOKEN_PREFIX = "mdcs_"
CUSTOMER_TOKEN_BYTES = 32
CUSTOMER_SESSION_TTL = timedelta(minutes=60)

TOKEN_PATTERN = re.compile(
    r"mdcs_[A-Za-z0-9_-]{43}",
    flags=re.ASCII,
)


class CustomerAuthenticationError(Exception):

    def __init__(self):
        super().__init__("Invalid customer credentials.")


@dataclass(frozen=True)
class CustomerCredential:

    raw_token: str = field(repr=False)
    token_hash: str = field(repr=False)


def hash_customer_token(token: str) -> str:
    """Validate canonical token encoding and return its hash."""

    if (
        type(token) is not str
        or len(token) != 48
        or TOKEN_PATTERN.fullmatch(token) is None
    ):
        raise CustomerAuthenticationError()

    encoded = token[len(CUSTOMER_TOKEN_PREFIX):]

    try:

        decoded = base64.b64decode(
            encoded + "=",
            altchars=b"-_",
            validate=True,
        )

        canonical = (
            base64.urlsafe_b64encode(decoded)
            .decode("ascii")
            .rstrip("=")
        )

    except (ValueError, TypeError):
        raise CustomerAuthenticationError() from None

    if (
        len(decoded) != CUSTOMER_TOKEN_BYTES
        or canonical != encoded
    ):
        raise CustomerAuthenticationError()

    return hashlib.sha256(
        token.encode("ascii")
    ).hexdigest()


def generate_customer_credential() -> CustomerCredential:
    """Generate a new credential for one-time delivery."""

    token = (
        CUSTOMER_TOKEN_PREFIX
        + secrets.token_urlsafe(CUSTOMER_TOKEN_BYTES)
    )

    return CustomerCredential(
        raw_token=token,
        token_hash=hash_customer_token(token),
    )
