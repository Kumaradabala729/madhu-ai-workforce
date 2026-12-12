
"""Security validation for language model provider URLs."""

from ipaddress import IPv6Address
from typing import FrozenSet
from urllib.parse import urlsplit


LOCAL_HTTP_HOSTS: FrozenSet[str] = frozenset(
    {
        "127.0.0.1",
        "::1",
    }
)


class LLMURLSecurityError(ValueError):
    """Raised when an LLM provider URL violates security rules."""


def validate_llm_base_url(
    base_url: str,
    *,
    allow_local_http: bool = False,
) -> str:
    """
    Validate and normalize an LLM provider base URL.

    HTTPS is required by default.

    HTTP is permitted only when explicitly enabled
    and restricted to literal IPv4 or IPv6 loopback
    addresses.

    Embedded credentials, query strings, fragments,
    malformed authorities, invalid ports and control
    characters are rejected.
    """

    if type(allow_local_http) is not bool:
        raise LLMURLSecurityError(
            "Local HTTP permission must be a boolean"
        )

    if not isinstance(base_url, str):
        raise LLMURLSecurityError(
            "Provider base URL must be a string"
        )

    if not base_url.strip():
        raise LLMURLSecurityError(
            "Provider base URL is required"
        )

    if any(
        ord(character) < 32 or ord(character) == 127
        for character in base_url
    ):
        raise LLMURLSecurityError(
            "Provider base URL contains control characters"
        )

    normalized_url = base_url.strip().rstrip("/")

    if any(
        character.isspace()
        for character in normalized_url
    ):
        raise LLMURLSecurityError(
            "Provider base URL contains whitespace"
        )

    if "\\" in normalized_url:
        raise LLMURLSecurityError(
            "Provider base URL contains invalid characters"
        )

    if "?" in normalized_url or "#" in normalized_url:
        raise LLMURLSecurityError(
            "Provider base URL cannot contain a query or fragment"
        )

    try:
        parsed_url = urlsplit(normalized_url)

        scheme = parsed_url.scheme
        hostname = parsed_url.hostname
        port = parsed_url.port
        username = parsed_url.username
        password = parsed_url.password

    except ValueError:
        raise LLMURLSecurityError(
            "Invalid provider base URL"
        ) from None

    if scheme not in ("https", "http"):
        raise LLMURLSecurityError(
            "Unsupported provider URL scheme"
        )

    if not parsed_url.netloc or not hostname:
        raise LLMURLSecurityError(
            "Provider base URL requires a hostname"
        )

    if username is not None or password is not None:
        raise LLMURLSecurityError(
            "Provider base URL cannot contain credentials"
        )

    if "@" in parsed_url.netloc:
        raise LLMURLSecurityError(
            "Provider base URL cannot contain credentials"
        )

    if "%" in parsed_url.netloc:
        raise LLMURLSecurityError(
            "Provider hostname cannot contain encoded characters"
        )

    if parsed_url.query or parsed_url.fragment:
        raise LLMURLSecurityError(
            "Provider base URL cannot contain a query or fragment"
        )

    if parsed_url.netloc.endswith(":"):
        raise LLMURLSecurityError(
            "Provider base URL contains an invalid port"
        )

    if port is not None and not 1 <= port <= 65535:
        raise LLMURLSecurityError(
            "Provider base URL contains an invalid port"
        )

    # --------------------------------------------------
    # EXPLICIT BRACKETED IPV6 VALIDATION
    # --------------------------------------------------

    authority = parsed_url.netloc

    if "[" in authority or "]" in authority:
        if (
            not authority.startswith("[")
            or authority.count("[") != 1
            or authority.count("]") != 1
        ):
            raise LLMURLSecurityError(
                "Invalid bracketed provider hostname"
            )

        closing_bracket = authority.index("]")

        ipv6_literal = authority[1:closing_bracket]

        suffix = authority[closing_bracket + 1:]

        try:
            IPv6Address(ipv6_literal)

        except ValueError:
            raise LLMURLSecurityError(
                "Invalid IPv6 provider hostname"
            ) from None

        if suffix:
            if (
                not suffix.startswith(":")
                or not suffix[1:]
                or not suffix[1:].isascii()
                or not suffix[1:].isdigit()
                or port is None
            ):
                raise LLMURLSecurityError(
                    "Invalid bracketed provider authority"
                )

    # --------------------------------------------------
    # HTTPS POLICY
    # --------------------------------------------------

    if scheme == "https":
        return normalized_url

    # --------------------------------------------------
    # LOCAL HTTP POLICY
    # --------------------------------------------------

    if not allow_local_http:
        raise LLMURLSecurityError(
            "Provider base URL must use HTTPS"
        )

    if hostname not in LOCAL_HTTP_HOSTS:
        raise LLMURLSecurityError(
            "HTTP provider URLs must use a literal loopback address"
        )

    expected_authority = (
        "[::1]"
        if hostname == "::1"
        else "127.0.0.1"
    )

    if port is not None:
        expected_authority = (
            f"{expected_authority}:{port}"
        )

    if parsed_url.netloc != expected_authority:
        raise LLMURLSecurityError(
            "Invalid local HTTP provider authority"
        )

    return normalized_url
