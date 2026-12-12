
"""Regression tests for LLM provider URL security."""

import pytest

from app.core.llm_url_security import (
    LOCAL_HTTP_HOSTS,
    LLMURLSecurityError,
    validate_llm_base_url,
)


# --------------------------------------------------
# HTTPS URL VALIDATION
# --------------------------------------------------


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (
            "https://api.example.com",
            "https://api.example.com",
        ),
        (
            "https://api.example.com/v1",
            "https://api.example.com/v1",
        ),
        (
            "https://api.example.com/v1/",
            "https://api.example.com/v1",
        ),
        (
            "https://api.example.com/v1///",
            "https://api.example.com/v1",
        ),
        (
            " https://api.example.com/v1/ ",
            "https://api.example.com/v1",
        ),
        (
            "https://api.example.com:443/v1",
            "https://api.example.com:443/v1",
        ),
        (
            "https://api.example.com:8443/v1",
            "https://api.example.com:8443/v1",
        ),
        (
            "https://127.0.0.1:11434/v1",
            "https://127.0.0.1:11434/v1",
        ),
        (
            "https://[::1]:11434/v1",
            "https://[::1]:11434/v1",
        ),
        (
            "https://api.example.com/custom/api/v1",
            "https://api.example.com/custom/api/v1",
        ),
    ],
)
def test_https_urls_are_accepted(
    base_url,
    expected,
):
    assert validate_llm_base_url(base_url) == expected


@pytest.mark.parametrize(
    "allow_local_http",
    [False, True],
)
def test_https_remains_available(
    allow_local_http,
):
    base_url = "https://api.example.com/v1"

    assert validate_llm_base_url(
        base_url,
        allow_local_http=allow_local_http,
    ) == base_url


# --------------------------------------------------
# LOCAL HTTP HOST POLICY
# --------------------------------------------------


def test_local_http_host_allowlist():
    assert LOCAL_HTTP_HOSTS == frozenset(
        {
            "127.0.0.1",
            "::1",
        }
    )


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (
            "http://127.0.0.1:11434/v1",
            "http://127.0.0.1:11434/v1",
        ),
        (
            "http://127.0.0.1:11434/v1/",
            "http://127.0.0.1:11434/v1",
        ),
        (
            " http://127.0.0.1:11434/v1/ ",
            "http://127.0.0.1:11434/v1",
        ),
        (
            "http://127.0.0.1",
            "http://127.0.0.1",
        ),
        (
            "http://127.0.0.1:1/v1",
            "http://127.0.0.1:1/v1",
        ),
        (
            "http://127.0.0.1:65535/v1",
            "http://127.0.0.1:65535/v1",
        ),
        (
            "http://[::1]:11434/v1",
            "http://[::1]:11434/v1",
        ),
        (
            "http://[::1]:11434/v1/",
            "http://[::1]:11434/v1",
        ),
        (
            "http://[::1]",
            "http://[::1]",
        ),
        (
            "http://[::1]:8080/custom/v1",
            "http://[::1]:8080/custom/v1",
        ),
    ],
)
def test_literal_loopback_http_with_opt_in(
    base_url,
    expected,
):
    assert validate_llm_base_url(
        base_url,
        allow_local_http=True,
    ) == expected


@pytest.mark.parametrize(
    "base_url",
    [
        "http://127.0.0.1",
        "http://127.0.0.1:11434/v1",
        "http://[::1]",
        "http://[::1]:11434/v1",
    ],
)
def test_local_http_rejected_by_default(
    base_url,
):
    with pytest.raises(LLMURLSecurityError):
        validate_llm_base_url(base_url)


@pytest.mark.parametrize(
    "base_url",
    [
        "http://127.0.0.1:11434/v1",
        "http://[::1]:11434/v1",
    ],
)
def test_local_http_rejected_when_explicitly_disabled(
    base_url,
):
    with pytest.raises(LLMURLSecurityError):
        validate_llm_base_url(
            base_url,
            allow_local_http=False,
        )


# --------------------------------------------------
# REMOTE AND NON-ALLOWLISTED HTTP HOSTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "http://api.example.com/v1",
        "http://example.com",
        "http://localhost:11434/v1",
        "http://LOCALHOST:11434/v1",
        "http://localhost.:11434/v1",
        "http://127.0.0.2:11434/v1",
        "http://127.0.0.255:11434/v1",
        "http://127.1:11434/v1",
        "http://127.0.0.1.:11434/v1",
        "http://0.0.0.0:11434/v1",
        "http://192.168.1.10:11434/v1",
        "http://10.0.0.1:11434/v1",
        "http://172.16.0.1:11434/v1",
        "http://169.254.169.254",
        "http://8.8.8.8/v1",
        "http://[::]:11434/v1",
        "http://[::2]:11434/v1",
        "http://[2001:db8::1]/v1",
        "http://127.0.0.1.example.com/v1",
        "http://example.com/127.0.0.1",
    ],
)
def test_non_allowlisted_http_hosts_rejected(
    base_url,
):
    with pytest.raises(LLMURLSecurityError):
        validate_llm_base_url(
            base_url,
            allow_local_http=True,
        )


# --------------------------------------------------
# ALTERNATIVE ADDRESS REPRESENTATIONS
# --------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "http://2130706433:11434/v1",
        "http://0x7f000001:11434/v1",
        "http://0177.0.0.1:11434/v1",
        "http://127.000.000.001:11434/v1",
        "http://[::ffff:127.0.0.1]:11434/v1",
        "http://[::ffff:7f00:1]:11434/v1",
        "http://[0:0:0:0:0:0:0:1]:11434/v1",
        "http://%31%32%37.0.0.1:11434/v1",
        "http://127%2e0%2e0%2e1:11434/v1",
        "http://127.0.0.1:011434/v1",
    ],
)
def test_alternative_loopback_representations_rejected(
    base_url,
):
    with pytest.raises(LLMURLSecurityError):
        validate_llm_base_url(
            base_url,
            allow_local_http=True,
        )


# --------------------------------------------------
# INVALID INPUT TYPES
# --------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        None,
        123,
        True,
        False,
        b"https://api.example.com",
        [],
        {},
        "",
        " ",
        "   ",
    ],
)
def test_invalid_url_values_rejected(
    base_url,
):
    with pytest.raises(LLMURLSecurityError):
        validate_llm_base_url(base_url)


@pytest.mark.parametrize(
    "permission",
    [
        None,
        0,
        1,
        "true",
        "false",
        "",
        [],
        {},
    ],
)
def test_local_http_permission_requires_boolean(
    permission,
):
    with pytest.raises(LLMURLSecurityError):
        validate_llm_base_url(
            "https://api.example.com/v1",
            allow_local_http=permission,
        )


# --------------------------------------------------
# UNSUPPORTED SCHEMES AND MISSING HOSTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "ftp://api.example.com/v1",
        "file:///etc/passwd",
        "ws://api.example.com/v1",
        "wss://api.example.com/v1",
        "javascript:alert(1)",
        "data:text/plain,test",
        "//api.example.com/v1",
        "api.example.com/v1",
        "https://",
        "http://",
        "https:///v1",
        "http:///v1",
    ],
)
def test_invalid_schemes_and_missing_hosts_rejected(
    base_url,
):
    with pytest.raises(LLMURLSecurityError):
        validate_llm_base_url(
            base_url,
            allow_local_http=True,
        )


# --------------------------------------------------
# EMBEDDED CREDENTIALS
# --------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "https://user@api.example.com/v1",
        "https://user:password@api.example.com/v1",
        "https://:password@api.example.com/v1",
        "https://@api.example.com/v1",
        "http://user@127.0.0.1/v1",
        "http://user:password@127.0.0.1/v1",
        "http://127.0.0.1@api.example.com/v1",
        "http://api.example.com@127.0.0.1/v1",
    ],
)
def test_embedded_credentials_rejected(
    base_url,
):
    with pytest.raises(LLMURLSecurityError):
        validate_llm_base_url(
            base_url,
            allow_local_http=True,
        )


# --------------------------------------------------
# QUERY AND FRAGMENT RESTRICTIONS
# --------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.example.com/v1?token=test",
        "https://api.example.com/v1?",
        "https://api.example.com/v1#fragment",
        "https://api.example.com/v1#",
        "http://127.0.0.1:11434/v1?token=test",
        "http://127.0.0.1:11434/v1?",
        "http://127.0.0.1:11434/v1#fragment",
        "http://127.0.0.1:11434/v1#",
    ],
)
def test_queries_and_fragments_rejected(
    base_url,
):
    with pytest.raises(LLMURLSecurityError):
        validate_llm_base_url(
            base_url,
            allow_local_http=True,
        )


# --------------------------------------------------
# INVALID PORTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.example.com:0/v1",
        "https://api.example.com:65536/v1",
        "https://api.example.com:99999/v1",
        "https://api.example.com:abc/v1",
        "https://api.example.com:/v1",
        "https://api.example.com:-1/v1",
        "http://127.0.0.1:0/v1",
        "http://127.0.0.1:65536/v1",
        "http://127.0.0.1:abc/v1",
        "http://127.0.0.1:/v1",
        "http://[::1]:99999/v1",
        "http://[::1]:/v1",
    ],
)
def test_invalid_ports_rejected(
    base_url,
):
    with pytest.raises(LLMURLSecurityError):
        validate_llm_base_url(
            base_url,
            allow_local_http=True,
        )


# --------------------------------------------------
# WHITESPACE AND CONTROL CHARACTERS
# --------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "https://api example.com/v1",
        "https://api.example.com/v 1",
        "https://api.example.com/\tv1",
        "https://api.example.com/\nv1",
        "https://api.example.com/\rv1",
        "\nhttps://api.example.com/v1",
        "https://api.example.com/v1\n",
        "https://api.example.com/\x00v1",
        "https://api.example.com/\x1fv1",
        "https://api.example.com/\x7fv1",
        "https://api.example.com/\u00a0v1",
        "http://127.0.0.1:\t11434/v1",
        "http://127.0.0.1:11434/v 1",
        "http://127.0.0.1:11434/\r\nv1",
    ],
)
def test_whitespace_and_control_characters_rejected(
    base_url,
):
    with pytest.raises(LLMURLSecurityError):
        validate_llm_base_url(
            base_url,
            allow_local_http=True,
        )


# --------------------------------------------------
# MALFORMED URL AUTHORITIES
# --------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "https://[::1/v1",
        "https://[invalid]/v1",
        "https://%61pi.example.com/v1",
        "https://api.example.com\\v1",
        "http://127.0.0.1\\@example.com/v1",
        "http://127.0.0.1\\v1",
        "http://[::1/v1",
        "http://[::1%25eth0]:11434/v1",
        "http://[::1]example.com/v1",
        "http://[::1]:11434:80/v1",
    ],
)
def test_malformed_authorities_rejected(
    base_url,
):
    with pytest.raises(LLMURLSecurityError):
        validate_llm_base_url(
            base_url,
            allow_local_http=True,
        )


# --------------------------------------------------
# ERROR SANITIZATION
# --------------------------------------------------


def test_error_does_not_expose_embedded_password():
    secret = "private-password-123"

    base_url = (
        f"https://user:{secret}@api.example.com/v1"
    )

    with pytest.raises(LLMURLSecurityError) as error:
        validate_llm_base_url(base_url)

    assert secret not in str(error.value)
    assert base_url not in str(error.value)


def test_error_does_not_expose_query_token():
    secret = "private-token-123"

    base_url = (
        f"https://api.example.com/v1?token={secret}"
    )

    with pytest.raises(LLMURLSecurityError) as error:
        validate_llm_base_url(base_url)

    assert secret not in str(error.value)
    assert base_url not in str(error.value)


def test_error_does_not_expose_fragment():
    secret = "private-fragment-123"

    base_url = (
        f"https://api.example.com/v1#{secret}"
    )

    with pytest.raises(LLMURLSecurityError) as error:
        validate_llm_base_url(base_url)

    assert secret not in str(error.value)
    assert base_url not in str(error.value)


def test_security_error_is_value_error():
    assert issubclass(
        LLMURLSecurityError,
        ValueError,
    )


# --------------------------------------------------
# NORMALIZATION STABILITY
# --------------------------------------------------


@pytest.mark.parametrize(
    ("base_url", "allow_local_http"),
    [
        (
            " https://api.example.com/v1/// ",
            False,
        ),
        (
            " http://127.0.0.1:11434/v1/// ",
            True,
        ),
        (
            " http://[::1]:11434/v1/// ",
            True,
        ),
    ],
)
def test_url_normalization_is_idempotent(
    base_url,
    allow_local_http,
):
    normalized = validate_llm_base_url(
        base_url,
        allow_local_http=allow_local_http,
    )

    assert validate_llm_base_url(
        normalized,
        allow_local_http=allow_local_http,
    ) == normalized



# --------------------------------------------------
# EXPLICIT IPV6 AUTHORITY REGRESSION TESTS
# --------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "https://[invalid]/v1",
        "https://[localhost]/v1",
        "https://[127.0.0.1]/v1",
        "https://[::gg]/v1",
        "https://[2001:db8:::1]/v1",
        "https://[]/v1",
        "https://[::1]example.com/v1",
        "https://[::1]extra:443/v1",
        "https://example.com[::1]/v1",
        "https://[::1]:443:80/v1",
        "https://[::1]:abc/v1",
        "https://[::1]:/v1",
        "https://[::1]:0/v1",
        "https://[::1]:65536/v1",
        "https://[::1%25eth0]/v1",
        "https://[[::1]]/v1",
    ],
)
def test_invalid_https_ipv6_authorities_rejected(
    base_url,
):
    with pytest.raises(LLMURLSecurityError):
        validate_llm_base_url(base_url)


@pytest.mark.parametrize(
    "base_url",
    [
        "https://[::1]/v1",
        "https://[::1]:443/v1",
        "https://[::1]:11434/v1",
        "https://[2001:db8::1]/v1",
        "https://[2001:db8::1]:8443/v1",
        "https://[2001:DB8::1]/v1",
        "https://[0:0:0:0:0:0:0:1]/v1",
        "https://[::ffff:192.0.2.1]/v1",
    ],
)
def test_valid_https_ipv6_authorities_accepted(
    base_url,
):
    assert validate_llm_base_url(base_url) == base_url
