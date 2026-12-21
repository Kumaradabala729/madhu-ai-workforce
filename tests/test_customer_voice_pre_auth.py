from concurrent.futures import ThreadPoolExecutor

import pytest

from app.services.customer_voice_pre_auth import (
    CustomerVoicePreAuthLimiter,
    PreAuthRateLimitError,
    PreAuthCapacityError,
)


class Clock:

    def __init__(self):

        self.now = 0.0

    def __call__(self):

        return self.now


def test_client_limit():

    limiter = CustomerVoicePreAuthLimiter(
        client_limit=2,
        clock=Clock(),
    )

    limiter.admit("192.0.2.1")
    limiter.admit("192.0.2.1")

    with pytest.raises(PreAuthRateLimitError) as error:

        limiter.admit("192.0.2.1")

    assert error.value.retry_after == 60

    limiter.admit("192.0.2.2")


def test_global_limit():

    limiter = CustomerVoicePreAuthLimiter(
        client_limit=2,
        global_limit=3,
        clock=Clock(),
    )

    for index in range(1, 4):

        limiter.admit(f"192.0.2.{index}")

    with pytest.raises(PreAuthRateLimitError):

        limiter.admit("192.0.2.4")


def test_window_reset():

    clock = Clock()

    limiter = CustomerVoicePreAuthLimiter(
        client_limit=1,
        global_limit=1,
        clock=clock,
    )

    limiter.admit("192.0.2.1")

    clock.now = 59.5

    with pytest.raises(PreAuthRateLimitError) as error:

        limiter.admit("192.0.2.1")

    assert error.value.retry_after == 1

    clock.now = 60

    limiter.admit("192.0.2.1")


def test_bounded_client_storage():

    clock = Clock()

    limiter = CustomerVoicePreAuthLimiter(
        max_clients=2,
        clock=clock,
    )

    limiter.admit("192.0.2.1")
    limiter.admit("192.0.2.2")

    for index in range(3, 100):

        with pytest.raises(PreAuthCapacityError):

            limiter.admit(f"192.0.2.{index}")

    assert len(limiter._clients) == 2

    limiter.admit("192.0.2.1")

    clock.now = 60

    limiter.admit("192.0.2.3")

    assert len(limiter._clients) == 1


def test_ipv4_mapped_ipv6():

    limiter = CustomerVoicePreAuthLimiter(
        client_limit=1,
        clock=Clock(),
    )

    limiter.admit("192.0.2.1")

    with pytest.raises(PreAuthRateLimitError):

        limiter.admit("::ffff:192.0.2.1")


def test_ipv6_prefix():

    limiter = CustomerVoicePreAuthLimiter(
        client_limit=1,
        clock=Clock(),
    )

    limiter.admit("2001:db8:1:2::1")

    with pytest.raises(PreAuthRateLimitError):

        limiter.admit("2001:db8:1:2::abcd")

    limiter.admit("2001:db8:1:3::1")


def test_unknown_clients_share_bucket():

    limiter = CustomerVoicePreAuthLimiter(
        client_limit=1,
        clock=Clock(),
    )

    limiter.admit(None)

    for host in (
        "",
        "invalid",
        "a" * 1000,
        "fe80::1%interface",
    ):

        with pytest.raises(PreAuthRateLimitError):

            limiter.admit(host)

    assert len(limiter._clients) == 1


@pytest.mark.parametrize(
    "value",
    [True, -1, float("nan"), float("inf"), "0"],
)
def test_invalid_clock(value):

    limiter = CustomerVoicePreAuthLimiter(
        clock=lambda: value,
    )

    with pytest.raises(PreAuthCapacityError):

        limiter.admit("192.0.2.1")


def test_clock_rollback():

    clock = Clock()
    clock.now = 100

    limiter = CustomerVoicePreAuthLimiter(
        clock=clock,
    )

    limiter.admit("192.0.2.1")

    clock.now = 99

    with pytest.raises(PreAuthCapacityError):

        limiter.admit("192.0.2.1")


@pytest.mark.parametrize(
    "options",
    [
        {"client_limit": 0},
        {"client_limit": True},
        {"global_limit": 0},
        {"max_clients": -1},
        {"max_clients": 65537},
        {"window_seconds": 0},
        {"window_seconds": 3601},
        {"client_limit": 10, "global_limit": 5},
        {"clock": None},
    ],
)
def test_invalid_configuration(options):

    with pytest.raises(ValueError):

        CustomerVoicePreAuthLimiter(**options)


def test_concurrent_admission():

    limiter = CustomerVoicePreAuthLimiter(
        client_limit=20,
        global_limit=20,
        clock=Clock(),
    )

    def attempt(_):

        try:

            limiter.admit("192.0.2.1")
            return True

        except PreAuthRateLimitError:

            return False

    with ThreadPoolExecutor(max_workers=16) as executor:

        results = list(executor.map(attempt, range(200)))

    assert sum(results) == 20
    assert limiter._total == 20
    assert len(limiter._clients) == 1
