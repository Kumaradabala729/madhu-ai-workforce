"""Bounded process-local pre-authentication protection."""

import ipaddress
import math
import time

from threading import Lock


class PreAuthRateLimitError(Exception):

    def __init__(self, retry_after):

        self.retry_after = retry_after

        super().__init__("Too many requests.")


class PreAuthCapacityError(Exception):

    def __init__(self):

        super().__init__("Request admission unavailable.")


class CustomerVoicePreAuthLimiter:

    def __init__(
        self,
        *,
        client_limit=20,
        global_limit=120,
        max_clients=4096,
        window_seconds=60,
        clock=time.monotonic,
    ):

        for value, maximum in (
            (client_limit, 10000),
            (global_limit, 100000),
            (max_clients, 65536),
            (window_seconds, 3600),
        ):

            if (
                type(value) is not int
                or not 1 <= value <= maximum
            ):
                raise ValueError("Invalid admission limit")

        if client_limit > global_limit:
            raise ValueError("Invalid admission configuration")

        if not callable(clock):
            raise ValueError("Invalid admission clock")

        self._client_limit = client_limit
        self._global_limit = global_limit
        self._max_clients = max_clients
        self._window_seconds = window_seconds
        self._clock = clock

        self._lock = Lock()
        self._clients = {}
        self._window = None
        self._total = 0
        self._last_time = None

    @staticmethod
    def _client_key(host):

        if (
            type(host) is not str
            or not 1 <= len(host) <= 64
            or "%" in host
        ):
            return "unknown"

        try:

            address = ipaddress.ip_address(host)

            if isinstance(address, ipaddress.IPv6Address):

                if address.ipv4_mapped is not None:
                    return str(address.ipv4_mapped)

                return str(
                    ipaddress.ip_network(
                        (address, 64),
                        strict=False,
                    )
                )

            return str(address)

        except ValueError:

            return "unknown"

    def admit(self, host):

        key = self._client_key(host)

        with self._lock:

            now = self._clock()

            if (
                type(now) not in (int, float)
                or not math.isfinite(now)
                or now < 0
            ):
                raise PreAuthCapacityError()

            if (
                self._last_time is not None
                and now < self._last_time
            ):
                raise PreAuthCapacityError()

            self._last_time = now

            window = int(now // self._window_seconds)

            if window != self._window:

                self._window = window
                self._clients.clear()
                self._total = 0

            retry_after = max(
                1,
                math.ceil(
                    (window + 1) * self._window_seconds
                    - now
                ),
            )

            if self._total >= self._global_limit:
                raise PreAuthRateLimitError(retry_after)

            count = self._clients.get(key, 0)

            if count >= self._client_limit:
                raise PreAuthRateLimitError(retry_after)

            if (
                key not in self._clients
                and len(self._clients) >= self._max_clients
            ):
                raise PreAuthCapacityError()

            self._clients[key] = count + 1
            self._total += 1


customer_voice_pre_auth = CustomerVoicePreAuthLimiter()
