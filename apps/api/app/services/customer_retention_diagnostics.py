"""Privacy-safe retention worker diagnostics."""

from app.core.config import settings

from app.services.customer_retention_health import (
    get_customer_retention_health,
)


def get_customer_retention_diagnostics(
    *,
    configuration=None,
):

    configuration = (
        settings
        if configuration is None
        else configuration
    )

    enabled = configuration.customer_retention_worker_enabled

    interval = (
        configuration.customer_retention_worker_interval_seconds
    )

    retry = (
        configuration
        .customer_retention_worker_retry_interval_seconds
    )

    if type(enabled) is not bool:
        raise ValueError("Invalid retention configuration")

    for value in (interval, retry):

        if (
            type(value) is not int
            or not 1 <= value <= 86400
        ):
            raise ValueError("Invalid retention interval")

    stale_after = max(interval, retry) * 2

    health = get_customer_retention_health(
        configuration.customer_retention_worker_heartbeat_path,
        enabled=enabled,
        stale_after_seconds=stale_after,
    )

    return {
        "worker": "customer_retention",
        "enabled": enabled,
        "interval_seconds": interval,
        "retry_interval_seconds": retry,
        "session_batch_limit": 100,
        "counter_batch_limit": 100,
        "health": health,
    }
