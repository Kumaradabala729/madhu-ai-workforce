from types import SimpleNamespace

import pytest

from app.services.customer_retention_diagnostics import (
    get_customer_retention_diagnostics,
)

from app.workers.customer_retention_heartbeat import (
    write_retention_heartbeat,
)


@pytest.fixture
def configuration(tmp_path):

    return SimpleNamespace(
        customer_retention_worker_enabled=True,
        customer_retention_worker_interval_seconds=900,
        customer_retention_worker_retry_interval_seconds=60,
        customer_retention_worker_heartbeat_path=(
            tmp_path / "private-heartbeat"
        ),
    )


def diagnostics(configuration):

    return get_customer_retention_diagnostics(
        configuration=configuration,
    )


def test_disabled(configuration):

    configuration.customer_retention_worker_enabled = False

    result = diagnostics(configuration)

    assert result["enabled"] is False
    assert result["health"]["status"] == "disabled"


def test_not_started(configuration):

    result = diagnostics(configuration)

    assert result["health"]["status"] == "not_started"
    assert result["interval_seconds"] == 900
    assert result["retry_interval_seconds"] == 60
    assert result["health"]["stale_after_seconds"] == 1800


def test_successful_cycle(configuration):

    write_retention_heartbeat(
        configuration.customer_retention_worker_heartbeat_path,
        status="success",
        deleted_sessions=5,
        deleted_counters=8,
    )

    result = diagnostics(configuration)

    assert result["health"]["status"] == "healthy"
    assert result["health"]["deleted_sessions"] == 5
    assert result["health"]["deleted_counters"] == 8


def test_private_path_excluded(configuration):

    result = diagnostics(configuration)

    assert "private-heartbeat" not in repr(result)

    assert str(
        configuration.customer_retention_worker_heartbeat_path
    ) not in repr(result)


@pytest.mark.parametrize(
    "value",
    [True, 0, -1, 86401, "900", None],
)
def test_invalid_interval(configuration, value):

    configuration.customer_retention_worker_interval_seconds = value

    with pytest.raises(ValueError):

        diagnostics(configuration)


def test_retry_interval_controls_threshold(configuration):

    configuration.customer_retention_worker_retry_interval_seconds = 1200

    result = diagnostics(configuration)

    assert result["health"]["stale_after_seconds"] == 2400


def test_invalid_enabled(configuration):

    configuration.customer_retention_worker_enabled = "true"

    with pytest.raises(ValueError):

        diagnostics(configuration)
