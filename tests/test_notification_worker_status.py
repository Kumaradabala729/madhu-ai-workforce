import json

from unittest.mock import Mock

import pytest

from app.workers import notification_worker_status as cli


@pytest.fixture
def diagnostics():

    return {
        "worker": {
            "interval_seconds": 300,
            "stale_after_seconds": 900,
        },
        "heartbeat": {
            "exists": True,
            "path": "private-heartbeat-path",
            "health": {
                "status": "healthy",
                "age_seconds": 30,
                "checked_count": 10,
                "created_count": 4,
                "last_error": "private-database-credentials",
            },
        },
        "log": {
            "exists": True,
            "size_bytes": 2048,
            "path": "private-log-path",
        },
    }


@pytest.mark.parametrize(
    "status",
    ["healthy", "failed", "stale", "not_started"],
)
def test_supported_statuses(
    monkeypatch,
    diagnostics,
    status,
):

    diagnostics["heartbeat"]["health"]["status"] = status

    monkeypatch.setattr(
        cli,
        "get_worker_diagnostics",
        Mock(return_value=diagnostics),
    )

    result = cli.build_local_status()

    assert result["status"] == status
    assert result["worker"] == "notification"
    assert result["interval_seconds"] == 300
    assert result["checked_count"] == 10
    assert result["created_count"] == 4
    assert result["log_size_bytes"] == 2048


def test_private_information_excluded(
    monkeypatch,
    diagnostics,
    capsys,
):

    monkeypatch.setattr(
        cli,
        "get_worker_diagnostics",
        Mock(return_value=diagnostics),
    )

    assert cli.main() == 0

    output = capsys.readouterr().out

    assert "private-" not in output
    assert "last_error" not in output
    assert "path" not in output

    assert json.loads(output)["status"] == "healthy"


@pytest.mark.parametrize(
    "value",
    [True, -1, "10", float("nan"), float("inf"), None],
)
def test_invalid_metric_excluded(
    monkeypatch,
    diagnostics,
    value,
):

    diagnostics["heartbeat"]["health"]["checked_count"] = value

    monkeypatch.setattr(
        cli,
        "get_worker_diagnostics",
        Mock(return_value=diagnostics),
    )

    assert cli.build_local_status()["checked_count"] is None


@pytest.mark.parametrize(
    "status",
    ["private-status", None, {}, 1],
)
def test_invalid_status_rejected(
    monkeypatch,
    diagnostics,
    status,
    capsys,
):

    diagnostics["heartbeat"]["health"]["status"] = status

    monkeypatch.setattr(
        cli,
        "get_worker_diagnostics",
        Mock(return_value=diagnostics),
    )

    assert cli.main() == 1

    assert capsys.readouterr().out.strip() == (
        "Notification worker diagnostics unavailable."
    )


def test_internal_error_sanitized(monkeypatch, capsys):

    monkeypatch.setattr(
        cli,
        "get_worker_diagnostics",
        Mock(
            side_effect=RuntimeError(
                "private-database-credentials"
            )
        ),
    )

    assert cli.main() == 1

    assert "private-" not in capsys.readouterr().out
