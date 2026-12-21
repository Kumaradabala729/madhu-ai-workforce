
from datetime import datetime, timezone
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.services import customer_voice_rate_limit as service


@pytest.mark.parametrize(
    "function_name, expected_scopes, expected_limits",
    [
        (
            "admit_customer_voice_request",
            ["organization", "session"],
            [30, 6],
        ),
        (
            "admit_customer_confirmation_request",
            ["confirm_org", "confirm_session"],
            [60, 10],
        ),
    ],
)
def test_independent_counter_scopes(
    monkeypatch,
    function_name,
    expected_scopes,
    expected_limits,
):

    db = Mock()

    organization_id = uuid4()
    session_id = uuid4()

    now = datetime(
        2026, 12, 17, 7, 0, 15,
        tzinfo=timezone.utc,
    )

    monkeypatch.setattr(
        service,
        "_database_now",
        Mock(return_value=now),
    )

    increment = Mock(side_effect=[1, 1])

    monkeypatch.setattr(
        service,
        "_increment",
        increment,
    )

    function = getattr(service, function_name)

    result = function(
        db,
        organization_id=organization_id,
        session_id=session_id,
    )

    calls = increment.call_args_list

    assert len(calls) == 2

    assert [
        call.kwargs["scope"]
        for call in calls
    ] == expected_scopes

    assert [
        call.kwargs["limit"]
        for call in calls
    ] == expected_limits

    assert calls[0].kwargs["scope_id"] == organization_id
    assert calls[1].kwargs["scope_id"] == session_id

    assert calls[0].kwargs["retry_after"] == 45
    assert calls[1].kwargs["retry_after"] == 45

    assert result.organization_count == 1
    assert result.session_count == 1

    db.commit.assert_not_called()


def test_confirmation_organization_limit_blocks_session(
    monkeypatch,
):

    monkeypatch.setattr(
        service,
        "_database_now",
        Mock(return_value=datetime.now(timezone.utc)),
    )

    increment = Mock(
        side_effect=service.CustomerRateLimitError(20)
    )

    monkeypatch.setattr(
        service,
        "_increment",
        increment,
    )

    with pytest.raises(service.CustomerRateLimitError):

        service.admit_customer_confirmation_request(
            Mock(),
            organization_id=uuid4(),
            session_id=uuid4(),
        )

    assert increment.call_count == 1

    assert (
        increment.call_args.kwargs["scope"]
        == "confirm_org"
    )
