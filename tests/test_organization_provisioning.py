import warnings

from getpass import GetPassWarning
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.workers import organization_provisioning as cli


def invoke_cli(*, interactive=True):

    from unittest.mock import patch

    with patch.object(
        cli.sys.stdin,
        "isatty",
        return_value=interactive,
    ), patch.object(
        cli.sys.stderr,
        "isatty",
        return_value=interactive,
    ):

        return cli.main()


@pytest.fixture
def context(monkeypatch):

    monkeypatch.setattr(
        cli.sys.stdin,
        "isatty",
        lambda: True,
    )

    monkeypatch.setattr(
        cli.sys.stderr,
        "isatty",
        lambda: True,
    )

    reader = Mock(side_effect=[
        "Test Institute",
        "test-institute",
        "Test Administrator",
        "owner@example.com",
        "CREATE",
    ])

    password_reader = Mock(
        return_value="Test-password-12345"
    )

    provision = Mock(
        return_value=SimpleNamespace(
            organization_id=uuid4(),
            owner_id=uuid4(),
        )
    )

    monkeypatch.setattr(
        "builtins.input",
        reader,
    )

    monkeypatch.setattr(
        cli,
        "getpass",
        password_reader,
    )

    monkeypatch.setattr(
        cli,
        "create_organization_with_owner",
        provision,
    )

    return SimpleNamespace(
        reader=reader,
        password_reader=password_reader,
        provision=provision,
    )


def test_successful_provisioning(context, capsys):

    assert invoke_cli() == 0

    context.provision.assert_called_once()

    request = context.provision.call_args.args[0]

    assert request.organization_slug == "test-institute"
    assert request.owner_email == "owner@example.com"

    output = capsys.readouterr().out

    assert "successfully" in output
    assert "Test-password-12345" not in output
    assert "owner@example.com" not in output


@pytest.mark.parametrize("stream", ["stdin", "stderr"])
def test_noninteractive_rejected(
    context,
    monkeypatch,
    stream,
):

    monkeypatch.setattr(
        cli.sys,
        stream,
        SimpleNamespace(isatty=lambda: False),
    )

    assert cli.main() == 1

    context.reader.assert_not_called()
    context.password_reader.assert_not_called()
    context.provision.assert_not_called()


def test_password_mismatch(context):

    context.password_reader.side_effect = [
        "Test-password-12345",
        "Different-password-12345",
    ]

    assert invoke_cli() == 1

    context.provision.assert_not_called()


@pytest.mark.parametrize(
    "approval",
    ["", "yes", "create", "CANCEL", " CREATE "],
)
def test_explicit_approval_required(context, approval):

    context.reader.side_effect = [
        "Test Institute",
        "test-institute",
        "Test Administrator",
        "owner@example.com",
        approval,
    ]

    assert invoke_cli() == 1

    context.provision.assert_not_called()


def test_invalid_password(context):

    context.password_reader.return_value = "short"

    assert invoke_cli() == 1

    context.provision.assert_not_called()


def test_invalid_organization_slug(context):

    context.reader.side_effect = [
        "Test Institute",
        "../invalid",
        "Test Administrator",
        "owner@example.com",
    ]

    assert invoke_cli() == 1

    context.provision.assert_not_called()


def test_password_echo_fallback_rejected(context):

    def unsafe_reader(*args, **kwargs):

        warnings.warn(
            "Password echo fallback",
            GetPassWarning,
        )

        return "Test-password-12345"

    context.password_reader.side_effect = unsafe_reader

    assert invoke_cli() == 1

    context.provision.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [KeyboardInterrupt(), EOFError()],
)
def test_interrupted_input(context, error):

    context.reader.side_effect = error

    assert invoke_cli() == 1

    context.provision.assert_not_called()


def test_database_conflict(context, capsys):

    context.provision.side_effect = (
        cli.OrganizationOnboardingConflictError()
    )

    assert invoke_cli() == 1

    context.provision.assert_called_once()

    assert "conflict" in capsys.readouterr().out


def test_database_error_sanitized(context, capsys):

    context.provision.side_effect = RuntimeError(
        "private-database-credentials"
    )

    assert invoke_cli() == 1

    context.provision.assert_called_once()

    output = capsys.readouterr().out

    assert "private-database" not in output
    assert "Verify database state" in output
    assert "successfully" not in output
