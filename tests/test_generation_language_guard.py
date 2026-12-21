
from types import SimpleNamespace

import pytest

from app.services.conversation_engine import (
    validate_generation_language_version,
    ConversationValidationError,
    ConversationConflictError,
)


@pytest.mark.parametrize(
    "version",
    [0, 1, 5, None, "invalid"],
)
def test_legacy_text_generation(version):

    conversation = SimpleNamespace(
        language_version=version
    )

    validate_generation_language_version(
        conversation,
        None,
    )


@pytest.mark.parametrize(
    "version",
    [1, 2, 100, 2147483647],
)
def test_matching_language_version(version):

    conversation = SimpleNamespace(
        language_version=version
    )

    validate_generation_language_version(
        conversation,
        version,
    )


@pytest.mark.parametrize(
    "version",
    [0, -1, True, False, "1", 1.0, 2147483648],
)
def test_invalid_expected_version(version):

    conversation = SimpleNamespace(
        language_version=1
    )

    with pytest.raises(ConversationValidationError):

        validate_generation_language_version(
            conversation,
            version,
        )


@pytest.mark.parametrize(
    "actual",
    [0, 2, 3, None, True, "1", 1.0],
)
def test_stale_or_invalid_language_version(actual):

    conversation = SimpleNamespace(
        language_version=actual
    )

    with pytest.raises(ConversationConflictError):

        validate_generation_language_version(
            conversation,
            1,
        )


def test_missing_language_version():

    with pytest.raises(ConversationConflictError):

        validate_generation_language_version(
            SimpleNamespace(),
            1,
        )


def test_language_changed_during_inference():

    conversation = SimpleNamespace(
        language_version=1
    )

    validate_generation_language_version(
        conversation,
        1,
    )

    conversation.language_version = 2

    with pytest.raises(ConversationConflictError):

        validate_generation_language_version(
            conversation,
            1,
        )


from app.services.conversation_engine import (
    validate_generation_lifecycle_versions,
)


@pytest.mark.parametrize(
    "version",
    [0, 1, 5, 9223372036854775807],
)
def test_matching_lifecycle_versions(version):

    employee = SimpleNamespace(
        lifecycle_version=version
    )

    conversation = SimpleNamespace(
        lifecycle_version=version
    )

    validate_generation_lifecycle_versions(
        employee,
        conversation,
        version,
        version,
        require_versions=True,
    )


@pytest.mark.parametrize("target", [0, 1])
@pytest.mark.parametrize(
    "invalid",
    [None, True, False, -1, "0", 1.5, 9223372036854775808],
)
def test_invalid_expected_lifecycle_version(
    target,
    invalid,
):

    versions = [0, 0]
    versions[target] = invalid

    with pytest.raises(ConversationValidationError):

        validate_generation_lifecycle_versions(
            SimpleNamespace(lifecycle_version=0),
            SimpleNamespace(lifecycle_version=0),
            *versions,
            require_versions=True,
        )


@pytest.mark.parametrize("target", [0, 1])
@pytest.mark.parametrize(
    "actual",
    [None, True, False, -1, 1, 2, "0", 0.0],
)
def test_stale_or_invalid_actual_lifecycle(
    target,
    actual,
):

    entities = [
        SimpleNamespace(lifecycle_version=0),
        SimpleNamespace(lifecycle_version=0),
    ]

    entities[target].lifecycle_version = actual

    with pytest.raises(ConversationConflictError):

        validate_generation_lifecycle_versions(
            *entities,
            0,
            0,
            require_versions=True,
        )


def test_text_generation_without_lifecycle_versions():

    validate_generation_lifecycle_versions(
        SimpleNamespace(),
        SimpleNamespace(),
        None,
        None,
    )


def test_voice_generation_requires_lifecycle_versions():

    with pytest.raises(ConversationValidationError):

        validate_generation_lifecycle_versions(
            SimpleNamespace(),
            SimpleNamespace(),
            None,
            None,
            require_versions=True,
        )


@pytest.mark.parametrize("target", [0, 1])
def test_lifecycle_changes_during_generation(target):

    entities = [
        SimpleNamespace(lifecycle_version=0),
        SimpleNamespace(lifecycle_version=0),
    ]

    validate_generation_lifecycle_versions(
        *entities,
        0,
        0,
        require_versions=True,
    )

    entities[target].lifecycle_version = 2

    with pytest.raises(ConversationConflictError):

        validate_generation_lifecycle_versions(
            *entities,
            0,
            0,
            require_versions=True,
        )
