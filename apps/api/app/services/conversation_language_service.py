"""Tenant-scoped conversation language persistence."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.models.conversation import Conversation
from app.models.ai_employee import AIEmployee


SUPPORTED_LANGUAGES = frozenset({"en", "te", "hi"})

MAX_LANGUAGE_VERSION = 2147483647


class ConversationLanguageError(Exception):
    """Base conversation language error."""


class ConversationLanguageValidationError(
    ConversationLanguageError
):
    """Invalid language request."""


class ConversationLanguageNotFoundError(
    ConversationLanguageError
):
    """Conversation not found within authorized scope."""


class ConversationLanguageStateError(
    ConversationLanguageError
):
    """Conversation language cannot be modified."""


class ConversationLanguageConflictError(
    ConversationLanguageError
):
    """Conversation language version has changed."""


class ConversationLanguagePersistenceError(
    ConversationLanguageError
):
    """Conversation language persistence failed."""


@dataclass(frozen=True)
class ConversationLanguageState:

    conversation_id: UUID

    preferred_language: Optional[str]

    language_source: Optional[str]

    language_updated_at: Optional[datetime]

    language_version: int

    employee_lifecycle_version: Optional[int] = None

    conversation_lifecycle_version: Optional[int] = None


def _validate_scope(
    organization_id,
    employee_id,
    conversation_id,
):

    for value in (
        organization_id,
        employee_id,
        conversation_id,
    ):

        if not isinstance(value, UUID):

            raise ConversationLanguageValidationError(
                "Invalid conversation scope"
            )


def _scope_filters(
    organization_id,
    employee_id,
    conversation_id,
):

    return (
        Conversation.organization_id == organization_id,
        Conversation.ai_employee_id == employee_id,
        Conversation.id == conversation_id,
    )


def _validate_version(version):

    if (
        type(version) is not int
        or not 0 <= version <= MAX_LANGUAGE_VERSION
    ):

        raise ConversationLanguageValidationError(
            "Invalid language version"
        )


def _snapshot(conversation):

    version = conversation.language_version

    language = conversation.preferred_language

    source = conversation.language_source

    updated_at = conversation.language_updated_at

    if (
        type(version) is not int
        or not 0 <= version <= MAX_LANGUAGE_VERSION
    ):

        raise ConversationLanguageStateError(
            "Invalid stored language state"
        )

    if version == 0:

        valid = (
            language is None
            and source is None
            and updated_at is None
        )

    else:

        valid = (
            type(language) is str
            and language in SUPPORTED_LANGUAGES
            and type(source) is str
            and source in {"explicit", "automatic"}
            and isinstance(updated_at, datetime)
            and updated_at.utcoffset() is not None
        )

    if not valid:

        raise ConversationLanguageStateError(
            "Invalid stored language state"
        )

    return ConversationLanguageState(
        conversation_id=conversation.id,
        preferred_language=language,
        language_source=source,
        language_updated_at=updated_at,
        language_version=version,
    )


def get_conversation_language(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
) -> ConversationLanguageState:
    """Read language within an already authorized scope."""

    _validate_scope(
        organization_id,
        employee_id,
        conversation_id,
    )

    statement = (
        select(Conversation)
        .where(
            *_scope_filters(
                organization_id,
                employee_id,
                conversation_id,
            )
        )
        .execution_options(populate_existing=True)
    )

    try:

        conversation = db.execute(
            statement
        ).scalar_one_or_none()

        if conversation is None:

            raise ConversationLanguageNotFoundError(
                "Conversation not found"
            )

        return _snapshot(conversation)

    except ConversationLanguageError:
        raise

    except Exception:

        raise ConversationLanguagePersistenceError(
            "Unable to retrieve conversation language"
        ) from None


def _set_conversation_language(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    language: str,
    expected_version: int,
    source: str,
) -> ConversationLanguageState:
    """Stage a conversation language update atomically.

    Caller must authorize the organization and own the
    transaction. This function does not commit or rollback.
    """

    _validate_scope(
        organization_id,
        employee_id,
        conversation_id,
    )

    _validate_version(expected_version)

    if source not in {"explicit", "automatic"}:

        raise ConversationLanguageValidationError(
            "Invalid language source"
        )


    if (
        type(language) is not str
        or language not in SUPPORTED_LANGUAGES
    ):

        raise ConversationLanguageValidationError(
            "Unsupported conversation language"
        )

    filters = _scope_filters(
        organization_id,
        employee_id,
        conversation_id,
    )

    try:

        statement = (
            select(Conversation)
            .where(*filters)
            .with_for_update()
            .execution_options(populate_existing=True)
        )

        conversation = db.execute(
            statement
        ).scalar_one_or_none()

        if conversation is None:

            raise ConversationLanguageNotFoundError(
                "Conversation not found"
            )

        if conversation.status != "active":

            raise ConversationLanguageStateError(
                "Conversation must be active"
            )

        current = _snapshot(conversation)

        if current.language_version != expected_version:

            raise ConversationLanguageConflictError(
                "Conversation language has changed"
            )

        if (
            source == "automatic"
            and current.preferred_language is not None
        ):

            if current.preferred_language != language:

                raise ConversationLanguageConfirmationRequiredError(
                    "Language change requires confirmation"
                )

            return current

        if (
            current.preferred_language == language
            and current.language_source == source
        ):

            return current

        if expected_version >= MAX_LANGUAGE_VERSION:

            raise ConversationLanguageStateError(
                "Language version limit reached"
            )

        previous_update = conversation.updated_at

        if (
            not isinstance(previous_update, datetime)
            or previous_update.utcoffset() is None
        ):

            raise ConversationLanguageStateError(
                "Invalid conversation timestamp"
            )

        updated_at = max(
            datetime.now(timezone.utc),
            previous_update + timedelta(microseconds=1),
        )

        if current.language_updated_at is not None:

            updated_at = max(
                updated_at,
                current.language_updated_at
                + timedelta(microseconds=1),
            )

        next_version = expected_version + 1

        statement = (
            update(Conversation)
            .where(
                *filters,
                Conversation.status == "active",
                Conversation.language_version
                == expected_version,
            )
            .values(
                preferred_language=language,
                language_source=source,
                language_updated_at=updated_at,
                language_version=next_version,
                updated_at=updated_at,
            )
            .returning(Conversation.id)
            .execution_options(synchronize_session=False)
        )

        updated_id = db.execute(
            statement
        ).scalar_one_or_none()

        if updated_id is None:

            raise ConversationLanguageConflictError(
                "Conversation language has changed"
            )

        if updated_id != conversation_id:

            raise ConversationLanguagePersistenceError(
                "Invalid language update result"
            )

        db.expire(conversation)

        return ConversationLanguageState(
            conversation_id=conversation_id,
            preferred_language=language,
            language_source=source,
            language_updated_at=updated_at,
            language_version=next_version,
        )

    except ConversationLanguageError:
        raise

    except Exception:

        raise ConversationLanguagePersistenceError(
            "Unable to update conversation language"
        ) from None


class ConversationLanguageConfirmationRequiredError(
    ConversationLanguageStateError
):
    """A detected language change requires confirmation."""


def set_explicit_conversation_language(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    language: str,
    expected_version: int,
) -> ConversationLanguageState:

    return _set_conversation_language(
        db,
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        language=language,
        expected_version=expected_version,
        source="explicit",
    )


def set_automatic_conversation_language(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    language: str,
    expected_version: int,
) -> ConversationLanguageState:
    """Internal persistence primitive.

    Caller must supply a successfully validated detection
    from the trusted transcription service.

    Never expose this function directly to public requests.
    """

    return _set_conversation_language(
        db,
        organization_id=organization_id,
        employee_id=employee_id,
        conversation_id=conversation_id,
        language=language,
        expected_version=expected_version,
        source="automatic",
    )


def get_active_conversation_language(
    db: Session,
    *,
    organization_id: UUID,
    employee_id: UUID,
    conversation_id: UUID,
    lock: bool = False,
) -> ConversationLanguageState:
    """Read an active conversation within an authorized scope."""

    _validate_scope(
        organization_id,
        employee_id,
        conversation_id,
    )

    if type(lock) is not bool:

        raise ConversationLanguageValidationError(
            "Invalid lock option"
        )

    statement = (
        select(Conversation)
        .where(
            *_scope_filters(
                organization_id,
                employee_id,
                conversation_id,
            )
        )
        .execution_options(populate_existing=True)
    )

    if lock:
        statement = statement.with_for_update()

    try:

        employee_statement = (
            select(AIEmployee)
            .where(
                AIEmployee.id == employee_id,
                AIEmployee.organization_id == organization_id,
            )
            .execution_options(populate_existing=True)
        )

        if lock:
            employee_statement = (
                employee_statement.with_for_update()
            )

        employee = db.execute(
            employee_statement
        ).scalar_one_or_none()

        if employee is None:
            raise ConversationLanguageNotFoundError(
                "AI employee not found"
            )

        if (
            employee.id != employee_id
            or employee.organization_id != organization_id
        ):
            raise ConversationLanguagePersistenceError(
                "Invalid AI employee identity"
            )

        if employee.status != "active":
            raise ConversationLanguageStateError(
                "AI employee must be active"
            )

        conversation = db.execute(
            statement
        ).scalar_one_or_none()

        if conversation is None:

            raise ConversationLanguageNotFoundError(
                "Conversation not found"
            )

        if (
            conversation.id != conversation_id
            or conversation.organization_id != organization_id
            or conversation.ai_employee_id != employee_id
        ):

            raise ConversationLanguagePersistenceError(
                "Invalid conversation identity"
            )

        if conversation.status != "active":

            raise ConversationLanguageStateError(
                "Conversation must be active"
            )

        employee_version = employee.lifecycle_version

        conversation_version = conversation.lifecycle_version

        for version in (
            employee_version,
            conversation_version,
        ):

            if (
                type(version) is not int
                or not 0 <= version <= 9223372036854775807
            ):

                raise ConversationLanguageStateError(
                    "Invalid lifecycle revision"
                )

        return replace(
            _snapshot(conversation),
            employee_lifecycle_version=employee_version,
            conversation_lifecycle_version=conversation_version,
        )

    except ConversationLanguageError:
        raise

    except Exception:

        raise ConversationLanguagePersistenceError(
            "Unable to retrieve active conversation"
        ) from None
