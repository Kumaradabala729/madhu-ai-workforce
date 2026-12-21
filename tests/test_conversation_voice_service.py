
from datetime import datetime, timezone
from unittest.mock import Mock, MagicMock
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.schemas.voice import (
    AudioMetadata,
    STTRequest,
    STTResponse,
)

from app.services.transcription_service import (
    TranscriptionService,
)

from app.services import conversation_voice_service as voice

from app.services.conversation_language_service import (
    ConversationLanguageState,
    ConversationLanguageValidationError,
    ConversationLanguageConflictError,
    ConversationLanguageStateError,
    ConversationLanguageNotFoundError,
    ConversationLanguagePersistenceError,
)


@pytest.fixture
def context(monkeypatch):

    scope = {
        "organization_id": uuid4(),
        "employee_id": uuid4(),
        "conversation_id": uuid4(),
    }

    initial = ConversationLanguageState(
        conversation_id=scope["conversation_id"],
        preferred_language=None,
        language_source=None,
        language_updated_at=None,
        language_version=0,
        employee_lifecycle_version=0,
        conversation_lifecycle_version=0,

    )

    updated = ConversationLanguageState(
        conversation_id=scope["conversation_id"],
        preferred_language="en",
        language_source="automatic",
        language_updated_at=datetime.now(timezone.utc),
        language_version=1,
        employee_lifecycle_version=0,
        conversation_lifecycle_version=0,

    )

    response = STTResponse(
        text="Course fee information",
        language="en",
        language_source="automatic",
        language_probability=0.95,
        speech_samples=32000,
        provider="multilingual",
        model="multilingual-v1",
        audio_metadata=AudioMetadata(
            size_bytes=64044,
            duration_seconds=2.0,
            sample_rate=16000,
            channels=1,
            sample_width_bytes=2,
            frame_count=32000,
        ),
        processing_seconds=0.1,
    )

    read_session = MagicMock()
    write_session = MagicMock()

    read_session.__enter__.return_value = read_session
    write_session.__enter__.return_value = write_session

    factory = Mock(
        side_effect=[read_session, write_session]
    )

    reader = Mock(side_effect=[initial, initial])
    writer = Mock(return_value=updated)

    monkeypatch.setattr(
        voice,
        "get_active_conversation_language",
        reader,
    )

    monkeypatch.setattr(
        voice,
        "set_automatic_conversation_language",
        writer,
    )

    transcription = Mock(spec=TranscriptionService)
    transcription.transcribe.return_value = response

    service = voice.ConversationVoiceService(
        transcription_service=transcription,
        session_factory=factory,
    )

    return SimpleNamespace(
        scope=scope,
        initial=initial,
        updated=updated,
        response=response,
        request=STTRequest(audio_data=b"test-audio"),
        read_session=read_session,
        write_session=write_session,
        factory=factory,
        reader=reader,
        writer=writer,
        transcription=transcription,
        service=service,
    )


def execute(context):

    return context.service.transcribe(
        **context.scope,
        request=context.request,
    )


def test_initial_language_persistence(context):

    result = execute(context)

    assert result.language_state == context.updated
    assert result.language_decision.action == "persist"
    assert not result.confirmation_required

    context.writer.assert_called_once_with(
        context.write_session,
        **context.scope,
        language="en",
        expected_version=0,
    )


def test_database_closed_before_inference(context):

    def transcribe(request):

        context.read_session.__exit__.assert_called_once()

        assert context.factory.call_count == 1

        return context.response

    context.transcription.transcribe.side_effect = transcribe

    execute(context)

    assert context.factory.call_count == 2


def test_final_read_uses_row_lock(context):

    execute(context)

    context.reader.assert_any_call(
        context.write_session,
        **context.scope,
        lock=True,
    )

    context.write_session.begin.assert_called_once()


def test_external_language_hint_rejected(context):

    context.request = STTRequest(
        audio_data=b"test-audio",
        conversation_language="hi",
    )

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        execute(context)

    context.factory.assert_not_called()
    context.transcription.transcribe.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        ConversationLanguageStateError,
        ConversationLanguageNotFoundError,
    ],
)
def test_unavailable_conversation_blocks_inference(
    context,
    error,
):

    context.reader.side_effect = error()

    with pytest.raises(error):

        execute(context)

    context.transcription.transcribe.assert_not_called()
    context.writer.assert_not_called()


def test_transcription_failure_blocks_persistence(context):

    context.transcription.transcribe.side_effect = (
        RuntimeError("Transcription failed")
    )

    with pytest.raises(RuntimeError):

        execute(context)

    assert context.factory.call_count == 1

    context.writer.assert_not_called()


def test_stale_language_rejected(context):

    context.reader.side_effect = [
        context.initial,
        context.updated,
    ]

    with pytest.raises(
        ConversationLanguageConflictError
    ):

        execute(context)

    context.writer.assert_not_called()


def test_conversation_closed_during_inference(context):

    context.reader.side_effect = [
        context.initial,
        ConversationLanguageStateError(),
    ]

    with pytest.raises(
        ConversationLanguageStateError
    ):

        execute(context)

    context.writer.assert_not_called()


@pytest.mark.parametrize(
    "source,expected_hint",
    [
        ("explicit", "en"),
        ("automatic", None),
    ],
)
def test_stored_language_passed_internally(
    context,
    source,
    expected_hint,
):

    from dataclasses import replace

    state = replace(
        context.updated,
        language_source=source,
    )

    context.reader.side_effect = [
        state,
        state,
    ]

    result = execute(context)

    request = (
        context.transcription.transcribe.call_args.args[0]
    )

    assert request.conversation_language == expected_hint

    assert request.audio_data == context.request.audio_data

    assert result.language_decision.action == "preserve"

    context.writer.assert_not_called()




def test_language_change_requires_confirmation(context):

    context.reader.side_effect = [
        context.updated,
        context.updated,
    ]

    context.transcription.transcribe.return_value = (
        context.response.model_copy(
            update={"language": "te"}
        )
    )

    result = execute(context)

    assert result.confirmation_required
    assert result.language_state == context.updated
    assert result.language_decision.language == "te"

    context.writer.assert_not_called()


def test_short_speech_does_not_persist(context):

    context.transcription.transcribe.return_value = (
        context.response.model_copy(
            update={"speech_samples": 8000}
        )
    )

    result = execute(context)

    assert result.confirmation_required

    context.writer.assert_not_called()


def test_low_confidence_blocks_persistence(context):

    context.transcription.transcribe.return_value = (
        context.response.model_copy(
            update={"language_probability": 0.5}
        )
    )

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        execute(context)

    assert context.factory.call_count == 1

    context.writer.assert_not_called()


def test_database_failure_sanitized(context):

    context.writer.side_effect = RuntimeError(
        "private-database-information"
    )

    with pytest.raises(
        ConversationLanguagePersistenceError
    ) as error:

        execute(context)

    assert "private-database-information" not in str(
        error.value
    )


def test_transaction_commit_failure(context):

    transaction = context.write_session.begin.return_value

    transaction.__exit__.side_effect = RuntimeError(
        "private-commit-information"
    )

    with pytest.raises(
        ConversationLanguagePersistenceError
    ) as error:

        execute(context)

    assert "private-commit-information" not in str(
        error.value
    )


@pytest.mark.parametrize(
    "field",
    [
        "organization_id",
        "employee_id",
        "conversation_id",
    ],
)
def test_invalid_scope(context, field):

    context.scope[field] = "invalid"

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        execute(context)

    context.factory.assert_not_called()


def test_explicit_request_not_persisted(context):

    context.request = STTRequest(
        audio_data=b"test-audio",
        language="en",
    )

    context.transcription.transcribe.return_value = (
        context.response.model_copy(
            update={
                "language_source": "explicit",
                "language_probability": None,
            }
        )
    )

    result = execute(context)

    assert result.confirmation_required

    context.writer.assert_not_called()


from dataclasses import replace

from app.services.conversation_language_service import (
    ConversationLanguageConfirmationRequiredError,
)

from app.services.voice_language_persistence_policy import (
    LanguagePersistenceDecision,
)


def test_actionable_initial_persistence(context):

    result = execute(context)

    response = voice.require_actionable_transcription(
        result
    )

    assert response == context.response


def test_actionable_preserved_language(context):

    context.reader.side_effect = [
        context.updated,
        context.updated,
    ]

    result = execute(context)

    assert result.language_decision.action == "preserve"

    assert voice.require_actionable_transcription(
        result
    ) == context.response


def test_unconfirmed_language_blocks_business_processing(
    context,
):

    context.reader.side_effect = [
        context.updated,
        context.updated,
    ]

    context.transcription.transcribe.return_value = (
        context.response.model_copy(
            update={"language": "te"}
        )
    )

    result = execute(context)

    business_action = Mock()

    with pytest.raises(
        ConversationLanguageConfirmationRequiredError
    ):

        business_action(
            voice.require_actionable_transcription(result)
        )

    business_action.assert_not_called()


def test_short_speech_confirmation_blocks_processing(context):

    context.transcription.transcribe.return_value = (
        context.response.model_copy(
            update={"speech_samples": 8000}
        )
    )

    result = execute(context)

    with pytest.raises(
        ConversationLanguageConfirmationRequiredError
    ):

        voice.require_actionable_transcription(result)


@pytest.mark.parametrize(
    "action",
    ["unknown", "", None],
)
def test_invalid_decision_rejected(context, action):

    result = execute(context)

    result = replace(
        result,
        language_decision=LanguagePersistenceDecision(
            action=action,
            language="en",
        ),
    )

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        voice.require_actionable_transcription(result)


def test_language_mismatch_rejected(context):

    result = execute(context)

    result = replace(
        result,
        language_state=replace(
            result.language_state,
            preferred_language="hi",
        ),
    )

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        voice.require_actionable_transcription(result)


def test_forged_persistence_source_rejected(context):

    result = execute(context)

    result = replace(
        result,
        language_state=replace(
            result.language_state,
            language_source="explicit",
        ),
    )

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        voice.require_actionable_transcription(result)


def test_invalid_result_type_rejected():

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        voice.require_actionable_transcription({})


def test_invalid_language_version_rejected(context):

    result = execute(context)

    result = replace(
        result,
        language_state=replace(
            result.language_state,
            language_version=0,
        ),
    )

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        voice.require_actionable_transcription(result)


def test_low_confidence_result_rejected(context):

    result = execute(context)

    result = replace(
        result,
        transcription=result.transcription.model_copy(
            update={"language_probability": 0.5}
        ),
    )

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        voice.require_actionable_transcription(result)


from app.services.voice_language_confirmation import (
    MESSAGES,
    build_language_confirmation,
)


@pytest.mark.parametrize("language", ["en", "te", "hi"])
def test_multilingual_confirmation_prompt(
    context,
    language,
):

    context.transcription.transcribe.return_value = (
        context.response.model_copy(
            update={
                "language": language,
                "speech_samples": 8000,
            }
        )
    )

    result = execute(context)

    prompt = build_language_confirmation(result)

    assert prompt.conversation_id == (
        context.scope["conversation_id"]
    )

    assert prompt.proposed_language == language
    assert prompt.expected_version == 0
    assert prompt.message == MESSAGES[language]

    context.writer.assert_not_called()


@pytest.mark.parametrize(
    "language,start,end",
    [
        ("en", 0x0041, 0x007A),
        ("te", 0x0C00, 0x0C7F),
        ("hi", 0x0900, 0x097F),
    ],
)
def test_confirmation_message_script(
    language,
    start,
    end,
):

    message = MESSAGES[language]

    letters = [
        character
        for character in message
        if character.isalpha()
    ]

    assert letters

    assert all(
        start <= ord(character) <= end
        for character in letters
    )

    assert message.endswith("?")


def test_existing_language_confirmation_version(context):

    context.reader.side_effect = [
        context.updated,
        context.updated,
    ]

    context.transcription.transcribe.return_value = (
        context.response.model_copy(
            update={"language": "te"}
        )
    )

    result = execute(context)

    prompt = build_language_confirmation(result)

    assert prompt.proposed_language == "te"
    assert prompt.expected_version == 1

    context.writer.assert_not_called()


def test_confirmation_not_required_for_persisted_language(
    context,
):

    result = execute(context)

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        build_language_confirmation(result)


def test_confirmation_not_required_for_preserved_language(
    context,
):

    context.reader.side_effect = [
        context.updated,
        context.updated,
    ]

    result = execute(context)

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        build_language_confirmation(result)


def test_forged_confirmation_decision(context):

    result = execute(context)

    result = replace(
        result,
        language_decision=LanguagePersistenceDecision(
            action="confirm",
            language="hi",
        ),
    )

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        build_language_confirmation(result)


@pytest.mark.parametrize(
    "version",
    [-1, True, "0", 2147483648],
)
def test_invalid_confirmation_version(
    context,
    version,
):

    context.transcription.transcribe.return_value = (
        context.response.model_copy(
            update={"speech_samples": 8000}
        )
    )

    result = execute(context)

    result = replace(
        result,
        language_state=replace(
            result.language_state,
            language_version=version,
        ),
    )

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        build_language_confirmation(result)


def test_invalid_confirmation_result():

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        build_language_confirmation({})


def test_confirmation_prompt_excludes_transcript(context):

    context.transcription.transcribe.return_value = (
        context.response.model_copy(
            update={
                "text": "Private customer conversation",
                "speech_samples": 8000,
            }
        )
    )

    result = execute(context)

    prompt = build_language_confirmation(result)

    assert "Private customer conversation" not in repr(prompt)

    assert not hasattr(prompt, "transcription")
    assert not hasattr(prompt, "audio_data")

    context.writer.assert_not_called()


from app.services import voice_generation_service as adapter


@pytest.fixture
def generation_context(context, monkeypatch):

    from types import SimpleNamespace

    db = Mock()

    prepared = SimpleNamespace(
        **context.scope,
        user_content=context.response.text,
        expected_language_version=1,
        expected_employee_lifecycle_version=0,
        expected_conversation_lifecycle_version=0,
    )

    prepare = Mock(return_value=prepared)
    persist = Mock()

    confirmation_reader = Mock(
        return_value=context.initial
    )

    monkeypatch.setattr(
        adapter,
        "get_active_conversation_language",
        confirmation_reader,
    )

    monkeypatch.setattr(
        adapter,
        "prepare_conversation_generation",
        prepare,
    )

    monkeypatch.setattr(
        adapter,
        "persist_conversation_generation",
        persist,
    )

    return SimpleNamespace(
        db=db,
        prepared=prepared,
        prepare=prepare,
        persist=persist,
        confirmation_reader=confirmation_reader,
    )


def test_voice_generation_adapter_success(
    context,
    generation_context,
):

    result = execute(context)

    generated = adapter.generate_from_trusted_voice(
        generation_context.db,
        **context.scope,
        voice_result=result,
    )

    assert generated.confirmation is None

    assert generated.generation is (
        generation_context.persist.return_value
    )

    kwargs = generation_context.prepare.call_args.kwargs

    assert kwargs["expected_language_version"] == 1
    assert kwargs["expected_employee_lifecycle_version"] == 0
    assert kwargs["expected_conversation_lifecycle_version"] == 0
    assert kwargs["enable_context_resolution"] is True

    request = generation_context.prepare.call_args.args[4]

    assert request.content == context.response.text
    assert request.include_knowledge is True

    generation_context.db.rollback.assert_called_once()

    generation_context.persist.assert_called_once_with(
        generation_context.db,
        generation_context.prepared,
    )


@pytest.mark.parametrize("language", ["en", "te", "hi"])
def test_voice_confirmation_blocks_generation(
    context,
    generation_context,
    language,
):

    context.transcription.transcribe.return_value = (
        context.response.model_copy(
            update={
                "language": language,
                "speech_samples": 8000,
            }
        )
    )

    result = execute(context)

    generated = adapter.generate_from_trusted_voice(
        generation_context.db,
        **context.scope,
        voice_result=result,
    )

    assert generated.generation is None

    assert generated.confirmation.proposed_language == (
        language
    )

    generation_context.prepare.assert_not_called()
    generation_context.persist.assert_not_called()


def test_voice_generation_conversation_mismatch(
    context,
    generation_context,
):

    from uuid import uuid4

    result = execute(context)

    scope = dict(context.scope)
    scope["conversation_id"] = uuid4()

    with pytest.raises(
        adapter.ConversationValidationError
    ):

        adapter.generate_from_trusted_voice(
            generation_context.db,
            **scope,
            voice_result=result,
        )

    generation_context.prepare.assert_not_called()
    generation_context.persist.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "organization_id",
        "employee_id",
        "conversation_id",
        "user_content",
        "expected_language_version",
        "expected_employee_lifecycle_version",
        "expected_conversation_lifecycle_version",
    ],
)
def test_voice_generation_prepared_mismatch(
    context,
    generation_context,
    field,
):

    result = execute(context)

    setattr(
        generation_context.prepared,
        field,
        None,
    )

    with pytest.raises(
        adapter.ConversationConflictError
    ):

        adapter.generate_from_trusted_voice(
            generation_context.db,
            **context.scope,
            voice_result=result,
        )

    generation_context.db.rollback.assert_called_once()
    generation_context.persist.assert_not_called()


def test_voice_generation_stale_language(
    context,
    generation_context,
):

    result = execute(context)

    generation_context.prepare.side_effect = (
        adapter.ConversationConflictError(
            "Conversation language changed"
        )
    )

    with pytest.raises(
        adapter.ConversationConflictError
    ):

        adapter.generate_from_trusted_voice(
            generation_context.db,
            **context.scope,
            voice_result=result,
        )

    generation_context.db.rollback.assert_called_once()
    generation_context.persist.assert_not_called()


def test_voice_generation_rollback_before_persistence(
    context,
    generation_context,
):

    result = execute(context)

    def persist(db, prepared):

        db.rollback.assert_called_once()

        return Mock()

    generation_context.persist.side_effect = persist

    adapter.generate_from_trusted_voice(
        generation_context.db,
        **context.scope,
        voice_result=result,
    )


def test_voice_result_tenant_binding(context):

    result = execute(context)

    assert result.organization_id == (
        context.scope["organization_id"]
    )

    assert result.employee_id == (
        context.scope["employee_id"]
    )

    assert result.language_state.conversation_id == (
        context.scope["conversation_id"]
    )


@pytest.mark.parametrize(
    "field",
    ["organization_id", "employee_id"],
)
@pytest.mark.parametrize(
    "confirmation",
    [False, True],
)
def test_voice_cross_tenant_scope_blocked(
    context,
    generation_context,
    field,
    confirmation,
):

    from uuid import uuid4

    if confirmation:

        context.transcription.transcribe.return_value = (
            context.response.model_copy(
                update={"speech_samples": 8000}
            )
        )

    result = execute(context)

    assert result.confirmation_required is confirmation

    scope = dict(context.scope)

    scope[field] = uuid4()

    with pytest.raises(
        adapter.ConversationValidationError
    ):

        adapter.generate_from_trusted_voice(
            generation_context.db,
            **scope,
            voice_result=result,
        )

    generation_context.prepare.assert_not_called()
    generation_context.persist.assert_not_called()


@pytest.mark.parametrize(
    "field",
    ["organization_id", "employee_id"],
)
@pytest.mark.parametrize(
    "invalid",
    [None, "invalid", True],
)
def test_voice_invalid_scope_binding(
    context,
    generation_context,
    field,
    invalid,
):

    from dataclasses import replace

    result = replace(
        execute(context),
        **{field: invalid},
    )

    with pytest.raises(
        adapter.ConversationValidationError
    ):

        adapter.generate_from_trusted_voice(
            generation_context.db,
            **context.scope,
            voice_result=result,
        )

    generation_context.prepare.assert_not_called()
    generation_context.persist.assert_not_called()


@pytest.mark.parametrize(
    "field",
    ["language_state", "language_decision"],
)
def test_voice_invalid_result_state(
    context,
    generation_context,
    field,
):

    from dataclasses import replace

    result = replace(
        execute(context),
        **{field: None},
    )

    with pytest.raises(
        adapter.ConversationValidationError
    ):

        adapter.generate_from_trusted_voice(
            generation_context.db,
            **context.scope,
            voice_result=result,
        )

    generation_context.prepare.assert_not_called()
    generation_context.persist.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "employee_lifecycle_version",
        "conversation_lifecycle_version",
    ],
)
@pytest.mark.parametrize("revision", [1, 2, 10])
def test_stale_voice_lifecycle(
    context,
    field,
    revision,
):

    from dataclasses import replace

    changed = replace(
        context.initial,
        **{field: revision},
    )

    context.reader.side_effect = [
        context.initial,
        changed,
    ]

    with pytest.raises(
        ConversationLanguageConflictError,
        match="lifecycle has changed",
    ):

        execute(context)

    context.transcription.transcribe.assert_called_once()
    context.writer.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "employee_lifecycle_version",
        "conversation_lifecycle_version",
    ],
)
@pytest.mark.parametrize(
    "invalid",
    [None, True, -1, "0", 9223372036854775808],
)
def test_invalid_initial_lifecycle(
    context,
    field,
    invalid,
):

    from dataclasses import replace

    context.reader.side_effect = [
        replace(
            context.initial,
            **{field: invalid},
        )
    ]

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        execute(context)

    context.transcription.transcribe.assert_not_called()
    context.writer.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "employee_lifecycle_version",
        "conversation_lifecycle_version",
    ],
)
def test_invalid_final_lifecycle(context, field):

    from dataclasses import replace

    context.reader.side_effect = [
        context.initial,
        replace(
            context.initial,
            **{field: None},
        ),
    ]

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        execute(context)

    context.writer.assert_not_called()


def test_voice_preserves_nonzero_lifecycle(context):

    from dataclasses import replace

    initial = replace(
        context.initial,
        employee_lifecycle_version=5,
        conversation_lifecycle_version=8,
    )

    context.reader.side_effect = [initial, initial]

    result = execute(context)

    assert result.language_state.employee_lifecycle_version == 5
    assert result.language_state.conversation_lifecycle_version == 8

    context.writer.assert_called_once()


def test_adapter_nonzero_lifecycle_versions(
    context,
    generation_context,
):

    from dataclasses import replace

    initial = replace(
        context.initial,
        employee_lifecycle_version=5,
        conversation_lifecycle_version=8,
    )

    context.reader.side_effect = [
        initial,
        initial,
    ]

    result = execute(context)

    generation_context.prepared.expected_employee_lifecycle_version = 5
    generation_context.prepared.expected_conversation_lifecycle_version = 8

    generated = adapter.generate_from_trusted_voice(
        generation_context.db,
        **context.scope,
        voice_result=result,
    )

    kwargs = generation_context.prepare.call_args.kwargs

    assert kwargs["expected_employee_lifecycle_version"] == 5
    assert kwargs["expected_conversation_lifecycle_version"] == 8

    assert generated.confirmation is None

    generation_context.persist.assert_called_once()


@pytest.mark.parametrize(
    "field",
    [
        "expected_employee_lifecycle_version",
        "expected_conversation_lifecycle_version",
    ],
)
@pytest.mark.parametrize(
    "invalid",
    [None, True, False, -1, 1, 2, "0", 0.0],
)
def test_adapter_rejects_invalid_prepared_lifecycle(
    context,
    generation_context,
    field,
    invalid,
):

    result = execute(context)

    setattr(
        generation_context.prepared,
        field,
        invalid,
    )

    with pytest.raises(
        adapter.ConversationConflictError
    ):

        adapter.generate_from_trusted_voice(
            generation_context.db,
            **context.scope,
            voice_result=result,
        )

    generation_context.db.rollback.assert_called_once()
    generation_context.persist.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "employee_lifecycle_version",
        "conversation_lifecycle_version",
    ],
)
@pytest.mark.parametrize(
    "invalid",
    [None, True, -1, "0", 9223372036854775808],
)
def test_adapter_rejects_invalid_voice_lifecycle(
    context,
    generation_context,
    field,
    invalid,
):

    from dataclasses import replace

    result = execute(context)

    result = replace(
        result,
        language_state=replace(
            result.language_state,
            **{field: invalid},
        ),
    )

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        adapter.generate_from_trusted_voice(
            generation_context.db,
            **context.scope,
            voice_result=result,
        )

    generation_context.prepare.assert_not_called()
    generation_context.persist.assert_not_called()


# --------------------------------------------------
# TRUSTED LANGUAGE STATE AND CONFIRMATION SECURITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"language_version": -1},
        {"language_version": True},
        {"language_version": 2147483648},
        {"language_version": "1"},
        {"preferred_language": None},
        {"preferred_language": "fr"},
        {"language_source": None},
        {"language_source": "conversation"},
        {"language_updated_at": None},
        {"language_updated_at": datetime(2026, 1, 1)},
        {"employee_lifecycle_version": None},
        {"conversation_lifecycle_version": -1},
        {"conversation_id": "invalid"},
    ],
)
def test_trusted_language_state_rejects_invalid_fields(
    context,
    changes,
):

    state = replace(context.updated, **changes)

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        voice.require_trusted_language_state(state)


@pytest.mark.parametrize(
    "changes",
    [
        {"preferred_language": "en"},
        {"language_source": "automatic"},
        {"language_updated_at": datetime.now(timezone.utc)},
    ],
)
def test_trusted_initial_state_rejects_persisted_fields(
    context,
    changes,
):

    state = replace(context.initial, **changes)

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        voice.require_trusted_language_state(state)


@pytest.mark.parametrize(
    "state_name",
    ["initial", "updated"],
)
def test_trusted_language_state_accepts_valid_snapshot(
    context,
    state_name,
):

    state = getattr(context, state_name)

    assert voice.require_trusted_language_state(
        state
    ) is state


@pytest.mark.parametrize(
    "samples",
    [4000, 8000, 23999, 24000],
)
def test_short_speech_cannot_claim_initial_persistence(
    context,
    samples,
):

    result = execute(context)

    result = replace(
        result,
        transcription=result.transcription.model_copy(
            update={"speech_samples": samples}
        ),
    )

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        voice.require_actionable_transcription(result)


def test_initial_persistence_accepts_threshold_plus_one(
    context,
):

    result = execute(context)

    result = replace(
        result,
        transcription=result.transcription.model_copy(
            update={"speech_samples": 24001}
        ),
    )

    assert voice.require_actionable_transcription(
        result
    ).speech_samples == 24001


@pytest.mark.parametrize("version", [2, 10, 2147483647])
def test_initial_persistence_rejects_later_versions(
    context,
    version,
):

    result = execute(context)

    result = replace(
        result,
        language_state=replace(
            result.language_state,
            language_version=version,
        ),
    )

    with pytest.raises(
        ConversationLanguageValidationError
    ):

        voice.require_actionable_transcription(result)


@pytest.mark.parametrize(
    "source",
    ["explicit", "automatic"],
)
def test_context_language_requires_explicit_provenance(
    context,
    source,
):

    result = execute(context)

    result = replace(
        result,
        language_state=replace(
            result.language_state,
            language_source=source,
        ),
        language_decision=LanguagePersistenceDecision(
            action="preserve",
            language="en",
        ),
        transcription=result.transcription.model_copy(
            update={
                "language_source": "conversation",
                "language_probability": None,
                "speech_samples": 8000,
            }
        ),
    )

    if source == "explicit":

        assert voice.require_actionable_transcription(
            result
        ).language == "en"

    else:

        with pytest.raises(
            ConversationLanguageValidationError
        ):

            voice.require_actionable_transcription(result)


def make_pending_confirmation(context):

    context.transcription.transcribe.return_value = (
        context.response.model_copy(
            update={"speech_samples": 8000}
        )
    )

    return execute(context)


def test_confirmation_fresh_snapshot(
    context,
    generation_context,
):

    result = make_pending_confirmation(context)

    generated = adapter.generate_from_trusted_voice(
        generation_context.db,
        **context.scope,
        voice_result=result,
    )

    assert generated.confirmation is not None
    assert generated.generation is None

    generation_context.confirmation_reader.assert_called_once_with(
        generation_context.db,
        **context.scope,
        lock=True,
    )

    generation_context.db.rollback.assert_called_once()
    generation_context.db.commit.assert_not_called()
    generation_context.prepare.assert_not_called()
    generation_context.persist.assert_not_called()


@pytest.mark.parametrize(
    "target",
    ["employee", "conversation", "language"],
)
def test_stale_confirmation_blocks_execution(
    context,
    generation_context,
    target,
):

    result = make_pending_confirmation(context)

    if target == "employee":

        current = replace(
            context.initial,
            employee_lifecycle_version=2,
        )

    elif target == "conversation":

        current = replace(
            context.initial,
            conversation_lifecycle_version=2,
        )

    else:

        current = context.updated

    generation_context.confirmation_reader.return_value = (
        current
    )

    with pytest.raises(
        adapter.ConversationConflictError
    ):

        adapter.generate_from_trusted_voice(
            generation_context.db,
            **context.scope,
            voice_result=result,
        )

    generation_context.db.rollback.assert_called_once()
    generation_context.db.commit.assert_not_called()
    generation_context.prepare.assert_not_called()
    generation_context.persist.assert_not_called()


def test_confirmation_database_failure_blocks_execution(
    context,
    generation_context,
):

    from app.services.conversation_language_service import (
        ConversationLanguagePersistenceError,
    )

    result = make_pending_confirmation(context)

    generation_context.confirmation_reader.side_effect = (
        ConversationLanguagePersistenceError(
            "Unable to read conversation language"
        )
    )

    with pytest.raises(
        ConversationLanguagePersistenceError
    ):

        adapter.generate_from_trusted_voice(
            generation_context.db,
            **context.scope,
            voice_result=result,
        )

    generation_context.db.rollback.assert_called_once()
    generation_context.db.commit.assert_not_called()
    generation_context.prepare.assert_not_called()
    generation_context.persist.assert_not_called()

def execute_deferred_language(context):

    authorize = Mock()

    result = context.service.transcribe(
        **context.scope,
        request=context.request,
        authorize=authorize,
        defer_automatic_language=True,
    )

    return result, authorize


def test_deferred_language_does_not_write(context):

    result, authorize = execute_deferred_language(context)

    assert result.automatic_language_pending is True
    assert result.language_state == context.initial
    assert result.language_decision.action == "persist"
    assert not result.confirmation_required

    context.writer.assert_not_called()

    assert authorize.call_count == 2

    authorize.assert_any_call(context.read_session)
    authorize.assert_any_call(context.write_session)


def test_pending_language_validation(context):

    result, _ = execute_deferred_language(context)

    response = voice.require_pending_automatic_language(
        result
    )

    assert response == context.response


def test_pending_language_blocked_by_actionable_gate(context):

    result, _ = execute_deferred_language(context)

    with pytest.raises(ConversationLanguageValidationError):

        voice.require_actionable_transcription(result)


def test_deferred_language_requires_authorization(context):

    with pytest.raises(ConversationLanguageValidationError):

        context.service.transcribe(
            **context.scope,
            request=context.request,
            defer_automatic_language=True,
        )

    context.factory.assert_not_called()
    context.transcription.transcribe.assert_not_called()


@pytest.mark.parametrize("value", [1, "true", None])
def test_invalid_deferred_language_flag(context, value):

    with pytest.raises(ConversationLanguageValidationError):

        context.service.transcribe(
            **context.scope,
            request=context.request,
            authorize=Mock(),
            defer_automatic_language=value,
        )

    context.factory.assert_not_called()


def test_deferred_language_rejects_changed_state(context):

    context.reader.side_effect = [
        context.initial,
        context.updated,
    ]

    with pytest.raises(ConversationLanguageConflictError):

        execute_deferred_language(context)

    context.writer.assert_not_called()


def test_deferred_language_rejects_changed_lifecycle(context):

    from dataclasses import replace

    changed = replace(
        context.initial,
        conversation_lifecycle_version=1,
    )

    context.reader.side_effect = [
        context.initial,
        changed,
    ]

    with pytest.raises(ConversationLanguageConflictError):

        execute_deferred_language(context)

    context.writer.assert_not_called()


def test_pending_language_rejects_persisted_state(context):

    from dataclasses import replace

    result, _ = execute_deferred_language(context)

    invalid = replace(
        result,
        language_state=context.updated,
    )

    with pytest.raises(ConversationLanguageValidationError):

        voice.require_pending_automatic_language(invalid)


def test_pending_language_rejects_missing_scope(context):

    from dataclasses import replace

    result, _ = execute_deferred_language(context)

    invalid = replace(
        result,
        organization_id=None,
    )

    with pytest.raises(ConversationLanguageValidationError):

        voice.require_pending_automatic_language(invalid)


def test_pending_language_rejects_changed_decision(context):

    from dataclasses import replace

    result, _ = execute_deferred_language(context)

    invalid = replace(
        result,
        language_decision=replace(
            result.language_decision,
            language="te",
        ),
    )

    with pytest.raises(ConversationLanguageValidationError):

        voice.require_pending_automatic_language(invalid)


def test_pending_language_rejects_short_speech(context):

    from dataclasses import replace

    result, _ = execute_deferred_language(context)

    invalid = replace(
        result,
        transcription=result.transcription.model_copy(
            update={"speech_samples": 16000},
        ),
    )

    with pytest.raises(ConversationLanguageValidationError):

        voice.require_pending_automatic_language(invalid)


def test_pending_language_rejects_nonpending_result(context):

    result = execute(context)

    with pytest.raises(ConversationLanguageValidationError):

        voice.require_pending_automatic_language(result)


def test_deferred_language_authorization_failure(context):

    from app.services.customer_credentials import (
        CustomerAuthenticationError,
    )

    authorize = Mock(
        side_effect=[None, CustomerAuthenticationError()]
    )

    with pytest.raises(CustomerAuthenticationError):

        context.service.transcribe(
            **context.scope,
            request=context.request,
            authorize=authorize,
            defer_automatic_language=True,
        )

    context.writer.assert_not_called()

@pytest.fixture
def pending_transaction(context, monkeypatch):

    from app.services import voice_pending_language as pending

    result, _ = execute_deferred_language(context)

    reader = Mock(
        side_effect=[
            context.initial,
            context.updated,
        ]
    )

    writer = Mock(return_value=context.updated)

    monkeypatch.setattr(
        pending,
        "get_active_conversation_language",
        reader,
    )

    monkeypatch.setattr(
        pending,
        "set_automatic_conversation_language",
        writer,
    )

    return SimpleNamespace(
        module=pending,
        result=result,
        scope=context.scope,
        initial=context.initial,
        updated=context.updated,
        reader=reader,
        writer=writer,
        db=MagicMock(),
    )


def persist_pending(context, **changes):

    arguments = {
        **context.scope,
        "result": context.result,
        **changes,
    }

    return context.module.persist_pending_automatic_language(
        context.db,
        **arguments,
    )


def test_pending_transaction_persists_language(
    pending_transaction,
):

    context = pending_transaction

    assert persist_pending(context) == context.updated

    context.writer.assert_called_once_with(
        context.db,
        **context.scope,
        language="en",
        expected_version=0,
    )

    assert context.reader.call_count == 2

    context.reader.assert_called_with(
        context.db,
        **context.scope,
        lock=True,
    )

    context.db.commit.assert_not_called()
    context.db.rollback.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "organization_id",
        "employee_id",
        "conversation_id",
    ],
)
def test_pending_transaction_rejects_cross_scope(
    pending_transaction,
    field,
):

    context = pending_transaction

    with pytest.raises(ConversationLanguageValidationError):

        persist_pending(
            context,
            **{field: uuid4()},
        )

    context.reader.assert_not_called()
    context.writer.assert_not_called()


def test_pending_transaction_rejects_stale_language(
    pending_transaction,
):

    context = pending_transaction

    context.reader.side_effect = [context.updated]

    with pytest.raises(ConversationLanguageConflictError):

        persist_pending(context)

    context.writer.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "employee_lifecycle_version",
        "conversation_lifecycle_version",
    ],
)
def test_pending_transaction_rejects_stale_lifecycle(
    pending_transaction,
    field,
):

    from dataclasses import replace

    context = pending_transaction

    context.reader.side_effect = [
        replace(
            context.initial,
            **{field: 1},
        )
    ]

    with pytest.raises(ConversationLanguageConflictError):

        persist_pending(context)

    context.writer.assert_not_called()


def test_pending_transaction_rejects_wrong_write(
    pending_transaction,
):

    from dataclasses import replace

    context = pending_transaction

    context.writer.return_value = replace(
        context.updated,
        preferred_language="te",
    )

    with pytest.raises(ConversationLanguageConflictError):

        persist_pending(context)

    context.db.commit.assert_not_called()


def test_pending_transaction_rejects_wrong_verified_state(
    pending_transaction,
):

    from dataclasses import replace

    context = pending_transaction

    context.reader.side_effect = [
        context.initial,
        replace(
            context.updated,
            conversation_lifecycle_version=1,
        ),
    ]

    with pytest.raises(ConversationLanguageConflictError):

        persist_pending(context)

    context.db.commit.assert_not_called()


def test_pending_transaction_propagates_write_failure(
    pending_transaction,
):

    context = pending_transaction

    context.writer.side_effect = (
        ConversationLanguagePersistenceError(
            "Language persistence failed"
        )
    )

    with pytest.raises(ConversationLanguagePersistenceError):

        persist_pending(context)

    context.db.commit.assert_not_called()
    context.db.rollback.assert_not_called()
