from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, MagicMock
from uuid import uuid4

import pytest

from app.services import customer_voice_orchestration as service

from app.services.conversation_voice_service import (
    ConversationVoiceResult,
)

from app.services.conversation_language_service import (
    ConversationLanguageState,
)

from app.services.voice_language_persistence_policy import (
    LanguagePersistenceDecision,
)

from app.services.customer_language_confirmation import (
    CustomerConfirmationError,
    IssuedLanguageConfirmation,
)

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    generate_customer_credential,
)

from app.services.voice_language_confirmation import (
    LanguageConfirmationPrompt,
)


from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services.customer_voice_service import (
    AuthenticatedCustomerTranscription,
)

from app.services.voice_generation_service import (
    VoiceGenerationResult,
)


@pytest.fixture
def context(monkeypatch):

    now = datetime.now(timezone.utc)

    scope = {
        "organization_id": uuid4(),
        "employee_id": uuid4(),
        "conversation_id": uuid4(),
    }

    token = generate_customer_credential().raw_token

    state = ConversationLanguageState(
        conversation_id=scope["conversation_id"],
        preferred_language="en",
        language_source="explicit",
        language_updated_at=now,
        language_version=1,
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
    )

    result = ConversationVoiceResult(
        transcription=Mock(),
        language_state=state,
        language_decision=LanguagePersistenceDecision(
            action="confirm",
            language="te",
        ),
        organization_id=scope["organization_id"],
        employee_id=scope["employee_id"],
    )

    prompt = LanguageConfirmationPrompt(
        conversation_id=scope["conversation_id"],
        proposed_language="te",
        expected_version=1,
        message="Confirm Telugu?",
    )

    issued = IssuedLanguageConfirmation(
        confirmation_id=uuid4(),
        proposed_language="te",
        expected_version=1,
        message=prompt.message,
        expires_at=now + timedelta(minutes=5),
    )

    identity = CustomerSessionIdentity(
        session_id=uuid4(),
        organization_id=scope["organization_id"],
        employee_id=scope["employee_id"],
        conversation_id=scope["conversation_id"],
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
        expires_at=now + timedelta(minutes=30),
    )

    voice = Mock()

    voice.transcribe_authenticated.return_value = (
        AuthenticatedCustomerTranscription(
            identity=identity,
            voice_result=result,
        )
    )

    authenticate = Mock(return_value=identity)

    from app.schemas.customer_voice import (
        CustomerVoiceGeneratedResponse,
    )

    from app.services.customer_generation_service import (
        AuthenticatedCustomerGeneration,
    )

    generation = CustomerVoiceGeneratedResponse(
        conversation_id=scope["conversation_id"],
        message_id=uuid4(),
        language="en",
        message="Welcome to our course.",
        created_at=now,
    )

    generate = Mock(
        return_value=AuthenticatedCustomerGeneration(
            generation=VoiceGenerationResult(
                generation=Mock(),
            ),
            payload=generation,
        )
    )

    monkeypatch.setattr(
        service,
        "authenticate_customer_session",
        authenticate,
    )

    monkeypatch.setattr(
        service,
        "generate_authenticated_customer_response",
        generate,
    )

    db = MagicMock()
    factory = MagicMock()
    factory.return_value.__enter__.return_value = db

    issue = Mock(return_value=issued)
    build = Mock(return_value=prompt)
    actionable = Mock()

    monkeypatch.setattr(
        service,
        "issue_language_confirmation",
        issue,
    )

    monkeypatch.setattr(
        service,
        "build_language_confirmation",
        build,
    )

    monkeypatch.setattr(
        service,
        "require_actionable_transcription",
        actionable,
    )

    orchestration = service.CustomerVoiceOrchestration(
        voice_service=voice,
        session_factory=factory,
    )

    return SimpleNamespace(
        orchestration=orchestration,
        scope=scope,
        token=token,
        request=Mock(),
        voice=voice,
        result=result,
        prompt=prompt,
        issued=issued,
        db=db,
        factory=factory,
        issue=issue,
        build=build,
        actionable=actionable,
        identity=identity,
        authenticate=authenticate,
        generation=generation,
        generate=generate,
    )


def execute(context):

    return context.orchestration.process(
        **context.scope,
        token=context.token,
        request=context.request,
    )


def test_confirmation_issued(context):

    outcome = execute(context)

    assert outcome.status == "confirmation_required"
    assert outcome.generation is None

    assert outcome.confirmation.confirmation_id == (
        context.issued.confirmation_id
    )

    assert outcome.confirmation.proposed_language == "te"

    context.voice.transcribe_authenticated.assert_called_once_with(
        **context.scope,
        token=context.token,
        request=context.request,
    )

    context.issue.assert_called_once_with(
        context.db,
        **context.scope,
        token=context.token,
        voice_result=context.result,
    )

    context.db.begin.assert_called_once()
    context.actionable.assert_not_called()

    context.db.begin.return_value.__exit__.assert_called_once_with(
        None, None, None
    )


def test_accepted_language_no_challenge(context):

    result = replace(
        context.result,
        language_decision=LanguagePersistenceDecision(
            action="preserve",
            language="en",
        ),
    )

    context.voice.transcribe_authenticated.return_value = (
        AuthenticatedCustomerTranscription(
            identity=context.identity,
            voice_result=result,
        )
    )

    outcome = execute(context)

    assert outcome.status == "generated"
    assert outcome.confirmation is None
    assert outcome.generation is context.generation

    context.actionable.assert_called_once_with(result)
    context.issue.assert_not_called()
    context.factory.assert_called_once()
    context.generate.assert_called_once()

    assert (
        context.generate.call_args.kwargs["transcription"].identity
        == context.identity
    )


def test_initial_authentication_failure(context):

    context.voice.transcribe_authenticated.side_effect = (
        CustomerAuthenticationError()
    )

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.issue.assert_not_called()
    context.factory.assert_not_called()


def test_revocation_before_challenge_issuance(context):

    context.issue.side_effect = (
        CustomerAuthenticationError()
    )

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.actionable.assert_not_called()


def test_confirmation_commit_failure(context):

    context.db.begin.return_value.__exit__.side_effect = (
        RuntimeError("commit failed")
    )

    with pytest.raises(RuntimeError):
        execute(context)

    context.actionable.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("organization_id", uuid4()),
        ("employee_id", uuid4()),
    ],
)
def test_wrong_scope_rejected(context, field, value):

    context.voice.transcribe_authenticated.return_value = (
        AuthenticatedCustomerTranscription(
            identity=context.identity,
            voice_result=replace(context.result, **{field: value}),
        )
    )

    with pytest.raises(CustomerConfirmationError):
        execute(context)

    context.issue.assert_not_called()


def test_wrong_conversation_rejected(context):

    context.voice.transcribe_authenticated.return_value = (
        AuthenticatedCustomerTranscription(
            identity=context.identity,
            voice_result=replace(context.result, language_state=replace(context.result.language_state, conversation_id=uuid4())),
        )
    )

    with pytest.raises(CustomerConfirmationError):
        execute(context)

    context.issue.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("proposed_language", "hi"),
        ("expected_version", 2),
        ("message", "Unexpected message"),
        (
            "expires_at",
            datetime.now(timezone.utc)
            - timedelta(minutes=1),
        ),
    ],
)
def test_invalid_challenge_rejected(context, field, value):

    context.issue.return_value = replace(
        context.issued,
        **{field: value},
    )

    with pytest.raises(CustomerConfirmationError):
        execute(context)

    exit_call = (
        context.db.begin.return_value.__exit__.call_args
    )

    assert exit_call.args[0] is CustomerConfirmationError


def test_invalid_issuance_result(context):

    context.issue.return_value = {"invalid": True}

    with pytest.raises(CustomerConfirmationError):
        execute(context)


def test_invalid_voice_result(context):

    context.voice.transcribe_authenticated.return_value = None

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.issue.assert_not_called()
    context.generate.assert_not_called()
    context.factory.assert_not_called()


def test_confirmation_prompt_failure(context):

    context.build.side_effect = CustomerConfirmationError()

    with pytest.raises(CustomerConfirmationError):
        execute(context)

    context.factory.assert_not_called()
    context.issue.assert_not_called()


def test_actionable_gate_failure(context):

    context.voice.transcribe_authenticated.return_value = (
        AuthenticatedCustomerTranscription(
            identity=context.identity,
            voice_result=replace(context.result, language_decision=LanguagePersistenceDecision(action='preserve', language='en')),
        )
    )

    context.actionable.side_effect = RuntimeError(
        "actionable gate rejected result"
    )

    with pytest.raises(RuntimeError):
        execute(context)

    context.issue.assert_not_called()


def test_transcription_not_exposed_in_repr(context):

    context.voice.transcribe_authenticated.return_value = (
        AuthenticatedCustomerTranscription(
            identity=context.identity,
            voice_result=replace(context.result, language_decision=LanguagePersistenceDecision(action='preserve', language='en')),
        )
    )

    outcome = execute(context)

    assert "generation=" not in repr(outcome)
    assert context.token not in repr(outcome)



def test_confirmation_original_session_binding(context):

    outcome = execute(context)

    assert outcome.status == "confirmation_required"

    context.authenticate.assert_called_once_with(
        context.db,
        **context.scope,
        token=context.token,
    )

    context.generate.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "session_id",
        "organization_id",
        "employee_id",
        "conversation_id",
        "employee_lifecycle_version",
        "conversation_lifecycle_version",
        "expires_at",
    ],
)
def test_confirmation_changed_session_rejected(
    context, field,
):

    original = getattr(context.identity, field)

    if field == "expires_at":
        value = original + timedelta(minutes=1)

    elif field.endswith("_version"):
        value = original + 1

    else:
        value = uuid4()

    context.authenticate.return_value = replace(
        context.identity,
        **{field: value},
    )

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.issue.assert_not_called()
    context.generate.assert_not_called()


def test_confirmation_authentication_failure(context):

    context.authenticate.side_effect = (
        CustomerAuthenticationError()
    )

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.issue.assert_not_called()
    context.generate.assert_not_called()


def test_confirmation_cannot_outlive_session(context):

    context.issue.return_value = replace(
        context.issued,
        expires_at=context.identity.expires_at
        + timedelta(seconds=1),
    )

    with pytest.raises(CustomerConfirmationError):
        execute(context)

    context.generate.assert_not_called()


def test_generation_original_session_binding(context):

    result = replace(
        context.result,
        language_decision=LanguagePersistenceDecision(
            action="preserve",
            language="en",
        ),
    )

    bound = AuthenticatedCustomerTranscription(
        identity=context.identity,
        voice_result=result,
    )

    context.voice.transcribe_authenticated.return_value = bound

    outcome = execute(context)

    assert outcome.status == "generated"

    context.generate.assert_called_once_with(
        context.db,
        transcription=bound,
        token=context.token,
    )

    context.issue.assert_not_called()


def test_generation_authentication_failure(context):

    result = replace(
        context.result,
        language_decision=LanguagePersistenceDecision(
            action="preserve",
            language="en",
        ),
    )

    context.voice.transcribe_authenticated.return_value = (
        AuthenticatedCustomerTranscription(
            identity=context.identity,
            voice_result=result,
        )
    )

    context.generate.side_effect = (
        CustomerAuthenticationError()
    )

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.issue.assert_not_called()

def prepare_owned_execution(context):

    from app.schemas.voice import STTRequest

    from app.services.customer_operation_service import (
        CustomerOperationOwnership,
    )

    from app.services.customer_operation_fingerprint import (
        build_operation_fingerprint,
    )

    context.request = STTRequest(
        audio_data=b"sample-audio",
        audio_format="wav",
        language="en",
    )

    return CustomerOperationOwnership(
        operation_id=uuid4(),
        execution_id=uuid4(),
        identity=context.identity,
        fingerprint=build_operation_fingerprint(
            idempotency_key="owned-orchestration-12345",
            request=context.request,
        ),
    )


def execute_owned(context, ownership):

    return context.orchestration.execute_owned(
        **context.scope,
        token=context.token,
        request=context.request,
        ownership=ownership,
    )


def test_owned_confirmation_atomic_completion(
    context,
    monkeypatch,
):

    from app.services import customer_operation_service

    ownership = prepare_owned_execution(context)

    events = []

    fence = Mock(
        side_effect=lambda *a, **k: events.append("fence")
    )

    complete = Mock(
        side_effect=lambda *a, **k: events.append("complete")
    )

    def issue(*args, **kwargs):

        events.append("issue")

        return context.issued

    context.issue.side_effect = issue

    monkeypatch.setattr(
        customer_operation_service,
        "require_operation_ownership",
        fence,
    )

    monkeypatch.setattr(
        customer_operation_service,
        "complete_customer_operation",
        complete,
    )

    payload = execute_owned(context, ownership)

    assert events == ["fence", "issue", "complete"]

    context.voice.transcribe_authenticated.assert_called_once_with(
        **context.scope,
        token=context.token,
        request=context.request,
        ownership=ownership,
    )

    complete.assert_called_once_with(
        context.db,
        ownership=ownership,
        token=context.token,
        payload=payload,
    )

    assert payload.confirmation_id == context.issued.confirmation_id

    context.db.commit.assert_not_called()

    context.db.begin.return_value.__exit__.assert_called_once_with(
        None, None, None,
    )


def test_owned_confirmation_lost_ownership(
    context,
    monkeypatch,
):

    from app.services import customer_operation_service

    ownership = prepare_owned_execution(context)

    error = (
        customer_operation_service.CustomerOperationOwnershipError
    )

    monkeypatch.setattr(
        customer_operation_service,
        "require_operation_ownership",
        Mock(side_effect=error()),
    )

    complete = Mock()

    monkeypatch.setattr(
        customer_operation_service,
        "complete_customer_operation",
        complete,
    )

    with pytest.raises(error):

        execute_owned(context, ownership)

    context.issue.assert_not_called()
    complete.assert_not_called()


def test_owned_confirmation_completion_failure(
    context,
    monkeypatch,
):

    from app.services import customer_operation_service

    ownership = prepare_owned_execution(context)

    error = (
        customer_operation_service.CustomerOperationOwnershipError
    )

    monkeypatch.setattr(
        customer_operation_service,
        "require_operation_ownership",
        Mock(),
    )

    monkeypatch.setattr(
        customer_operation_service,
        "complete_customer_operation",
        Mock(side_effect=error()),
    )

    with pytest.raises(error):

        execute_owned(context, ownership)

    context.issue.assert_called_once()

    assert (
        context.db.begin.return_value.__exit__.call_args.args[0]
        is error
    )

    context.db.commit.assert_not_called()


def test_owned_generation_receives_ownership(context):

    ownership = prepare_owned_execution(context)

    result = replace(
        context.result,
        language_decision=LanguagePersistenceDecision(
            action="preserve",
            language="en",
        ),
    )

    bound = AuthenticatedCustomerTranscription(
        identity=context.identity,
        voice_result=result,
    )

    context.voice.transcribe_authenticated.return_value = bound

    payload = execute_owned(context, ownership)

    assert payload is context.generation

    context.generate.assert_called_once_with(
        context.db,
        transcription=bound,
        token=context.token,
        ownership=ownership,
    )

    context.issue.assert_not_called()


def test_owned_execution_requires_ownership(context):

    from app.services.customer_operation_service import (
        CustomerOperationOwnershipError,
    )

    prepare_owned_execution(context)

    with pytest.raises(CustomerOperationOwnershipError):

        execute_owned(context, None)

    context.voice.transcribe_authenticated.assert_not_called()


def test_owned_execution_rejects_changed_audio(context):

    from app.services.customer_operation_service import (
        CustomerOperationOwnershipError,
    )

    ownership = prepare_owned_execution(context)

    context.request = context.request.model_copy(
        update={"audio_data": b"changed-audio"}
    )

    with pytest.raises(CustomerOperationOwnershipError):

        execute_owned(context, ownership)

    context.voice.transcribe_authenticated.assert_not_called()


def test_owned_execution_rejects_changed_session(context):

    from app.services.customer_operation_service import (
        CustomerOperationOwnershipError,
    )

    ownership = prepare_owned_execution(context)

    context.voice.transcribe_authenticated.return_value = (
        AuthenticatedCustomerTranscription(
            identity=replace(
                context.identity,
                session_id=uuid4(),
            ),
            voice_result=context.result,
        )
    )

    with pytest.raises(CustomerOperationOwnershipError):

        execute_owned(context, ownership)

    context.issue.assert_not_called()
    context.generate.assert_not_called()


def test_owned_execution_rejects_cross_conversation(context):

    from app.services.customer_operation_service import (
        CustomerOperationOwnershipError,
    )

    ownership = prepare_owned_execution(context)

    ownership = replace(
        ownership,
        identity=replace(
            ownership.identity,
            conversation_id=uuid4(),
        ),
    )

    with pytest.raises(CustomerOperationOwnershipError):

        execute_owned(context, ownership)

    context.voice.transcribe_authenticated.assert_not_called()

@pytest.fixture
def pending_orchestration(context, monkeypatch):

    from app.services.customer_operation_fingerprint import (
        build_operation_fingerprint,
    )

    ownership = prepare_owned_execution(context)

    context.request = context.request.model_copy(
        update={"language": None}
    )

    ownership = replace(
        ownership,
        fingerprint=build_operation_fingerprint(
            idempotency_key="pending-orchestration-12345",
            request=context.request,
        ),
    )

    state = replace(
        context.result.language_state,
        preferred_language=None,
        language_source=None,
        language_updated_at=None,
        language_version=0,
    )

    result = replace(
        context.result,
        language_state=state,
        language_decision=LanguagePersistenceDecision(
            action="persist",
            language="en",
        ),
        automatic_language_pending=True,
    )

    bound = AuthenticatedCustomerTranscription(
        identity=context.identity,
        voice_result=result,
    )

    context.voice.transcribe_authenticated.return_value = bound

    validator = Mock()

    monkeypatch.setattr(
        service,
        "require_pending_automatic_language",
        validator,
    )

    context.pending = result
    context.bound = bound
    context.ownership = ownership
    context.validator = validator

    return context


def test_owned_pending_language_reaches_generation(
    pending_orchestration,
):

    context = pending_orchestration

    payload = execute_owned(
        context,
        context.ownership,
    )

    assert payload is context.generation

    context.validator.assert_called_once_with(
        context.pending
    )

    context.generate.assert_called_once_with(
        context.db,
        transcription=context.bound,
        token=context.token,
        ownership=context.ownership,
    )

    context.actionable.assert_not_called()
    context.issue.assert_not_called()
    context.build.assert_not_called()


def test_unowned_pending_language_rejected(
    pending_orchestration,
):

    from app.services.customer_operation_service import (
        CustomerOperationOwnershipError,
    )

    context = pending_orchestration

    with pytest.raises(CustomerOperationOwnershipError):

        execute(context)

    context.generate.assert_not_called()
    context.issue.assert_not_called()
    context.validator.assert_not_called()


def test_owned_early_language_persistence_rejected(
    pending_orchestration,
):

    from app.services.customer_operation_service import (
        CustomerOperationOwnershipError,
    )

    context = pending_orchestration

    context.voice.transcribe_authenticated.return_value = (
        replace(
            context.bound,
            voice_result=replace(
                context.pending,
                automatic_language_pending=False,
            ),
        )
    )

    with pytest.raises(CustomerOperationOwnershipError):

        execute_owned(context, context.ownership)

    context.generate.assert_not_called()
    context.issue.assert_not_called()


@pytest.mark.parametrize("value", [None, 1, "true"])
def test_invalid_orchestration_pending_flag(
    pending_orchestration,
    value,
):

    context = pending_orchestration

    context.voice.transcribe_authenticated.return_value = (
        replace(
            context.bound,
            voice_result=replace(
                context.pending,
                automatic_language_pending=value,
            ),
        )
    )

    with pytest.raises(service.CustomerConfirmationError):

        execute_owned(context, context.ownership)

    context.generate.assert_not_called()
    context.issue.assert_not_called()


def test_pending_confirmation_conflict(
    pending_orchestration,
):

    context = pending_orchestration

    context.voice.transcribe_authenticated.return_value = (
        replace(
            context.bound,
            voice_result=replace(
                context.pending,
                language_decision=LanguagePersistenceDecision(
                    action="confirm",
                    language="en",
                ),
            ),
        )
    )

    with pytest.raises(service.CustomerConfirmationError):

        execute_owned(context, context.ownership)

    context.generate.assert_not_called()
    context.issue.assert_not_called()


def test_pending_validation_failure_blocks_generation(
    pending_orchestration,
):

    from app.services.conversation_language_service import (
        ConversationLanguageValidationError,
    )

    context = pending_orchestration

    context.validator.side_effect = (
        ConversationLanguageValidationError(
            "Invalid pending language"
        )
    )

    with pytest.raises(ConversationLanguageValidationError):

        execute_owned(context, context.ownership)

    context.generate.assert_not_called()
    context.issue.assert_not_called()
