from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.services import customer_generation_service as service

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    generate_customer_credential,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services.customer_voice_service import (
    AuthenticatedCustomerTranscription,
)

from app.services.conversation_voice_service import (
    ConversationVoiceResult,
)

from app.services.conversation_language_service import (
    ConversationLanguageState,
)

from app.services.voice_language_persistence_policy import (
    LanguagePersistenceDecision,
)

from app.services.voice_generation_service import (
    VoiceGenerationResult,
)


@pytest.fixture
def context(monkeypatch):

    now = datetime.now(timezone.utc)

    identity = CustomerSessionIdentity(
        session_id=uuid4(),
        organization_id=uuid4(),
        employee_id=uuid4(),
        conversation_id=uuid4(),
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
        expires_at=now + timedelta(minutes=30),
    )

    state = ConversationLanguageState(
        conversation_id=identity.conversation_id,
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
            action="preserve",
            language="en",
        ),
        organization_id=identity.organization_id,
        employee_id=identity.employee_id,
    )

    bound = AuthenticatedCustomerTranscription(
        identity=identity,
        voice_result=result,
    )

    token = generate_customer_credential().raw_token

    from app.schemas.conversation_generation import (
        ConversationGenerationResponse,
        GeneratedMessageResponse,
    )

    from app.services import (
        customer_generation_authorization as authorization
    )

    message = GeneratedMessageResponse(
        id=uuid4(),
        conversation_id=identity.conversation_id,
        role="assistant",
        content="Welcome to our Python course.",
        metadata={},
        created_at=now,
    )

    response = ConversationGenerationResponse.model_construct(
        conversation_id=identity.conversation_id,
        assistant_message=message,
    )

    generation = VoiceGenerationResult(
        generation=response,
    )

    authenticate = Mock(return_value=identity)

    monkeypatch.setattr(
        authorization,
        "authenticate_customer_session",
        authenticate,
    )

    def default_generate(db, **kwargs):

        authorize = kwargs["authorize"]

        authorize(db)
        authorize(db)

        kwargs["validate_response"](response)

        authorize(db)

        return generation

    generate = Mock(side_effect=default_generate)

    actionable = Mock()

    monkeypatch.setattr(
        service,
        "generate_from_trusted_voice",
        generate,
    )

    monkeypatch.setattr(
        service,
        "require_actionable_transcription",
        actionable,
    )

    return SimpleNamespace(
        identity=identity,
        state=state,
        result=result,
        bound=bound,
        token=token,
        generation=generation,
        generate=generate,
        actionable=actionable,
        db=Mock(),
    )


def execute(context):

    return service.generate_authenticated_customer_response(
        context.db,
        transcription=context.bound,
        token=context.token,
    )


def test_authenticated_generation_success(context):

    outcome = execute(context)

    assert type(outcome) is (
        service.AuthenticatedCustomerGeneration
    )

    assert outcome.generation is context.generation

    assert outcome.payload.conversation_id == (
        context.identity.conversation_id
    )

    assert outcome.payload.message == (
        context.generation.generation.assistant_message.content
    )

    assert outcome.payload.language == "en"

    context.actionable.assert_called_once_with(
        context.result
    )

    context.generate.assert_called_once()

    call = context.generate.call_args

    assert call.args == (context.db,)

    assert call.kwargs["organization_id"] == (
        context.identity.organization_id
    )

    assert call.kwargs["employee_id"] == (
        context.identity.employee_id
    )

    assert call.kwargs["conversation_id"] == (
        context.identity.conversation_id
    )

    assert call.kwargs["voice_result"] is context.result

    assert callable(call.kwargs["authorize"])

    assert isinstance(
        call.kwargs["validate_response"],
        service.CustomerVoiceResponseCapture,
    )


@pytest.mark.parametrize(
    "value",
    [None, {}, "invalid", 1],
)
def test_invalid_bound_transcription(context, value):

    context.bound = value

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.generate.assert_not_called()
    context.actionable.assert_not_called()


@pytest.mark.parametrize(
    "field",
    ["identity", "voice_result"],
)
def test_invalid_bound_fields(context, field):

    context.bound = replace(
        context.bound,
        **{field: None},
    )

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.generate.assert_not_called()


@pytest.mark.parametrize(
    "field",
    ["organization_id", "employee_id"],
)
def test_cross_scope_generation_rejected(context, field):

    result = replace(
        context.result,
        **{field: uuid4()},
    )

    context.bound = replace(
        context.bound,
        voice_result=result,
    )

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.generate.assert_not_called()
    context.actionable.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "conversation_id",
        "employee_lifecycle_version",
        "conversation_lifecycle_version",
    ],
)
def test_stale_conversation_scope_rejected(context, field):

    original = getattr(context.state, field)

    value = (
        uuid4()
        if field == "conversation_id"
        else original + 1
    )

    state = replace(
        context.state,
        **{field: value},
    )

    result = replace(
        context.result,
        language_state=state,
    )

    context.bound = replace(
        context.bound,
        voice_result=result,
    )

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.generate.assert_not_called()
    context.actionable.assert_not_called()


@pytest.mark.parametrize(
    "token",
    [None, "", "invalid", "Bearer invalid"],
)
def test_invalid_token_blocks_generation(context, token):

    context.token = token

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.generate.assert_not_called()


def test_expired_session_blocks_generation(context):

    identity = replace(
        context.identity,
        expires_at=datetime.now(timezone.utc)
        - timedelta(seconds=1),
    )

    context.bound = replace(
        context.bound,
        identity=identity,
    )

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.generate.assert_not_called()


def test_actionable_gate_failure_blocks_generation(context):

    context.actionable.side_effect = ValueError(
        "Transcription rejected"
    )

    with pytest.raises(ValueError):
        execute(context)

    context.generate.assert_not_called()


def test_generation_authentication_failure(context):

    context.generate.side_effect = (
        CustomerAuthenticationError()
    )

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.generate.assert_called_once()


def test_session_bound_result_repr_is_private(context):

    representation = repr(context.bound)

    assert str(context.identity.session_id) not in representation
    assert "voice_result=" not in representation
    assert "identity=" not in representation
    assert context.token not in representation



def test_generation_three_checkpoints(
    context, monkeypatch,
):

    from app.services import (
        customer_generation_authorization as authorization
    )

    authenticate = Mock(
        return_value=context.identity
    )

    monkeypatch.setattr(
        authorization,
        "authenticate_customer_session",
        authenticate,
    )

    def generate(db, **kwargs):

        authorize = kwargs["authorize"]

        authorize(db)
        authorize(db)

        kwargs["validate_response"](
            context.generation.generation
        )

        authorize(db)

        return context.generation

    context.generate.side_effect = generate

    outcome = execute(context)

    assert type(outcome) is (
        service.AuthenticatedCustomerGeneration
    )

    assert outcome.generation is context.generation

    assert outcome.payload.conversation_id == (
        context.identity.conversation_id
    )

    assert outcome.payload.message == (
        context.generation.generation.assistant_message.content
    )

    assert outcome.payload.language == "en"

    assert authenticate.call_count == 3

    for call in authenticate.call_args_list:

        assert call.args == (context.db,)

        assert call.kwargs == {
            "organization_id": context.identity.organization_id,
            "employee_id": context.identity.employee_id,
            "conversation_id": context.identity.conversation_id,
            "token": context.token,
        }


@pytest.mark.parametrize("checkpoint", [1, 2, 3])
def test_revocation_at_generation_checkpoint(
    context, monkeypatch, checkpoint,
):

    from app.services import (
        customer_generation_authorization as authorization
    )

    authenticate = Mock(
        side_effect=(
            [context.identity] * (checkpoint - 1)
            + [CustomerAuthenticationError()]
        )
    )

    monkeypatch.setattr(
        authorization,
        "authenticate_customer_session",
        authenticate,
    )

    def generate(db, **kwargs):

        authorize = kwargs["authorize"]

        authorize(db)
        authorize(db)

        kwargs["validate_response"](
            context.generation.generation
        )

        authorize(db)

        return context.generation

    context.generate.side_effect = generate

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    assert authenticate.call_count == checkpoint


@pytest.mark.parametrize("checkpoint", [1, 2, 3])
def test_session_replacement_during_generation(
    context, monkeypatch, checkpoint,
):

    from app.services import (
        customer_generation_authorization as authorization
    )

    replacement = replace(
        context.identity,
        session_id=uuid4(),
    )

    authenticate = Mock(
        side_effect=(
            [context.identity] * (checkpoint - 1)
            + [replacement]
        )
    )

    monkeypatch.setattr(
        authorization,
        "authenticate_customer_session",
        authenticate,
    )

    def generate(db, **kwargs):

        authorize = kwargs["authorize"]

        authorize(db)
        authorize(db)

        kwargs["validate_response"](
            context.generation.generation
        )

        authorize(db)

        return context.generation

    context.generate.side_effect = generate

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    assert authenticate.call_count == checkpoint



def test_missing_capture_blocks_final_authorization(context):

    def generate(db, **kwargs):

        authorize = kwargs["authorize"]

        authorize(db)
        authorize(db)

        # Missing response validation must block commit.
        authorize(db)

        db.commit()

        return context.generation

    context.generate.side_effect = generate

    with pytest.raises(service.CustomerVoiceResponseError):
        execute(context)

    context.db.commit.assert_not_called()


@pytest.mark.parametrize("checks", [0, 1, 2])
def test_incomplete_authorization_rejected(context, checks):

    def generate(db, **kwargs):

        for _ in range(checks):
            kwargs["authorize"](db)

        kwargs["validate_response"](
            context.generation.generation
        )

        return context.generation

    context.generate.side_effect = generate

    with pytest.raises(CustomerAuthenticationError):
        execute(context)


def test_duplicate_response_capture_rejected(context):

    def generate(db, **kwargs):

        authorize = kwargs["authorize"]

        authorize(db)
        authorize(db)

        capture = kwargs["validate_response"]

        capture(context.generation.generation)

        capture(context.generation.generation)

        authorize(db)

        db.commit()

        return context.generation

    context.generate.side_effect = generate

    with pytest.raises(service.CustomerVoiceResponseError):
        execute(context)

    context.db.commit.assert_not_called()


def test_invalid_response_blocks_final_commit(context):

    def generate(db, **kwargs):

        authorize = kwargs["authorize"]

        authorize(db)
        authorize(db)

        kwargs["validate_response"](None)

        authorize(db)

        db.commit()

        return context.generation

    context.generate.side_effect = generate

    with pytest.raises(service.CustomerVoiceResponseError):
        execute(context)

    context.db.commit.assert_not_called()


def test_exact_validated_payload_is_delivered(context):

    captured = []

    def generate(db, **kwargs):

        authorize = kwargs["authorize"]

        authorize(db)
        authorize(db)

        capture = kwargs["validate_response"]

        capture(context.generation.generation)

        captured.append(capture.require_payload())

        authorize(db)

        return context.generation

    context.generate.side_effect = generate

    outcome = execute(context)

    assert outcome.payload is captured[0]


def test_customer_generation_result_repr_is_private(context):

    outcome = execute(context)

    representation = repr(outcome)

    assert outcome.payload.message not in representation

    assert "generation=" not in representation

    assert "payload=" not in representation

    assert context.token not in representation


def test_fourth_authorization_rejected(context):

    def generate(db, **kwargs):

        authorize = kwargs["authorize"]

        authorize(db)
        authorize(db)

        kwargs["validate_response"](
            context.generation.generation
        )

        authorize(db)

        authorize(db)

        db.commit()

        return context.generation

    context.generate.side_effect = generate

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.db.commit.assert_not_called()

def prepare_generation_ownership(context):

    from app.schemas.voice import STTRequest

    from app.services.customer_operation_service import (
        CustomerOperationOwnership,
    )

    from app.services.customer_operation_fingerprint import (
        build_operation_fingerprint,
    )

    request = STTRequest(
        audio_data=b"test-audio",
        audio_format="wav",
        language="en",
    )

    return CustomerOperationOwnership(
        operation_id=uuid4(),
        execution_id=uuid4(),
        identity=context.identity,
        fingerprint=build_operation_fingerprint(
            idempotency_key="generation-operation-12345",
            request=request,
        ),
    )


def test_owned_generation_completes_at_final_checkpoint(
    context,
    monkeypatch,
):

    from app.services import customer_operation_service

    ownership = prepare_generation_ownership(context)

    events = []

    fence = Mock(
        side_effect=lambda *a, **k: events.append("fence")
    )

    complete = Mock(
        side_effect=lambda *a, **k: events.append("complete")
    )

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

    outcome = service.generate_authenticated_customer_response(
        context.db,
        transcription=context.bound,
        token=context.token,
        ownership=ownership,
    )

    assert events == ["fence", "fence", "complete"]

    complete.assert_called_once_with(
        context.db,
        ownership=ownership,
        token=context.token,
        payload=outcome.payload,
    )

    assert complete.call_args.kwargs["payload"] is outcome.payload

    context.db.commit.assert_not_called()


@pytest.mark.parametrize("failure_checkpoint", [0, 1])
def test_owned_generation_blocks_lost_ownership(
    context,
    monkeypatch,
    failure_checkpoint,
):

    from app.services import customer_operation_service

    ownership = prepare_generation_ownership(context)

    error = (
        customer_operation_service.CustomerOperationOwnershipError
    )

    effects = [None, None]
    effects[failure_checkpoint] = error()

    fence = Mock(side_effect=effects)
    complete = Mock()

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

    with pytest.raises(error):

        service.generate_authenticated_customer_response(
            context.db,
            transcription=context.bound,
            token=context.token,
            ownership=ownership,
        )

    complete.assert_not_called()


def test_owned_generation_blocks_completion_failure(
    context,
    monkeypatch,
):

    from app.services import customer_operation_service

    ownership = prepare_generation_ownership(context)

    error = (
        customer_operation_service.CustomerOperationOwnershipError
    )

    monkeypatch.setattr(
        customer_operation_service,
        "require_operation_ownership",
        Mock(),
    )

    complete = Mock(side_effect=error())

    monkeypatch.setattr(
        customer_operation_service,
        "complete_customer_operation",
        complete,
    )

    with pytest.raises(error):

        service.generate_authenticated_customer_response(
            context.db,
            transcription=context.bound,
            token=context.token,
            ownership=ownership,
        )

    complete.assert_called_once()

    context.db.commit.assert_not_called()


def test_owned_generation_rejects_cross_session(
    context,
):

    from app.services.customer_operation_service import (
        CustomerOperationOwnershipError,
    )

    ownership = prepare_generation_ownership(context)

    ownership = replace(
        ownership,
        identity=replace(
            ownership.identity,
            session_id=uuid4(),
        ),
    )

    with pytest.raises(CustomerOperationOwnershipError):

        service.generate_authenticated_customer_response(
            context.db,
            transcription=context.bound,
            token=context.token,
            ownership=ownership,
        )

    context.generate.assert_not_called()

@pytest.fixture
def pending_generation(context, monkeypatch):

    from app.schemas.voice import STTRequest

    from app.services import (
        customer_operation_service as operations,
        voice_pending_language as pending,
    )

    from app.services.customer_operation_fingerprint import (
        build_operation_fingerprint,
    )

    state = replace(
        context.state,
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

    context.bound = replace(
        context.bound,
        voice_result=result,
    )

    request = STTRequest(
        audio_data=b"sample-audio",
        audio_format="wav",
        language=None,
    )

    ownership = operations.CustomerOperationOwnership(
        operation_id=uuid4(),
        execution_id=uuid4(),
        identity=context.identity,
        fingerprint=build_operation_fingerprint(
            idempotency_key="pending-generation-12345",
            request=request,
        ),
    )

    validator = Mock(
        return_value=SimpleNamespace(language="en")
    )

    monkeypatch.setattr(
        service,
        "require_pending_automatic_language",
        validator,
    )

    events = []

    fence = Mock(
        side_effect=lambda *a, **k: events.append("fence")
    )

    persist = Mock(
        side_effect=lambda *a, **k: events.append("language")
    )

    complete = Mock(
        side_effect=lambda *a, **k: events.append("complete")
    )

    monkeypatch.setattr(
        operations,
        "require_operation_ownership",
        fence,
    )

    monkeypatch.setattr(
        operations,
        "complete_customer_operation",
        complete,
    )

    monkeypatch.setattr(
        pending,
        "persist_pending_automatic_language",
        persist,
    )

    context.ownership = ownership
    context.validator = validator
    context.fence = fence
    context.persist = persist
    context.complete = complete
    context.events = events
    context.operations = operations

    return context


def execute_pending(context):

    return service.generate_authenticated_customer_response(
        context.db,
        transcription=context.bound,
        token=context.token,
        ownership=context.ownership,
    )


def test_pending_generation_transaction_order(
    pending_generation,
):

    context = pending_generation

    outcome = execute_pending(context)

    assert context.events == [
        "fence",
        "fence",
        "fence",
        "language",
        "complete",
    ]

    assert outcome.payload.language == "en"

    context.persist.assert_called_once_with(
        context.db,
        organization_id=context.identity.organization_id,
        employee_id=context.identity.employee_id,
        conversation_id=context.identity.conversation_id,
        result=context.bound.voice_result,
    )

    context.complete.assert_called_once_with(
        context.db,
        ownership=context.ownership,
        token=context.token,
        payload=outcome.payload,
    )

    assert (
        context.generate.call_args.kwargs[
            "allow_pending_automatic_language"
        ] is True
    )

    context.actionable.assert_not_called()
    context.db.commit.assert_not_called()


def test_pending_generation_requires_ownership(
    pending_generation,
):

    context = pending_generation

    with pytest.raises(
        context.operations.CustomerOperationOwnershipError
    ):

        execute(context)

    context.generate.assert_not_called()
    context.persist.assert_not_called()
    context.complete.assert_not_called()


def test_pending_generation_rejects_invalid_language(
    pending_generation,
):

    from app.services.conversation_language_service import (
        ConversationLanguageValidationError,
    )

    context = pending_generation

    context.validator.side_effect = (
        ConversationLanguageValidationError(
            "Invalid pending language"
        )
    )

    with pytest.raises(ConversationLanguageValidationError):

        execute_pending(context)

    context.generate.assert_not_called()
    context.persist.assert_not_called()
    context.complete.assert_not_called()


def test_pending_generation_final_fence_failure(
    pending_generation,
):

    context = pending_generation

    error = (
        context.operations.CustomerOperationOwnershipError
    )

    context.fence.side_effect = [
        None,
        None,
        error(),
    ]

    with pytest.raises(error):

        execute_pending(context)

    context.persist.assert_not_called()
    context.complete.assert_not_called()
    context.db.commit.assert_not_called()


def test_pending_generation_language_write_failure(
    pending_generation,
):

    from app.services.conversation_language_service import (
        ConversationLanguagePersistenceError,
    )

    context = pending_generation

    context.persist.side_effect = (
        ConversationLanguagePersistenceError(
            "Language write failed"
        )
    )

    with pytest.raises(ConversationLanguagePersistenceError):

        execute_pending(context)

    context.complete.assert_not_called()
    context.db.commit.assert_not_called()


def test_pending_generation_completion_failure(
    pending_generation,
):

    context = pending_generation

    error = (
        context.operations.CustomerOperationOwnershipError
    )

    context.complete.side_effect = error()

    with pytest.raises(error):

        execute_pending(context)

    context.persist.assert_called_once()
    context.complete.assert_called_once()
    context.db.commit.assert_not_called()


def test_pending_generation_response_validation_failure(
    pending_generation,
):

    context = pending_generation

    def invalid_response(db, **kwargs):

        authorize = kwargs["authorize"]

        authorize(db)
        authorize(db)

        kwargs["validate_response"](None)

        authorize(db)

    context.generate.side_effect = invalid_response

    with pytest.raises(service.CustomerVoiceResponseError):

        execute_pending(context)

    context.persist.assert_not_called()
    context.complete.assert_not_called()


def test_pending_generation_missing_response_capture(
    pending_generation,
):

    context = pending_generation

    def missing_response(db, **kwargs):

        authorize = kwargs["authorize"]

        authorize(db)
        authorize(db)
        authorize(db)

    context.generate.side_effect = missing_response

    with pytest.raises(service.CustomerVoiceResponseError):

        execute_pending(context)

    context.persist.assert_not_called()
    context.complete.assert_not_called()
