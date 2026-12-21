from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, MagicMock
from uuid import uuid4

import pytest

from app.services import customer_voice_service as customer
from app.services import conversation_voice_service as voice

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    generate_customer_credential,
)

from app.services.customer_session_service import (
    CustomerSessionIdentity,
)

from app.services.conversation_language_service import (
    ConversationLanguageState,
)

from app.services.voice_language_persistence_policy import (
    LanguagePersistenceDecision,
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

    identity = CustomerSessionIdentity(
        session_id=uuid4(),
        **scope,
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
        expires_at=now + timedelta(minutes=30),
    )

    state = ConversationLanguageState(
        conversation_id=scope["conversation_id"],
        preferred_language="en",
        language_source="explicit",
        language_updated_at=now,
        language_version=1,
        employee_lifecycle_version=2,
        conversation_lifecycle_version=3,
    )

    result = voice.ConversationVoiceResult(
        transcription=Mock(),
        language_state=state,
        language_decision=LanguagePersistenceDecision(
            action="preserve",
            language="en",
        ),
        organization_id=scope["organization_id"],
        employee_id=scope["employee_id"],
    )

    authenticate = Mock(return_value=identity)

    monkeypatch.setattr(
        customer,
        "authenticate_customer_session",
        authenticate,
    )

    internal = voice.ConversationVoiceService()

    first_db = Mock()
    final_db = Mock()

    def transcribe(**kwargs):

        authorize = kwargs["authorize"]

        authorize(first_db)
        authorize(final_db)

        return result

    internal.transcribe = Mock(
        side_effect=transcribe
    )

    service = customer.CustomerVoiceService(
        voice_service=internal,
    )

    return SimpleNamespace(
        service=service,
        internal=internal,
        scope=scope,
        token=token,
        identity=identity,
        state=state,
        result=result,
        authenticate=authenticate,
        first_db=first_db,
        final_db=final_db,
        request=Mock(),
    )


def execute(context):

    return context.service.transcribe(
        **context.scope,
        token=context.token,
        request=context.request,
    )


def test_authenticated_voice_success(context):

    assert execute(context) == context.result

    assert context.authenticate.call_count == 2

    calls = context.authenticate.call_args_list

    assert calls[0].args[0] is context.first_db
    assert calls[1].args[0] is context.final_db

    for call in calls:

        assert call.kwargs == {
            **context.scope,
            "token": context.token,
        }


@pytest.mark.parametrize(
    "token",
    [None, "", "invalid", "Bearer invalid"],
)
def test_invalid_token_blocks_inference(context, token):

    context.token = token

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.internal.transcribe.assert_not_called()
    context.authenticate.assert_not_called()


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

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    context.internal.transcribe.assert_not_called()


def test_initial_authentication_failure(context):

    context.authenticate.side_effect = (
        CustomerAuthenticationError()
    )

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    assert context.authenticate.call_count == 1


def test_revocation_during_inference(context):

    context.authenticate.side_effect = [
        context.identity,
        CustomerAuthenticationError(),
    ]

    with pytest.raises(CustomerAuthenticationError):
        execute(context)

    assert context.authenticate.call_count == 2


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
def test_changed_session_identity(context, field):

    original = getattr(context.identity, field)

    if field == "expires_at":

        changed = original + timedelta(minutes=1)

    elif field.endswith("_version"):

        changed = original + 1

    else:

        changed = uuid4()

    context.authenticate.side_effect = [
        context.identity,
        replace(
            context.identity,
            **{field: changed},
        ),
    ]

    with pytest.raises(CustomerAuthenticationError):
        execute(context)


def test_expired_session(context):

    context.authenticate.return_value = replace(
        context.identity,
        expires_at=datetime.now(timezone.utc)
        - timedelta(seconds=1),
    )

    with pytest.raises(CustomerAuthenticationError):
        execute(context)


def test_session_expires_during_inference(context):

    context.authenticate.side_effect = [
        context.identity,
        replace(
            context.identity,
            expires_at=datetime.now(timezone.utc)
            - timedelta(seconds=1),
        ),
    ]

    with pytest.raises(CustomerAuthenticationError):
        execute(context)


@pytest.mark.parametrize(
    "value",
    [True, -1, "2", 9223372036854775808],
)
def test_invalid_session_revision(context, value):

    context.authenticate.return_value = replace(
        context.identity,
        employee_lifecycle_version=value,
    )

    with pytest.raises(CustomerAuthenticationError):
        execute(context)


@pytest.mark.parametrize("count", [0, 1, 3])
def test_missing_or_extra_authorization_checkpoints(
    context, count,
):

    def transcribe(**kwargs):

        for _ in range(count):

            kwargs["authorize"](context.first_db)

        return context.result

    context.internal.transcribe.side_effect = transcribe

    with pytest.raises(CustomerAuthenticationError):
        execute(context)


@pytest.mark.parametrize(
    "field",
    ["organization_id", "employee_id"],
)
def test_invalid_result_scope(context, field):

    def transcribe(**kwargs):

        kwargs["authorize"](context.first_db)
        kwargs["authorize"](context.final_db)

        return replace(
            context.result,
            **{field: uuid4()},
        )

    context.internal.transcribe.side_effect = transcribe

    with pytest.raises(CustomerAuthenticationError):
        execute(context)


@pytest.mark.parametrize(
    "field, value",
    [
        ("conversation_id", uuid4()),
        ("employee_lifecycle_version", 99),
        ("conversation_lifecycle_version", 99),
    ],
)
def test_invalid_result_state(context, field, value):

    def transcribe(**kwargs):

        kwargs["authorize"](context.first_db)
        kwargs["authorize"](context.final_db)

        return replace(
            context.result,
            language_state=replace(
                context.state,
                **{field: value},
            ),
        )

    context.internal.transcribe.side_effect = transcribe

    with pytest.raises(CustomerAuthenticationError):
        execute(context)


def test_finalization_authentication_failure_blocks_write(
    context, monkeypatch,
):

    db = MagicMock()

    factory = MagicMock()

    factory.return_value.__enter__.return_value = db

    internal = voice.ConversationVoiceService(
        session_factory=factory,
    )

    read_state = Mock(return_value=context.state)
    setter = Mock()

    monkeypatch.setattr(
        voice,
        "get_active_conversation_language",
        read_state,
    )

    monkeypatch.setattr(
        voice,
        "set_automatic_conversation_language",
        setter,
    )

    authorize = Mock(
        side_effect=CustomerAuthenticationError()
    )

    with pytest.raises(CustomerAuthenticationError):

        internal._finalize_language(
            scope=context.scope,
            initial=context.state,
            decision=LanguagePersistenceDecision(
                action="persist",
                language="te",
            ),
            authorize=authorize,
        )

    authorize.assert_called_once_with(db)

    read_state.assert_not_called()
    setter.assert_not_called()

    db.commit.assert_not_called()


def test_finalization_authorizes_before_language_write(
    context, monkeypatch,
):

    db = MagicMock()

    factory = MagicMock()

    factory.return_value.__enter__.return_value = db

    internal = voice.ConversationVoiceService(
        session_factory=factory,
    )

    events = []

    def authorize(session):

        assert session is db

        events.append("authorize")

    def read_state(*args, **kwargs):

        events.append("read")

        assert kwargs["lock"] is True

        return context.state

    def persist(*args, **kwargs):

        events.append("persist")

        return replace(
            context.state,
            preferred_language="te",
            language_source="automatic",
            language_version=2,
        )

    monkeypatch.setattr(
        voice,
        "get_active_conversation_language",
        read_state,
    )

    monkeypatch.setattr(
        voice,
        "set_automatic_conversation_language",
        persist,
    )

    result = internal._finalize_language(
        scope=context.scope,
        initial=context.state,
        decision=LanguagePersistenceDecision(
            action="persist",
            language="te",
        ),
        authorize=authorize,
    )

    assert events == [
        "authorize",
        "read",
        "persist",
    ]

    assert result.preferred_language == "te"
    assert result.language_version == 2

def prepare_voice_ownership(context):

    from app.schemas.voice import STTRequest

    from app.services.customer_operation_service import (
        CustomerOperationOwnership,
    )

    from app.services.customer_operation_fingerprint import (
        build_operation_fingerprint,
    )

    context.request = STTRequest(
        audio_data=b"test-audio",
        audio_format="wav",
        language="en",
    )

    return CustomerOperationOwnership(
        operation_id=uuid4(),
        execution_id=uuid4(),
        identity=context.identity,
        fingerprint=build_operation_fingerprint(
            idempotency_key="voice-operation-test-12345",
            request=context.request,
        ),
    )


def test_owned_transcription_checks_both_boundaries(
    context,
    monkeypatch,
):

    from app.services import customer_operation_service

    ownership = prepare_voice_ownership(context)

    fence = Mock()

    monkeypatch.setattr(
        customer_operation_service,
        "require_operation_ownership",
        fence,
    )

    outcome = context.service.transcribe_authenticated(
        **context.scope,
        token=context.token,
        request=context.request,
        ownership=ownership,
    )

    assert outcome.identity == context.identity
    assert outcome.voice_result == context.result

    assert fence.call_count == 2

    assert fence.call_args_list[0].args[0] is context.first_db
    assert fence.call_args_list[1].args[0] is context.final_db

    for call in fence.call_args_list:

        assert call.kwargs["ownership"] == ownership
        assert call.kwargs["token"] == context.token


def test_owned_transcription_rejects_changed_audio(
    context,
):

    from app.services.customer_operation_service import (
        CustomerOperationOwnershipError,
    )

    ownership = prepare_voice_ownership(context)

    context.request = context.request.model_copy(
        update={"audio_data": b"changed-audio"}
    )

    with pytest.raises(CustomerOperationOwnershipError):

        context.service.transcribe_authenticated(
            **context.scope,
            token=context.token,
            request=context.request,
            ownership=ownership,
        )

    context.internal.transcribe.assert_not_called()


@pytest.mark.parametrize("failure_checkpoint", [0, 1])
def test_owned_transcription_rejects_lost_ownership(
    context,
    monkeypatch,
    failure_checkpoint,
):

    from app.services import customer_operation_service

    ownership = prepare_voice_ownership(context)

    error = (
        customer_operation_service.CustomerOperationOwnershipError
    )

    effects = [None, None]
    effects[failure_checkpoint] = error()

    fence = Mock(side_effect=effects)

    monkeypatch.setattr(
        customer_operation_service,
        "require_operation_ownership",
        fence,
    )

    with pytest.raises(error):

        context.service.transcribe_authenticated(
            **context.scope,
            token=context.token,
            request=context.request,
            ownership=ownership,
        )

    assert fence.call_count == failure_checkpoint + 1

@pytest.fixture
def deferred_customer(context, monkeypatch):

    from dataclasses import replace

    from app.services import customer_operation_service

    from app.services.customer_operation_fingerprint import (
        build_operation_fingerprint,
    )

    ownership = prepare_voice_ownership(context)

    context.request = context.request.model_copy(
        update={"language": None}
    )

    ownership = replace(
        ownership,
        fingerprint=build_operation_fingerprint(
            idempotency_key="deferred-customer-test-12345",
            request=context.request,
        ),
    )

    state = replace(
        context.state,
        preferred_language=None,
        language_source=None,
        language_updated_at=None,
        language_version=0,
    )

    pending = replace(
        context.result,
        language_state=state,
        language_decision=LanguagePersistenceDecision(
            action="persist",
            language="en",
        ),
        automatic_language_pending=True,
    )

    context.pending = pending
    context.ownership = ownership
    context.operations = customer_operation_service

    context.fence = Mock()

    monkeypatch.setattr(
        customer_operation_service,
        "require_operation_ownership",
        context.fence,
    )

    context.validator = Mock()

    monkeypatch.setattr(
        voice,
        "require_pending_automatic_language",
        context.validator,
    )

    def transcribe(**kwargs):

        authorize = kwargs["authorize"]

        authorize(context.first_db)
        authorize(context.final_db)

        return context.pending

    context.internal.transcribe.side_effect = transcribe

    return context


def execute_deferred_customer(context, *, owned=True):

    options = {}

    if owned:
        options["ownership"] = context.ownership

    return context.service.transcribe_authenticated(
        **context.scope,
        token=context.token,
        request=context.request,
        **options,
    )


def test_owned_customer_enables_deferred_language(
    deferred_customer,
):

    context = deferred_customer

    outcome = execute_deferred_customer(context)

    assert outcome.identity == context.identity
    assert outcome.voice_result == context.pending
    assert outcome.voice_result.automatic_language_pending is True

    assert (
        context.internal.transcribe.call_args.kwargs[
            "defer_automatic_language"
        ] is True
    )

    assert context.fence.call_count == 2

    context.validator.assert_called_once_with(
        context.pending
    )


def test_unowned_customer_rejects_pending_language(
    deferred_customer,
):

    context = deferred_customer

    with pytest.raises(
        context.operations.CustomerOperationOwnershipError
    ):

        execute_deferred_customer(
            context,
            owned=False,
        )

    assert (
        "defer_automatic_language"
        not in context.internal.transcribe.call_args.kwargs
    )

    context.validator.assert_not_called()
    context.fence.assert_not_called()


def test_owned_customer_rejects_early_persistence(
    deferred_customer,
):

    from dataclasses import replace

    context = deferred_customer

    context.pending = replace(
        context.pending,
        language_state=replace(
            context.state,
            language_source="automatic",
        ),
        automatic_language_pending=False,
    )

    with pytest.raises(
        context.operations.CustomerOperationOwnershipError
    ):

        execute_deferred_customer(context)

    context.validator.assert_not_called()


@pytest.mark.parametrize("value", [None, 1, "true"])
def test_owned_customer_rejects_invalid_pending_flag(
    deferred_customer,
    value,
):

    from dataclasses import replace

    from app.services.customer_credentials import (
        CustomerAuthenticationError,
    )

    context = deferred_customer

    context.pending = replace(
        context.pending,
        automatic_language_pending=value,
    )

    with pytest.raises(CustomerAuthenticationError):

        execute_deferred_customer(context)

    context.validator.assert_not_called()


def test_owned_customer_rejects_invalid_pending_result(
    deferred_customer,
):

    from app.services.conversation_language_service import (
        ConversationLanguageValidationError,
    )

    context = deferred_customer

    context.validator.side_effect = (
        ConversationLanguageValidationError(
            "Invalid pending language"
        )
    )

    with pytest.raises(ConversationLanguageValidationError):

        execute_deferred_customer(context)


def test_owned_customer_preserves_existing_language(
    deferred_customer,
):

    context = deferred_customer

    context.pending = context.result

    outcome = execute_deferred_customer(context)

    assert outcome.voice_result == context.result

    assert (
        outcome.voice_result.automatic_language_pending
        is False
    )

    context.validator.assert_not_called()


def test_unowned_customer_preserves_legacy_behavior(
    deferred_customer,
):

    context = deferred_customer

    context.pending = context.result

    outcome = execute_deferred_customer(
        context,
        owned=False,
    )

    assert outcome.voice_result == context.result

    assert (
        "defer_automatic_language"
        not in context.internal.transcribe.call_args.kwargs
    )

    context.fence.assert_not_called()
    context.validator.assert_not_called()
