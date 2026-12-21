import io
import wave

from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from app.main import app

from app.api import customer_voice as api

from app.services.customer_credentials import (
    CustomerAuthenticationError,
    generate_customer_credential,
)

from app.services.customer_voice_rate_limit import (
    CustomerRateLimitError,
)

from app.services.customer_voice_capacity import (
    CustomerVoiceCapacity,
)

from app.services.customer_idempotent_voice import (
    IdempotentCustomerVoiceOutcome,
)


@pytest.fixture
def context(monkeypatch):

    configuration = SimpleNamespace(
        customer_voice_api_enabled=True,
        voice_enabled=True,
        voice_stt_enabled=True,
        voice_stt_provider="multilingual",
        voice_max_audio_bytes=1024 * 1024,
        customer_voice_upload_timeout_seconds=2,
    )

    monkeypatch.setattr(
        api,
        "settings",
        configuration,
    )

    capacity = CustomerVoiceCapacity()

    monkeypatch.setattr(
        api,
        "customer_voice_capacity",
        capacity,
    )

    admission_capacity = CustomerVoiceCapacity(limit=2)

    monkeypatch.setattr(
        api,
        "customer_voice_admission_capacity",
        admission_capacity,
    )

    scope = {
        "organization_id": uuid4(),
        "employee_id": uuid4(),
        "conversation_id": uuid4(),
    }

    url = (
        f"/api/organizations/{scope['organization_id']}"
        f"/ai-employees/{scope['employee_id']}"
        f"/conversations/{scope['conversation_id']}"
        "/customer-voice"
    )

    token = generate_customer_credential().raw_token

    headers = {
        "Authorization": f"Bearer {token}",
        "Idempotency-Key": "operation_123456789",
        "Content-Type": "audio/wav",
        "X-Voice-Language": "en",
    }

    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as audio:

        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x01\x00" * 16000)

    events = []

    def admit(**kwargs):

        events.append("admission")

    def process(**kwargs):

        events.append("execution")

        return IdempotentCustomerVoiceOutcome(
            operation_id=uuid4(),
            status="processing",
        )

    admission = Mock(side_effect=admit)

    service = Mock()
    service.process.side_effect = process

    factory = Mock(return_value=service)

    monkeypatch.setattr(
        api,
        "admit_authenticated_customer_voice",
        admission,
    )

    monkeypatch.setattr(
        api,
        "create_idempotent_customer_voice_service",
        factory,
    )

    return SimpleNamespace(
        client=TestClient(app),
        url=url,
        scope=scope,
        token=token,
        headers=headers,
        audio=buffer.getvalue(),
        configuration=configuration,
        capacity=capacity,
        admission_capacity=admission_capacity,
        admission=admission,
        service=service,
        factory=factory,
        events=events,
    )


def post(context, **kwargs):

    return context.client.post(
        context.url,
        headers=kwargs.pop(
            "headers",
            context.headers,
        ),
        content=kwargs.pop(
            "content",
            context.audio,
        ),
        **kwargs,
    )


def test_successful_request_order(context):

    response = post(context)

    assert response.status_code == 202

    assert context.events == [
        "admission",
        "execution",
    ]

    context.admission.assert_called_once_with(
        **context.scope,
        token=context.token,
    )

    arguments = context.service.process.call_args.kwargs

    assert arguments["token"] == context.token
    assert arguments["idempotency_key"] == "operation_123456789"

    for key, value in context.scope.items():

        assert arguments[key] == value

    request = arguments["request"]

    assert request.audio_data == context.audio
    assert request.language == "en"
    assert request.include_timestamps is False
    assert request.conversation_language is None

    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    "flag",
    [
        "customer_voice_api_enabled",
        "voice_enabled",
        "voice_stt_enabled",
    ],
)
def test_disabled_features(context, flag):

    setattr(context.configuration, flag, False)

    response = post(context)

    assert response.status_code == 503

    context.admission.assert_not_called()
    context.factory.assert_not_called()


def test_wrong_provider_rejected(context):

    context.configuration.voice_stt_provider = "faster_whisper"

    assert post(context).status_code == 503

    context.admission.assert_not_called()


def test_missing_authorization(context):

    headers = dict(context.headers)
    del headers["Authorization"]

    response = post(context, headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"

    context.admission.assert_not_called()
    context.factory.assert_not_called()


def test_invalid_token(context):

    headers = dict(context.headers)
    headers["Authorization"] = "Bearer invalid"

    assert post(context, headers=headers).status_code == 401

    context.admission.assert_not_called()


def test_invalid_idempotency_key(context):

    headers = dict(context.headers)
    headers["Idempotency-Key"] = "short"

    assert post(context, headers=headers).status_code == 400

    context.admission.assert_not_called()


def test_invalid_language(context):

    headers = dict(context.headers)
    headers["X-Voice-Language"] = "unsupported"

    assert post(context, headers=headers).status_code == 400

    context.admission.assert_not_called()


def test_unsupported_content_type(context):

    headers = dict(context.headers)
    headers["Content-Type"] = "application/json"

    assert post(context, headers=headers).status_code == 415

    context.admission.assert_not_called()


def test_oversized_upload(context):

    context.configuration.voice_max_audio_bytes = 100

    assert post(context).status_code == 413

    context.admission.assert_not_called()
    context.factory.assert_not_called()


def test_authentication_failure(context):

    context.admission.side_effect = (
        CustomerAuthenticationError()
    )

    assert post(context).status_code == 401

    context.factory.assert_not_called()


def test_rate_limit_rejection(context):

    context.admission.side_effect = (
        CustomerRateLimitError(25)
    )

    response = post(context)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "25"

    context.factory.assert_not_called()


def test_busy_capacity(context, monkeypatch):

    from unittest.mock import AsyncMock

    upload = AsyncMock()

    monkeypatch.setattr(
        api,
        "read_bounded_audio",
        upload,
    )

    with context.capacity.acquire():

        response = post(context)

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert response.headers["cache-control"] == "no-store"

    context.admission.assert_called_once_with(
        **context.scope,
        token=context.token,
    )

    upload.assert_not_called()
    context.factory.assert_not_called()
    context.service.process.assert_not_called()

    assert context.events == ["admission"]


def test_internal_error_sanitized(context):

    context.service.process.side_effect = RuntimeError(
        "private-database-and-model-details"
    )

    response = post(context)

    assert response.status_code == 503
    assert "private-" not in response.text
    assert context.token not in response.text

    assert response.headers["cache-control"] == "no-store"

    with context.capacity.acquire():
        pass


def test_unknown_outcome_rejected(context):

    context.service.process.side_effect = None
    context.service.process.return_value = object()

    assert post(context).status_code == 503


def test_query_parameter_rejected(context):

    response = post(
        context,
        params={"conversation_language": "te"},
    )

    assert response.status_code == 400

    context.admission.assert_not_called()


@pytest.mark.parametrize(
    "language,expected",
    [
        ("en", "en"),
        ("te", "te"),
        ("hi", "hi"),
        ("auto", None),
    ],
)
def test_language_forwarding(context, language, expected):

    headers = dict(context.headers)
    headers["X-Voice-Language"] = language

    assert post(context, headers=headers).status_code == 202

    arguments = context.service.process.call_args.kwargs

    assert arguments["request"].language == expected



@pytest.fixture(autouse=True)
def isolate_pre_auth_limiter(monkeypatch):

    from app.api import customer_voice as voice_api

    from app.services.customer_voice_pre_auth import (
        CustomerVoicePreAuthLimiter,
    )

    monkeypatch.setattr(
        voice_api,
        "customer_voice_pre_auth",
        CustomerVoicePreAuthLimiter(
            client_limit=1000,
            global_limit=1000,
        ),
    )



def test_pre_auth_blocks_database(context, monkeypatch):

    from app.services.customer_voice_pre_auth import (
        CustomerVoicePreAuthLimiter,
    )

    monkeypatch.setattr(
        api,
        "customer_voice_pre_auth",
        CustomerVoicePreAuthLimiter(
            client_limit=1,
            clock=lambda: 0.0,
        ),
    )

    headers = dict(context.headers)
    del headers["Authorization"]

    assert post(context, headers=headers).status_code == 401

    response = post(context)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "60"
    assert response.headers["cache-control"] == "no-store"

    context.admission.assert_not_called()
    context.factory.assert_not_called()


def test_pre_auth_blocks_audio_read(context, monkeypatch):

    from app.services.customer_voice_pre_auth import (
        PreAuthRateLimitError,
    )

    limiter = Mock()
    limiter.admit.side_effect = PreAuthRateLimitError(30)

    reader = Mock()

    monkeypatch.setattr(
        api, "customer_voice_pre_auth", limiter
    )

    monkeypatch.setattr(
        api, "read_bounded_audio", reader
    )

    response = post(context)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "30"

    reader.assert_not_called()
    context.admission.assert_not_called()
    context.factory.assert_not_called()


def test_pre_auth_capacity_rejection(context, monkeypatch):

    from app.services.customer_voice_pre_auth import (
        PreAuthCapacityError,
    )

    limiter = Mock()
    limiter.admit.side_effect = PreAuthCapacityError()

    monkeypatch.setattr(
        api, "customer_voice_pre_auth", limiter
    )

    response = post(context)

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert response.headers["cache-control"] == "no-store"

    context.admission.assert_not_called()
    context.factory.assert_not_called()


def test_forwarded_header_not_trusted_directly(
    context,
    monkeypatch,
):

    from app.services.customer_voice_pre_auth import (
        CustomerVoicePreAuthLimiter,
    )

    monkeypatch.setattr(
        api,
        "customer_voice_pre_auth",
        CustomerVoicePreAuthLimiter(
            client_limit=1,
            clock=lambda: 0.0,
        ),
    )

    headers = dict(context.headers)
    del headers["Authorization"]

    headers["X-Forwarded-For"] = "192.0.2.1"

    assert post(context, headers=headers).status_code == 401

    headers["X-Forwarded-For"] = "192.0.2.2"

    assert post(context, headers=headers).status_code == 429

    context.admission.assert_not_called()


def test_disabled_endpoint_does_not_consume_quota(
    context,
    monkeypatch,
):

    limiter = Mock()

    monkeypatch.setattr(
        api, "customer_voice_pre_auth", limiter
    )

    context.configuration.customer_voice_api_enabled = False

    assert post(context).status_code == 503

    limiter.admit.assert_not_called()
    context.admission.assert_not_called()


def test_pre_auth_internal_error_sanitized(
    context,
    monkeypatch,
):

    limiter = Mock()

    limiter.admit.side_effect = RuntimeError(
        "private-admission-details"
    )

    monkeypatch.setattr(
        api, "customer_voice_pre_auth", limiter
    )

    response = post(context)

    assert response.status_code == 503
    assert "private-" not in response.text
    assert context.token not in response.text

    context.admission.assert_not_called()
    context.factory.assert_not_called()


def test_admission_capacity_exhausted(
    context,
    monkeypatch,
):

    from unittest.mock import AsyncMock

    upload = AsyncMock()

    monkeypatch.setattr(
        api,
        "read_bounded_audio",
        upload,
    )

    with context.admission_capacity.acquire():

        with context.admission_capacity.acquire():

            response = post(context)

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert response.headers["cache-control"] == "no-store"

    context.admission.assert_not_called()
    upload.assert_not_called()
    context.factory.assert_not_called()
    context.service.process.assert_not_called()

    assert context.events == []


def test_invalid_credentials_never_acquire_voice_capacity(
    context,
    monkeypatch,
):

    from unittest.mock import AsyncMock

    voice_capacity = Mock()
    upload = AsyncMock()

    monkeypatch.setattr(
        api,
        "customer_voice_capacity",
        voice_capacity,
    )

    monkeypatch.setattr(
        api,
        "read_bounded_audio",
        upload,
    )

    context.admission.side_effect = (
        CustomerAuthenticationError()
    )

    response = post(context)

    assert response.status_code == 401
    assert response.headers["cache-control"] == "no-store"

    context.admission.assert_called_once()

    voice_capacity.acquire.assert_not_called()
    upload.assert_not_called()
    context.factory.assert_not_called()
    context.service.process.assert_not_called()


def test_rate_limited_request_never_acquires_voice_capacity(
    context,
    monkeypatch,
):

    from unittest.mock import AsyncMock

    voice_capacity = Mock()
    upload = AsyncMock()

    monkeypatch.setattr(
        api,
        "customer_voice_capacity",
        voice_capacity,
    )

    monkeypatch.setattr(
        api,
        "read_bounded_audio",
        upload,
    )

    context.admission.side_effect = CustomerRateLimitError(
        retry_after=25
    )

    response = post(context)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "25"

    voice_capacity.acquire.assert_not_called()
    upload.assert_not_called()
    context.factory.assert_not_called()
    context.service.process.assert_not_called()


def test_admission_capacity_released_before_upload(
    context,
    monkeypatch,
):

    original_upload = api.read_bounded_audio

    async def checked_upload(*args, **kwargs):

        with context.admission_capacity.acquire():

            with context.admission_capacity.acquire():

                context.events.append(
                    "admission_released"
                )

        return await original_upload(*args, **kwargs)

    monkeypatch.setattr(
        api,
        "read_bounded_audio",
        checked_upload,
    )

    response = post(context)

    assert response.status_code == 202

    assert context.events == [
        "admission",
        "admission_released",
        "execution",
    ]


def test_admission_failure_releases_capacity(context):

    context.admission.side_effect = RuntimeError(
        "private-internal-error"
    )

    response = post(context)

    assert response.status_code == 503
    assert "private-internal-error" not in response.text

    with context.admission_capacity.acquire():

        with context.admission_capacity.acquire():

            pass

    with context.capacity.acquire():

        pass

    context.factory.assert_not_called()
    context.service.process.assert_not_called()
