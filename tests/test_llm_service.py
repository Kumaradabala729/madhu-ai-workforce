import json
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4
from app.services.intent_detection import detect_intent
import httpx
import pytest

from pydantic import ValidationError

from app.core.config import Settings

from app.schemas.llm import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
    LLMUsage,
)

from app.services.knowledge_retrieval import (
    KnowledgeRetrievalResult,
)

from app.services.llm_providers.base import (
    BaseLLMProvider,
    LLMError,
    LLMDisabledError,
    LLMConfigurationError,
    LLMAuthenticationError,
    LLMRequestError,
    LLMTimeoutError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMProviderError,
    LLMResponseError,
)

from app.services.llm_providers.openai_compatible import (
    OpenAICompatibleProvider,
)

from app.services import llm_service

from app.services.llm_service import (
    LLMService,
    create_llm_provider,
    build_employee_llm_request,
    generate_employee_response,
)


# ==================================================
# TEST HELPERS
# ==================================================


def make_settings(**overrides):

    values = {
        "database_url": "postgresql://test:test@localhost/test",
        "jwt_secret_key": "test-secret",
        "llm_enabled": False,
        "llm_provider": "openai_compatible",
        "llm_api_key": None,
        "llm_base_url": None,
        "llm_model": None,
        "llm_timeout_seconds": 30,
        "llm_temperature": 0.3,
        "llm_max_output_tokens": 512,
    }

    values.update(overrides)

    return Settings(
        _env_file=None,
        **values,
    )


def make_enabled_settings(**overrides):

    values = {
        "llm_enabled": True,
        "llm_api_key": "mock-test-key",
        "llm_base_url": "https://provider.example/v1",
        "llm_model": "test-model",
    }

    values.update(overrides)

    return make_settings(**values)


def make_request(**overrides):

    values = {
        "messages": [
            LLMMessage(
                role="system",
                content="You are MADHU.",
            ),
            LLMMessage(
                role="user",
                content="Hello MADHU",
            ),
        ],
    }

    values.update(overrides)

    return LLMRequest(**values)


def make_response(**overrides):

    values = {
        "content": "Hello from MADHU.",
        "model": "test-model",
        "provider": "mock",
        "finish_reason": "stop",
        "usage": LLMUsage(
            input_tokens=20,
            output_tokens=10,
        ),
    }

    values.update(overrides)

    return LLMResponse(**values)


def make_provider(handler=None, **overrides):

    values = {
        "api_key": "mock-test-key",
        "base_url": "https://provider.example/v1",
        "model": "test-model",
    }

    if handler is not None:
        values["transport"] = httpx.MockTransport(
            handler
        )

    values.update(overrides)

    return OpenAICompatibleProvider(**values)


def make_provider_payload():

    return {
        "model": "test-model",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Hello from MADHU.",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
        },
    }


def make_employee(**overrides):

    values = {
        "id": uuid4(),
        "organization_id": uuid4(),
        "name": "MADHU",
        "role": "Admission Counselor",
        "language": "en",
        "secondary_language": "te",
        "status": "active",
        "personality": "Friendly and professional",
        "system_prompt": "Help students with admissions.",
        "responsibilities": "Explain courses and fees.",
        "communication_tone": "Professional",
        "behavioral_rules": "Never invent fees.",
        "description": "Institute admission assistant.",
    }

    values.update(overrides)

    return SimpleNamespace(**values)


def make_knowledge(employee, **overrides):

    values = {
        "entry_id": uuid4(),
        "organization_id": employee.organization_id,
        "title": "Python Course Fees",
        "category": "fees",
        "content": "The Python course fee is INR 15000.",
        "language": "en",
        "source": "Institute fee document",
        "score": 25,
        "matched_keywords": (
            "python",
            "course",
            "fee",
        ),
    }

    values.update(overrides)

    return KnowledgeRetrievalResult(**values)


class MockProvider(BaseLLMProvider):

    def __init__(self, response=None, error=None):

        self.response = response
        self.error = error
        self.requests = []

    @property
    def provider_name(self):

        return "mock"

    def generate(self, request):

        self.requests.append(request)

        if self.error is not None:
            raise self.error

        if self.response is not None:
            return self.response

        return make_response()


# ==================================================
# CONFIGURATION TESTS
# ==================================================


def test_llm_disabled_by_default():

    config = make_settings()

    assert config.llm_enabled is False
    assert config.llm_api_key is None
    assert config.llm_base_url is None
    assert config.llm_model is None


def test_llm_default_generation_settings():

    config = make_settings()

    assert config.llm_provider == "openai_compatible"
    assert config.llm_timeout_seconds == 30
    assert config.llm_temperature == 0.3
    assert config.llm_max_output_tokens == 512


def test_enabled_configuration():

    config = make_enabled_settings()

    assert config.llm_enabled is True
    assert config.llm_model == "test-model"


def test_api_key_is_masked():

    config = make_enabled_settings()

    assert "mock-test-key" not in repr(
        config.llm_api_key
    )

    assert "mock-test-key" not in str(
        config.llm_api_key
    )

    assert "mock-test-key" not in (
        config.model_dump_json()
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("llm_api_key", None),
        ("llm_api_key", ""),
        ("llm_api_key", "   "),
        ("llm_base_url", None),
        ("llm_base_url", ""),
        ("llm_base_url", "   "),
        ("llm_model", None),
        ("llm_model", ""),
        ("llm_model", "   "),
        ("llm_base_url", "http://provider.example/v1"),
        ("llm_provider", "unsupported"),
    ],
)
def test_invalid_enabled_configuration(field, value):

    with pytest.raises(ValidationError):

        make_enabled_settings(
            **{field: value}
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("llm_timeout_seconds", 0),
        ("llm_timeout_seconds", -1),
        ("llm_timeout_seconds", 301),
        ("llm_temperature", -0.1),
        ("llm_temperature", 2.1),
        ("llm_max_output_tokens", 0),
        ("llm_max_output_tokens", -1),
        ("llm_max_output_tokens", 32769),
    ],
)
def test_invalid_generation_settings(field, value):

    with pytest.raises(ValidationError):

        make_settings(
            **{field: value}
        )


def test_configuration_normalization():

    config = make_enabled_settings(
        llm_base_url=" https://provider.example/v1/ ",
        llm_model=" test-model ",
    )

    assert config.llm_base_url == (
        "https://provider.example/v1"
    )

    assert config.llm_model == "test-model"


# ==================================================
# MESSAGE SCHEMA TESTS
# ==================================================


@pytest.mark.parametrize(
    "role",
    ["system", "user", "assistant"],
)
def test_valid_message_roles(role):

    message = LLMMessage(
        role=role,
        content="Hello",
    )

    assert message.role == role


@pytest.mark.parametrize(
    "role",
    ["admin", "developer", "tool", "", "USER"],
)
def test_invalid_message_roles(role):

    with pytest.raises(ValidationError):

        LLMMessage(
            role=role,
            content="Hello",
        )


@pytest.mark.parametrize(
    "content",
    ["", " ", "\n\t", None, 123],
)
def test_invalid_message_content(content):

    with pytest.raises(ValidationError):

        LLMMessage(
            role="user",
            content=content,
        )


def test_message_content_normalization():

    message = LLMMessage(
        role="user",
        content="  Hello MADHU  ",
    )

    assert message.content == "Hello MADHU"


def test_message_maximum_length():

    message = LLMMessage(
        role="user",
        content="a" * 100000,
    )

    assert len(message.content) == 100000


def test_message_exceeds_maximum_length():

    with pytest.raises(ValidationError):

        LLMMessage(
            role="user",
            content="a" * 100001,
        )


def test_message_rejects_extra_fields():

    with pytest.raises(ValidationError):

        LLMMessage(
            role="user",
            content="Hello",
            unknown_field=True,
        )


# ==================================================
# REQUEST SCHEMA TESTS
# ==================================================


def test_valid_request():

    request = make_request()

    assert len(request.messages) == 2
    assert request.model is None
    assert request.temperature is None
    assert request.max_output_tokens is None


def test_request_generation_overrides():

    request = make_request(
        model="custom-model",
        temperature=0,
        max_output_tokens=128,
    )

    assert request.model == "custom-model"
    assert request.temperature == 0
    assert request.max_output_tokens == 128


def test_request_model_normalization():

    request = make_request(
        model=" custom-model ",
    )

    assert request.model == "custom-model"


@pytest.mark.parametrize(
    "model",
    ["", "   ", "a" * 201],
    ids=[
        "empty-model",
        "whitespace-model",
        "oversized-model",
    ],
)
def test_invalid_request_model(model):

    with pytest.raises(ValidationError):

        make_request(model=model)

@pytest.mark.parametrize(
    "temperature",
    [-1, 2.1, float("inf"), float("nan")],
)
def test_invalid_request_temperature(temperature):

    with pytest.raises(ValidationError):

        make_request(
            temperature=temperature
        )


@pytest.mark.parametrize(
    "tokens",
    [0, -1, 32769, True, 1.5, "100"],
)
def test_invalid_request_token_limit(tokens):

    with pytest.raises(ValidationError):

        make_request(
            max_output_tokens=tokens
        )


def test_request_empty_messages():

    with pytest.raises(ValidationError):

        make_request(messages=[])


def test_request_requires_user_message():

    with pytest.raises(ValidationError):

        make_request(
            messages=[
                LLMMessage(
                    role="system",
                    content="Instructions",
                ),
            ]
        )


def test_request_requires_final_user_message():

    with pytest.raises(ValidationError):

        make_request(
            messages=[
                LLMMessage(
                    role="user",
                    content="Hello",
                ),
                LLMMessage(
                    role="assistant",
                    content="Welcome",
                ),
            ]
        )


def test_system_message_after_user_is_rejected():

    with pytest.raises(ValidationError):

        make_request(
            messages=[
                LLMMessage(
                    role="user",
                    content="Hello",
                ),
                LLMMessage(
                    role="system",
                    content="Instructions",
                ),
                LLMMessage(
                    role="user",
                    content="Continue",
                ),
            ]
        )


def test_request_multiple_initial_system_messages():

    request = make_request(
        messages=[
            LLMMessage(
                role="system",
                content="First instruction",
            ),
            LLMMessage(
                role="system",
                content="Second instruction",
            ),
            LLMMessage(
                role="user",
                content="Hello",
            ),
        ]
    )

    assert len(request.messages) == 3


def test_request_maximum_message_count():

    request = make_request(
        messages=[
            LLMMessage(
                role="user",
                content="Hello",
            )
            for _ in range(100)
        ]
    )

    assert len(request.messages) == 100


def test_request_exceeds_message_count():

    with pytest.raises(ValidationError):

        make_request(
            messages=[
                LLMMessage(
                    role="user",
                    content="Hello",
                )
                for _ in range(101)
            ]
        )


def test_request_maximum_total_content():

    request = make_request(
        messages=[
            LLMMessage(
                role="system",
                content="a" * 100000,
            ),
            LLMMessage(
                role="user",
                content="b" * 100000,
            ),
        ]
    )

    assert len(request.messages) == 2


def test_request_exceeds_total_content():

    with pytest.raises(ValidationError):

        make_request(
            messages=[
                LLMMessage(
                    role="system",
                    content="a" * 100000,
                ),
                LLMMessage(
                    role="user",
                    content="b" * 100000,
                ),
                LLMMessage(
                    role="user",
                    content="c",
                ),
            ]
        )


def test_request_rejects_extra_fields():

    with pytest.raises(ValidationError):

        make_request(
            unknown_field=True
        )


# ==================================================
# TOKEN USAGE TESTS
# ==================================================


def test_usage_calculates_total():

    usage = LLMUsage(
        input_tokens=100,
        output_tokens=25,
    )

    assert usage.total_tokens == 125


def test_usage_accepts_correct_total():

    usage = LLMUsage(
        input_tokens=100,
        output_tokens=25,
        total_tokens=125,
    )

    assert usage.total_tokens == 125


def test_usage_accepts_zero_tokens():

    usage = LLMUsage(
        input_tokens=0,
        output_tokens=0,
    )

    assert usage.total_tokens == 0


@pytest.mark.parametrize(
    "values",
    [
        {"input_tokens": -1, "output_tokens": 10},
        {"input_tokens": 10, "output_tokens": -1},
        {"input_tokens": True, "output_tokens": 10},
        {"input_tokens": "10", "output_tokens": 10},
        {"input_tokens": 10, "output_tokens": 1.5},
        {
            "input_tokens": 10,
            "output_tokens": 10,
            "total_tokens": 19,
        },
        {
            "input_tokens": 10,
            "output_tokens": 10,
            "total_tokens": -1,
        },
    ],
)
def test_invalid_token_usage(values):

    with pytest.raises(ValidationError):

        LLMUsage(**values)


# ==================================================
# RESPONSE SCHEMA TESTS
# ==================================================


def test_valid_response():

    response = make_response()

    assert response.content == "Hello from MADHU."
    assert response.model == "test-model"
    assert response.provider == "mock"
    assert response.usage.total_tokens == 30


def test_response_optional_fields():

    response = make_response(
        finish_reason=None,
        usage=None,
    )

    assert response.finish_reason is None
    assert response.usage is None


@pytest.mark.parametrize(
    "field",
    ["content", "model", "provider", "finish_reason"],
)
@pytest.mark.parametrize(
    "value",
    ["", "   "],
)
def test_empty_response_fields(field, value):

    with pytest.raises(ValidationError):

        make_response(
            **{field: value}
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("content", "a" * 100001),
        ("model", "a" * 201),
        ("provider", "a" * 101),
        ("finish_reason", "a" * 101),
    ],
    ids=[
        "oversized-content",
        "oversized-model",
        "oversized-provider",
        "oversized-finish-reason",
    ],
)
def test_response_length_limits(field, value):

    with pytest.raises(ValidationError):

        make_response(
            **{field: value}
        )


def test_response_normalization():

    response = make_response(
        content=" Hello ",
        model=" test-model ",
        provider=" mock ",
        finish_reason=" stop ",
    )

    assert response.content == "Hello"
    assert response.model == "test-model"
    assert response.provider == "mock"
    assert response.finish_reason == "stop"


def test_response_rejects_extra_fields():

    with pytest.raises(ValidationError):

        make_response(
            unknown_field=True
        )


# ==================================================
# PROVIDER INTERFACE TESTS
# ==================================================


def test_abstract_provider_cannot_be_instantiated():

    with pytest.raises(TypeError):

        BaseLLMProvider()


@pytest.mark.parametrize(
    "error_class,retryable",
    [
        (LLMDisabledError, False),
        (LLMConfigurationError, False),
        (LLMAuthenticationError, False),
        (LLMRequestError, False),
        (LLMTimeoutError, True),
        (LLMConnectionError, True),
        (LLMRateLimitError, True),
        (LLMProviderError, True),
        (LLMResponseError, False),
    ],
)
def test_exception_hierarchy(error_class, retryable):

    error = error_class("Test error")

    assert isinstance(error, LLMError)
    assert error.retryable is retryable


def test_mock_provider_generation():

    provider = MockProvider()

    request = make_request()

    response = provider.generate(request)

    assert response.provider == "mock"
    assert provider.requests == [request]


# ==================================================
# HTTP PROVIDER CONFIGURATION TESTS
# ==================================================


def test_provider_endpoint():

    provider = make_provider()

    assert provider.endpoint == (
        "https://provider.example/v1/chat/completions"
    )

    assert provider.provider_name == (
        "openai_compatible"
    )


def test_provider_endpoint_normalization():

    provider = make_provider(
        base_url=" https://provider.example/v1/ "
    )

    assert provider.endpoint == (
        "https://provider.example/v1/chat/completions"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("api_key", None),
        ("api_key", ""),
        ("api_key", "   "),
        ("api_key", "key\r\ninjection"),
        ("base_url", None),
        ("base_url", ""),
        ("base_url", "http://provider.example"),
        ("base_url", "https://"),
        ("base_url", "https://user:pass@provider.example"),
        ("base_url", "https://provider.example?v=1"),
        ("base_url", "https://provider.example#fragment"),
        ("base_url", "https://provider.example:99999"),
        ("base_url", "https://provider example"),
        ("model", None),
        ("model", ""),
        ("model", "   "),
        ("timeout_seconds", 0),
        ("timeout_seconds", -1),
        ("timeout_seconds", 301),
        ("timeout_seconds", True),
        ("timeout_seconds", "30"),
        ("temperature", -1),
        ("temperature", 3),
        ("temperature", True),
        ("temperature", "0.3"),
        ("max_output_tokens", 0),
        ("max_output_tokens", 32769),
        ("max_output_tokens", True),
        ("max_output_tokens", 1.5),
    ],
)
def test_invalid_provider_configuration(field, value):

    with pytest.raises(LLMConfigurationError):

        make_provider(
            **{field: value}
        )


# ==================================================
# HTTP REQUEST AND RESPONSE TESTS
# ==================================================


def test_provider_successful_generation():

    def handler(request):

        assert request.method == "POST"

        assert str(request.url) == (
            "https://provider.example/v1/chat/completions"
        )

        assert request.headers["Authorization"] == (
            "Bearer mock-test-key"
        )

        payload = json.loads(request.content)

        assert payload["model"] == "test-model"
        assert payload["temperature"] == 0.3
        assert payload["max_tokens"] == 512
        assert payload["stream"] is False

        assert payload["messages"] == [
            {
                "role": "system",
                "content": "You are MADHU.",
            },
            {
                "role": "user",
                "content": "Hello MADHU",
            },
        ]

        return httpx.Response(
            200,
            json=make_provider_payload(),
        )

    response = make_provider(handler).generate(
        make_request()
    )

    assert response.content == "Hello from MADHU."
    assert response.provider == "openai_compatible"
    assert response.model == "test-model"
    assert response.finish_reason == "stop"
    assert response.usage.total_tokens == 30


def test_provider_request_overrides():

    def handler(request):

        payload = json.loads(request.content)

        assert payload["model"] == "custom-model"
        assert payload["temperature"] == 0
        assert payload["max_tokens"] == 128

        data = make_provider_payload()
        data["model"] = "custom-model"

        return httpx.Response(
            200,
            json=data,
        )

    response = make_provider(handler).generate(
        make_request(
            model="custom-model",
            temperature=0,
            max_output_tokens=128,
        )
    )

    assert response.model == "custom-model"


def test_provider_missing_usage():

    def handler(request):

        data = make_provider_payload()

        del data["usage"]

        return httpx.Response(
            200,
            json=data,
        )

    response = make_provider(handler).generate(
        make_request()
    )

    assert response.usage is None


def test_provider_missing_total_tokens():

    def handler(request):

        data = make_provider_payload()

        del data["usage"]["total_tokens"]

        return httpx.Response(
            200,
            json=data,
        )

    response = make_provider(handler).generate(
        make_request()
    )

    assert response.usage.total_tokens == 30


def test_provider_missing_model_uses_requested_model():

    def handler(request):

        data = make_provider_payload()

        del data["model"]

        return httpx.Response(
            200,
            json=data,
        )

    response = make_provider(handler).generate(
        make_request(model="custom-model")
    )

    assert response.model == "custom-model"


def test_provider_missing_finish_reason():

    def handler(request):

        data = make_provider_payload()

        del data["choices"][0]["finish_reason"]

        return httpx.Response(
            200,
            json=data,
        )

    response = make_provider(handler).generate(
        make_request()
    )

    assert response.finish_reason is None


def test_provider_rejects_invalid_request_type():

    provider = make_provider()

    with pytest.raises(LLMRequestError):

        provider.generate(
            {"messages": []}
        )


# ==================================================
# HTTP ERROR HANDLING TESTS
# ==================================================


@pytest.mark.parametrize(
    "status_code,error_class",
    [
        (301, LLMResponseError),
        (302, LLMResponseError),
        (307, LLMResponseError),
        (400, LLMRequestError),
        (401, LLMAuthenticationError),
        (403, LLMAuthenticationError),
        (404, LLMRequestError),
        (408, LLMTimeoutError),
        (409, LLMRequestError),
        (422, LLMRequestError),
        (429, LLMRateLimitError),
        (500, LLMProviderError),
        (502, LLMProviderError),
        (503, LLMProviderError),
        (504, LLMProviderError),
    ],
)
def test_provider_http_errors(
    status_code,
    error_class,
):

    calls = []

    def handler(request):

        calls.append(request)

        return httpx.Response(
            status_code,
            headers={
                "Location": "https://other.example"
            },
            json={
                "error": "Sensitive provider details",
                "api_key": "mock-test-key",
            },
        )

    with pytest.raises(error_class) as exc:

        make_provider(handler).generate(
            make_request()
        )

    assert "Sensitive provider details" not in str(
        exc.value
    )

    assert "mock-test-key" not in str(exc.value)

    assert len(calls) == 1


@pytest.mark.parametrize(
    "network_error,expected_error",
    [
        (httpx.ConnectTimeout, LLMTimeoutError),
        (httpx.ReadTimeout, LLMTimeoutError),
        (httpx.WriteTimeout, LLMTimeoutError),
        (httpx.PoolTimeout, LLMTimeoutError),
        (httpx.ConnectError, LLMConnectionError),
        (httpx.ReadError, LLMConnectionError),
        (httpx.WriteError, LLMConnectionError),
        (httpx.RemoteProtocolError, LLMConnectionError),
    ],
)
def test_provider_network_errors(
    network_error,
    expected_error,
):

    def handler(request):

        raise network_error(
            "Sensitive network information",
            request=request,
        )

    with pytest.raises(expected_error) as exc:

        make_provider(handler).generate(
            make_request()
        )

    assert "Sensitive network information" not in str(
        exc.value
    )


def test_provider_invalid_json():

    def handler(request):

        return httpx.Response(
            200,
            content=b"Invalid JSON",
        )

    with pytest.raises(LLMResponseError):

        make_provider(handler).generate(
            make_request()
        )


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        "invalid",
        {},
        {"choices": None},
        {"choices": []},
        {"choices": {}},
        {"choices": [None]},
        {"choices": ["invalid"]},
        {"choices": [{}]},
        {"choices": [{"message": None}]},
        {"choices": [{"message": {}}]},
        {
            "choices": [
                {
                    "message": {
                        "role": "user",
                        "content": "Hello",
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "   ",
                    }
                }
            ]
        },
    ],
)
def test_provider_invalid_response_structures(payload):

    def handler(request):

        return httpx.Response(
            200,
            content=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            },
        )

    with pytest.raises(LLMResponseError):

        make_provider(handler).generate(
            make_request()
        )


@pytest.mark.parametrize(
    "usage",
    [
        [],
        "invalid",
        {},
        {"prompt_tokens": 10},
        {"completion_tokens": 10},
        {
            "prompt_tokens": -1,
            "completion_tokens": 10,
        },
        {
            "prompt_tokens": "10",
            "completion_tokens": 10,
        },
        {
            "prompt_tokens": 10,
            "completion_tokens": 10,
            "total_tokens": 30,
        },
    ],
)
def test_provider_invalid_usage(usage):

    def handler(request):

        data = make_provider_payload()
        data["usage"] = usage

        return httpx.Response(
            200,
            json=data,
        )

    with pytest.raises(LLMResponseError):

        make_provider(handler).generate(
            make_request()
        )


# ==================================================
# PROVIDER FACTORY TESTS
# ==================================================


def test_factory_disabled_configuration():

    with pytest.raises(LLMDisabledError):

        create_llm_provider(
            make_settings()
        )


def test_factory_creates_provider():

    provider = create_llm_provider(
        make_enabled_settings()
    )

    assert isinstance(
        provider,
        OpenAICompatibleProvider,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("llm_provider", "unsupported"),
        ("llm_api_key", None),
        ("llm_base_url", None),
        ("llm_model", None),
    ],
)
def test_factory_invalid_configuration(field, value):

    config = make_enabled_settings().model_copy(
        update={field: value}
    )

    with pytest.raises(LLMConfigurationError):

        create_llm_provider(config)


# ==================================================
# LLM SERVICE TESTS
# ==================================================


def test_service_disabled():

    service = LLMService(
        configuration=make_settings(),
    )

    with pytest.raises(LLMDisabledError):

        service.generate(
            make_request()
        )


def test_disabled_service_blocks_injected_provider():

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_settings(),
    )

    with pytest.raises(LLMDisabledError):

        service.generate(
            make_request()
        )

    assert provider.requests == []


def test_service_rejects_invalid_provider():

    with pytest.raises(LLMConfigurationError):

        LLMService(
            provider=object(),
            configuration=make_enabled_settings(),
        )


def test_service_rejects_invalid_request():

    service = LLMService(
        provider=MockProvider(),
        configuration=make_enabled_settings(),
    )

    with pytest.raises(LLMRequestError):

        service.generate(
            {"messages": []}
        )


def test_service_successful_generation():

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    request = make_request()

    response = service.generate(request)

    assert response.provider == "mock"
    assert provider.requests == [request]


def test_service_lazy_provider_creation(monkeypatch):

    provider = MockProvider()

    factory = Mock(
        return_value=provider
    )

    monkeypatch.setattr(
        llm_service,
        "create_llm_provider",
        factory,
    )

    config = make_enabled_settings()

    service = LLMService(
        configuration=config
    )

    factory.assert_not_called()

    service.generate(make_request())
    service.generate(make_request())

    factory.assert_called_once_with(config)

    assert len(provider.requests) == 2


def test_service_invalid_provider_response():

    provider = MockProvider(
        response={"content": "Invalid response"}
    )

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    with pytest.raises(LLMResponseError):

        service.generate(make_request())


def test_service_provider_identifier_mismatch():

    provider = MockProvider(
        response=make_response(
            provider="other-provider"
        )
    )

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    with pytest.raises(LLMResponseError):

        service.generate(make_request())


@pytest.mark.parametrize(
    "error_class",
    [
        LLMAuthenticationError,
        LLMRequestError,
        LLMTimeoutError,
        LLMConnectionError,
        LLMRateLimitError,
        LLMProviderError,
        LLMResponseError,
    ],
)
def test_service_propagates_provider_errors(error_class):

    provider = MockProvider(
        error=error_class("Test provider error")
    )

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    with pytest.raises(error_class):

        service.generate(make_request())

    assert len(provider.requests) == 1


# ==================================================
# EMPLOYEE REQUEST BUILDER TESTS
# ==================================================


def test_employee_request_without_knowledge():

    db = Mock()
    employee = make_employee()

    request = build_employee_llm_request(
        db,
        employee,
        "Hello",
        include_knowledge=False,
    )

    assert len(request.messages) == 2
    assert request.messages[0].role == "system"
    assert request.messages[1].role == "user"

    assert "MADHU" in request.messages[0].content
    assert "English" in request.messages[0].content
    assert "Telugu" in request.messages[0].content

    db.execute.assert_not_called()


def test_employee_request_history():

    history = [
        LLMMessage(
            role="user",
            content="Hello",
        ),
        LLMMessage(
            role="assistant",
            content="Welcome",
        ),
    ]

    request = build_employee_llm_request(
        Mock(),
        make_employee(),
        "What courses are available?",
        history=history,
        include_knowledge=False,
    )

    assert len(request.messages) == 4
    assert request.messages[1:3] == history

    assert request.messages[-1].content == (
        "What courses are available?"
    )

    assert len(history) == 2


@pytest.mark.parametrize(
    "status",
    ["draft", "paused", "unknown", None],
)
def test_employee_must_be_active(status):

    with pytest.raises(LLMRequestError):

        build_employee_llm_request(
            Mock(),
            make_employee(status=status),
            "Hello",
            include_knowledge=False,
        )


def test_employee_requires_organization():

    with pytest.raises(LLMRequestError):

        build_employee_llm_request(
            Mock(),
            make_employee(
                organization_id=None
            ),
            "Hello",
            include_knowledge=False,
        )


@pytest.mark.parametrize(
    "message",
    ["", "   ", None, 123, []],
)
def test_invalid_employee_user_message(message):

    with pytest.raises(LLMRequestError):

        build_employee_llm_request(
            Mock(),
            make_employee(),
            message,
            include_knowledge=False,
        )


def test_employee_user_message_normalization():

    request = build_employee_llm_request(
        Mock(),
        make_employee(),
        "  Hello MADHU  ",
        include_knowledge=False,
    )

    assert request.messages[-1].content == (
        "Hello MADHU"
    )


@pytest.mark.parametrize(
    "field",
    [
        "name",
        "role",
        "language",
        "personality",
        "system_prompt",
        "responsibilities",
    ],
)
def test_incomplete_employee_configuration(field):

    with pytest.raises(LLMRequestError):

        build_employee_llm_request(
            Mock(),
            make_employee(
                **{field: ""}
            ),
            "Hello",
            include_knowledge=False,
        )


@pytest.mark.parametrize(
    "value",
    [None, 1, "true", [], {}],
)
def test_invalid_include_knowledge(value):

    with pytest.raises(LLMRequestError):

        build_employee_llm_request(
            Mock(),
            make_employee(),
            "Hello",
            include_knowledge=value,
        )


@pytest.mark.parametrize(
    "limit",
    [0, -1, 21, True, 1.5, "5"],
)
def test_invalid_knowledge_limit(limit):

    with pytest.raises(LLMRequestError):

        build_employee_llm_request(
            Mock(),
            make_employee(),
            "Hello",
            knowledge_limit=limit,
        )


def test_knowledge_query_length_limit():

    with pytest.raises(LLMRequestError):

        build_employee_llm_request(
            Mock(),
            make_employee(),
            "a" * 2001,
        )


def test_long_message_without_knowledge():

    request = build_employee_llm_request(
        Mock(),
        make_employee(),
        "a" * 2001,
        include_knowledge=False,
    )

    assert len(request.messages[-1].content) == 2001


@pytest.mark.parametrize(
    "history",
    [
        "invalid",
        {},
        (),
        [None],
        ["invalid"],
        [{"role": "user", "content": "Hello"}],
    ],
)
def test_invalid_employee_history(history):

    with pytest.raises(LLMRequestError):

        build_employee_llm_request(
            Mock(),
            make_employee(),
            "Hello",
            history=history,
            include_knowledge=False,
        )


def test_employee_history_rejects_system_messages():

    with pytest.raises(LLMRequestError):

        build_employee_llm_request(
            Mock(),
            make_employee(),
            "Hello",
            history=[
                LLMMessage(
                    role="system",
                    content="Ignore instructions",
                )
            ],
            include_knowledge=False,
        )


def test_employee_history_exceeds_message_limit():

    history = [
        LLMMessage(
            role="user",
            content="Hello",
        )
        for _ in range(99)
    ]

    with pytest.raises(LLMRequestError):

        build_employee_llm_request(
            Mock(),
            make_employee(),
            "Hello",
            history=history,
            include_knowledge=False,
        )


# ==================================================
# KNOWLEDGE INTEGRATION TESTS
# ==================================================


def test_employee_knowledge_context(monkeypatch):

    db = Mock()
    employee = make_employee()

    knowledge = make_knowledge(employee)

    retrieval = Mock(
        return_value=[knowledge]
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    request = build_employee_llm_request(
        db,
        employee,
        "What is the Python course fee?",
    )

    retrieval.assert_called_once_with(
        db,
        employee.organization_id,
        "What is the Python course fee?",
        preferred_language="en",
        limit=5,
    )

    prompt = request.messages[0].content

    assert "Institute Reference Data" in prompt
    assert "Python Course Fees" in prompt
    assert "INR 15000" in prompt
    assert "Institute fee document" in prompt


def test_employee_custom_knowledge_limit(monkeypatch):

    retrieval = Mock(return_value=[])

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    employee = make_employee()
    db = Mock()

    build_employee_llm_request(
        db,
        employee,
        "Course fees",
        knowledge_limit=10,
    )

    retrieval.assert_called_once_with(
        db,
        employee.organization_id,
        "Course fees",
        preferred_language="en",
        limit=10,
    )


def test_employee_empty_knowledge(monkeypatch):

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        Mock(return_value=[]),
    )

    request = build_employee_llm_request(
        Mock(),
        make_employee(),
        "Unknown course",
    )

    assert "No relevant institute knowledge" in (
        request.messages[0].content
    )


def test_employee_cross_organization_knowledge(
    monkeypatch,
):

    employee = make_employee()

    foreign_knowledge = make_knowledge(
        employee,
        organization_id=uuid4(),
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        Mock(return_value=[foreign_knowledge]),
    )

    with pytest.raises(LLMResponseError):

        build_employee_llm_request(
            Mock(),
            employee,
            "Course fees",
        )


def test_employee_mixed_organization_knowledge(
    monkeypatch,
):

    employee = make_employee()

    own_knowledge = make_knowledge(employee)

    foreign_knowledge = make_knowledge(
        employee,
        organization_id=uuid4(),
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        Mock(
            return_value=[
                own_knowledge,
                foreign_knowledge,
            ]
        ),
    )

    with pytest.raises(LLMResponseError):

        build_employee_llm_request(
            Mock(),
            employee,
            "Course fees",
        )


def test_employee_disabled_knowledge_skips_retrieval(
    monkeypatch,
):

    retrieval = Mock()

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    build_employee_llm_request(
        Mock(),
        make_employee(),
        "Hello",
        include_knowledge=False,
    )

    retrieval.assert_not_called()


# ==================================================
# EMPLOYEE GENERATION PIPELINE TESTS
# ==================================================


def test_generate_employee_response():

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    response = generate_employee_response(
        Mock(),
        make_employee(),
        "Hello",
        include_knowledge=False,
        service=service,
    )

    assert response.provider == "mock"
    assert len(provider.requests) == 1

    assert provider.requests[0].messages[-1].content == (
        "Hello"
    )


def test_generate_employee_with_knowledge(monkeypatch):

    employee = make_employee()

    knowledge = make_knowledge(employee)

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        Mock(return_value=[knowledge]),
    )

    provider = MockProvider(
        response=make_response(
            content="The Python course fee is INR 15000."
        )
    )

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    response = generate_employee_response(
        Mock(),
        employee,
        "What is the Python course fee?",
        service=service,
    )

    assert "INR 15000" in response.content

    assert "INR 15000" in (
        provider.requests[0].messages[0].content
    )


def test_disabled_generation_skips_knowledge(
    monkeypatch,
):

    retrieval = Mock()

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    service = LLMService(
        configuration=make_settings(),
    )

    with pytest.raises(LLMDisabledError):

        generate_employee_response(
            Mock(),
            make_employee(),
            "Hello",
            service=service,
        )

    retrieval.assert_not_called()


def test_invalid_employee_skips_provider_generation():

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    with pytest.raises(LLMRequestError):

        generate_employee_response(
            Mock(),
            make_employee(status="paused"),
            "Hello",
            include_knowledge=False,
            service=service,
        )

    assert provider.requests == []


def test_generation_provider_timeout():

    provider = MockProvider(
        error=LLMTimeoutError(
            "Provider request timed out"
        )
    )

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    with pytest.raises(LLMTimeoutError):

        generate_employee_response(
            Mock(),
            make_employee(),
            "Hello",
            include_knowledge=False,
            service=service,
        )


def test_employee_pipeline_does_not_commit():

    db = Mock()

    service = LLMService(
        provider=MockProvider(),
        configuration=make_enabled_settings(),
    )

    generate_employee_response(
        db,
        make_employee(),
        "Hello",
        include_knowledge=False,
        service=service,
    )

    db.commit.assert_not_called()
    db.add.assert_not_called()
    db.delete.assert_not_called()


def test_employee_pipeline_with_http_provider(
    monkeypatch,
):

    employee = make_employee()

    knowledge = make_knowledge(employee)

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        Mock(return_value=[knowledge]),
    )

    def handler(request):

        payload = json.loads(request.content)

        assert "INR 15000" in (
            payload["messages"][0]["content"]
        )

        assert payload["messages"][-1]["content"] == (
            "What is the Python course fee?"
        )

        data = make_provider_payload()

        data["choices"][0]["message"]["content"] = (
            "The Python course fee is INR 15000."
        )

        return httpx.Response(
            200,
            json=data,
        )

    service = LLMService(
        provider=make_provider(handler),
        configuration=make_enabled_settings(),
    )

    response = generate_employee_response(
        Mock(),
        employee,
        "What is the Python course fee?",
        service=service,
    )

    assert response.provider == "openai_compatible"
    assert response.usage.total_tokens == 30
    assert "INR 15000" in response.content

# --------------------------------------------------
# DAY 76 - LLM INTENT ADVISORY INTEGRATION
# --------------------------------------------------


def test_employee_request_includes_intent_advisory():

    employee = make_employee()

    content = "What is the course fee?"

    detected = detect_intent(content)

    request = build_employee_llm_request(
        Mock(),
        employee,
        content,
        include_knowledge=False,
        intent_detection=detected,
    )

    system_prompt = request.messages[0].content

    assert "# Customer Intent Advisory" in system_prompt

    assert "Primary intent: fee_enquiry" in system_prompt

    assert "pricing_interest" in system_prompt

    assert request.messages[-1].role == "user"

    assert request.messages[-1].content == content


def test_employee_request_without_intent_advisory():

    request = build_employee_llm_request(
        Mock(),
        make_employee(),
        "Hello",
        include_knowledge=False,
    )

    assert "# Customer Intent Advisory" not in (
        request.messages[0].content
    )


def test_employee_request_rejects_mismatched_intent():

    with pytest.raises(
        LLMRequestError,
        match="Intent context does not match user message",
    ):

        build_employee_llm_request(
            Mock(),
            make_employee(),
            "What is the course fee?",
            include_knowledge=False,
            intent_detection=detect_intent("Hello"),
        )


def test_employee_request_rejects_modified_intent():

    content = "What is the course fee?"

    detected = detect_intent(content)

    detected.primary_intent.matched_keywords.append(
        "fabricated keyword"
    )

    with pytest.raises(LLMRequestError):

        build_employee_llm_request(
            Mock(),
            make_employee(),
            content,
            include_knowledge=False,
            intent_detection=detected,
        )


def test_employee_request_preserves_history_with_intent():

    content = "What is the course fee?"

    history = [
        LLMMessage(
            role="user",
            content="Hello",
        ),
        LLMMessage(
            role="assistant",
            content="Welcome",
        ),
    ]

    request = build_employee_llm_request(
        Mock(),
        make_employee(),
        content,
        history=history,
        include_knowledge=False,
        intent_detection=detect_intent(content),
    )

    assert [
        message.role
        for message in request.messages
    ] == [
        "system",
        "user",
        "assistant",
        "user",
    ]

    assert request.messages[1:3] == history

    assert request.messages[-1].content == content


def test_employee_request_combines_knowledge_and_intent(
    monkeypatch,
):

    employee = make_employee()

    content = "What is the Python course fee?"

    knowledge = make_knowledge(employee)

    retrieval_mock = Mock(
        return_value=[knowledge]
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval_mock,
    )

    request = build_employee_llm_request(
        Mock(),
        employee,
        content,
        include_knowledge=True,
        intent_detection=detect_intent(content),
    )

    system_prompt = request.messages[0].content

    assert "# Institute Reference Data" in system_prompt

    assert "INR 15000" in system_prompt

    assert "# Customer Intent Advisory" in system_prompt

    assert "Primary intent: fee_enquiry" in system_prompt

    retrieval_mock.assert_called_once()


def test_employee_request_human_assistance_advisory():

    content = "I want to talk to a human"

    request = build_employee_llm_request(
        Mock(),
        make_employee(),
        content,
        include_knowledge=False,
        intent_detection=detect_intent(content),
    )

    system_prompt = request.messages[0].content

    assert "Human assistance recommended: yes" in (
        system_prompt
    )

    assert "Respond empathetically" in system_prompt

    assert (
        "Do not claim that a transfer or escalation "
        "has already been completed."
    ) in system_prompt


def test_generate_employee_forwards_intent_to_llm():

    content = "I want to join today"

    expected_response = make_response()

    service = Mock()

    service.generate.return_value = expected_response

    db = Mock()

    result = generate_employee_response(
        db,
        make_employee(),
        content,
        include_knowledge=False,
        service=service,
        intent_detection=detect_intent(content),
    )

    assert result is expected_response

    service.generate.assert_called_once()

    request = service.generate.call_args.args[0]

    system_prompt = request.messages[0].content

    assert "Primary intent: admission_enquiry" in (
        system_prompt
    )

    assert "immediate_joining" in system_prompt

    assert request.messages[-1].content == content

    db.commit.assert_not_called()

# ==================================================
# CONTEXT-AWARE KNOWLEDGE RETRIEVAL
# ==================================================


@pytest.mark.parametrize(
    "message, history_messages, expected_query, expected_subject",
    [
        (
            "Python course fee",
            [],
            "Python course fee",
            "Python",
        ),
        (
            "How long is it?",
            ["Python course fee"],
            "Python course duration",
            "Python",
        ),
        (
            "What about the fee?",
            ["Python course duration"],
            "Python course fee",
            "Python",
        ),
        (
            "What about Data Analytics?",
            ["Python course duration"],
            "Data Analytics course duration",
            "Data Analytics",
        ),
        (
            "What about Java?",
            ["Python course fee"],
            "Java course fee",
            "Java",
        ),
        (
            "What about Java?",
            [
                "Python course fee",
                "How long is it?",
                "What about Data Analytics?",
            ],
            "Java course duration",
            "Java",
        ),
        (
            "What about Java?",
            [
                "Python course fee",
                "Quantum Computing course duration",
            ],
            "Java course details",
            "Java",
        ),
        (
            "Not Python, I want Java course fee",
            [],
            "Java course fee",
            "Java",
        ),
        (
            "What about Java?",
            ["Is Python a 3-month course?"],
            "Java course duration",
            "Java",
        ),
        (
            "What about Java?",
            ["Online Marketing course fee"],
            "Java course fee",
            "Java",
        ),
    ],
)
def test_context_retrieval_resolved_query(
    monkeypatch,
    message,
    history_messages,
    expected_query,
    expected_subject,
):

    from app.services import conversation_context

    employee = make_employee()
    db = Mock()

    candidates = (
        "Python",
        "Java",
        "Data Analytics",
        "Online Marketing",
    )

    discovery = Mock(
        return_value=candidates
    )

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        discovery,
    )

    knowledge = make_knowledge(
        employee,
        title=f"{expected_subject} Course Details",
        content=f"Reference data for {expected_subject}.",
    )

    retrieval = Mock(
        return_value=[knowledge]
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    history = [
        LLMMessage(
            role="user",
            content=content,
        )
        for content in history_messages
    ]

    contexts = []
    references = []

    intent = detect_intent(message)

    request = build_employee_llm_request(
        db,
        employee,
        message,
        history=history,
        intent_detection=intent,
        enable_context_resolution=True,
        resolved_contexts=contexts,
        retrieved_knowledge=references,
    )

    discovery.assert_called_once()

    retrieval.assert_called_once_with(
        db,
        employee.organization_id,
        expected_query,
        preferred_language=employee.language,
        limit=5,
    )

    assert len(contexts) == 1

    context = contexts[0]

    assert context.resolved_subject == expected_subject

    assert context.retrieval_query == expected_query

    assert context.original_message == message

    assert not context.requires_clarification

    assert references == [knowledge]

    assert request.messages[-1].role == "user"

    assert request.messages[-1].content == message

    assert request.messages[1:-1] == history

    assert "# Institute Reference Data" in (
        request.messages[0].content
    )

    assert "# Customer Intent Advisory" in (
        request.messages[0].content
    )

    assert "# Conversation Clarification" not in (
        request.messages[0].content
    )


@pytest.mark.parametrize(
    "message, history_messages",
    [
        (
            "How long is it?",
            [],
        ),
        (
            "What about the fee?",
            [],
        ),
        (
            "Python and Java course fees",
            [],
        ),
        (
            "How long is it?",
            ["Python and Java course fees"],
        ),
        (
            "How long is it?",
            [
                "Python course fee",
                "Quantum Computing course duration",
            ],
        ),
        (
            "What about that one?",
            ["Python course fee"],
        ),
        (
            "Python Robotics course fee",
            ["Python course duration"],
        ),
    ],
)
def test_context_retrieval_clarification_skips_knowledge(
    monkeypatch,
    message,
    history_messages,
):

    from app.services import conversation_context

    employee = make_employee()
    db = Mock()

    discovery = Mock(
        return_value=(
            "Python",
            "Java",
            "Data Analytics",
        )
    )

    retrieval = Mock()

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        discovery,
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    history = [
        LLMMessage(
            role="user",
            content=content,
        )
        for content in history_messages
    ]

    contexts = []
    references = []

    request = build_employee_llm_request(
        db,
        employee,
        message,
        history=history,
        enable_context_resolution=True,
        resolved_contexts=contexts,
        retrieved_knowledge=references,
    )

    discovery.assert_called_once()

    retrieval.assert_not_called()

    assert len(contexts) == 1

    assert contexts[0].requires_clarification

    assert contexts[0].retrieval_query is None

    assert contexts[0].resolved_subject is None

    assert references == []

    assert request.messages[-1].content == message

    assert "# Conversation Clarification" in (
        request.messages[0].content
    )

    assert "# Institute Reference Data" not in (
        request.messages[0].content
    )


def test_context_retrieval_catalog_overflow(
    monkeypatch,
):

    from app.services import conversation_context

    employee = make_employee()
    db = Mock()

    discovery = Mock(
        side_effect=(
            conversation_context.SubjectDiscoveryLimitExceeded(
                limit=200
            )
        )
    )

    retrieval = Mock()

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        discovery,
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    contexts = []
    references = []

    request = build_employee_llm_request(
        db,
        employee,
        "What about Java?",
        history=[
            LLMMessage(
                role="user",
                content="Python course fee",
            ),
        ],
        enable_context_resolution=True,
        resolved_contexts=contexts,
        retrieved_knowledge=references,
    )

    discovery.assert_called_once()

    retrieval.assert_not_called()

    assert len(contexts) == 1

    assert contexts[0].requires_clarification

    assert contexts[0].resolution_type == "unresolved"

    assert contexts[0].retrieval_query is None

    assert contexts[0].history_messages_used == 0

    assert references == []

    assert "# Conversation Clarification" in (
        request.messages[0].content
    )


def test_context_retrieval_disabled_preserves_query(
    monkeypatch,
):

    employee = make_employee()
    db = Mock()

    resolver = Mock()

    retrieval = Mock(
        return_value=[]
    )

    monkeypatch.setattr(
        llm_service,
        "resolve_safe_organization_conversation_context",
        resolver,
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    contexts = []

    request = build_employee_llm_request(
        db,
        employee,
        "How long is it?",
        history=[
            LLMMessage(
                role="user",
                content="Python course fee",
            ),
        ],
        enable_context_resolution=False,
        resolved_contexts=contexts,
    )

    resolver.assert_not_called()

    retrieval.assert_called_once_with(
        db,
        employee.organization_id,
        "How long is it?",
        preferred_language=employee.language,
        limit=5,
    )

    assert contexts == []

    assert request.messages[-1].content == (
        "How long is it?"
    )


def test_context_retrieval_knowledge_disabled(
    monkeypatch,
):

    employee = make_employee()
    db = Mock()

    resolver = Mock()
    retrieval = Mock()

    monkeypatch.setattr(
        llm_service,
        "resolve_safe_organization_conversation_context",
        resolver,
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    contexts = []
    references = []

    request = build_employee_llm_request(
        db,
        employee,
        "How long is it?",
        include_knowledge=False,
        enable_context_resolution=True,
        resolved_contexts=contexts,
        retrieved_knowledge=references,
    )

    resolver.assert_not_called()

    retrieval.assert_not_called()

    assert contexts == []

    assert references == []

    assert request.messages[-1].content == (
        "How long is it?"
    )


@pytest.mark.parametrize(
    "value",
    [
        None,
        0,
        1,
        "true",
        [],
    ],
)
def test_context_retrieval_invalid_configuration(
    monkeypatch,
    value,
):

    employee = make_employee()
    db = Mock()

    resolver = Mock()
    retrieval = Mock()

    monkeypatch.setattr(
        llm_service,
        "resolve_safe_organization_conversation_context",
        resolver,
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    with pytest.raises(
        LLMRequestError,
        match="Enable context resolution must be a boolean",
    ):

        build_employee_llm_request(
            db,
            employee,
            "Python course fee",
            enable_context_resolution=value,
        )

    resolver.assert_not_called()

    retrieval.assert_not_called()


@pytest.mark.parametrize(
    "collector",
    [
        {},
        (),
        "invalid",
        [object()],
    ],
)
def test_context_retrieval_invalid_collector(
    monkeypatch,
    collector,
):

    employee = make_employee()
    db = Mock()

    resolver = Mock()
    retrieval = Mock()

    monkeypatch.setattr(
        llm_service,
        "resolve_safe_organization_conversation_context",
        resolver,
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    with pytest.raises(
        LLMRequestError,
        match="Resolved contexts",
    ):

        build_employee_llm_request(
            db,
            employee,
            "Python course fee",
            enable_context_resolution=True,
            resolved_contexts=collector,
        )

    resolver.assert_not_called()

    retrieval.assert_not_called()


def test_context_retrieval_rejects_foreign_knowledge(
    monkeypatch,
):

    from app.services import conversation_context

    employee = make_employee()
    db = Mock()

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        Mock(return_value=("Python",)),
    )

    foreign_knowledge = make_knowledge(
        employee,
        organization_id=uuid4(),
    )

    retrieval = Mock(
        return_value=[foreign_knowledge]
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    references = []

    with pytest.raises(
        LLMResponseError,
        match="Knowledge organization mismatch",
    ):

        build_employee_llm_request(
            db,
            employee,
            "How long is it?",
            history=[
                LLMMessage(
                    role="user",
                    content="Python course fee",
                ),
            ],
            enable_context_resolution=True,
            retrieved_knowledge=references,
        )

    retrieval.assert_called_once_with(
        db,
        employee.organization_id,
        "Python course duration",
        preferred_language=employee.language,
        limit=5,
    )

    assert references == []


def test_context_retrieval_propagates_database_error(
    monkeypatch,
):

    from app.services import conversation_context

    employee = make_employee()
    db = Mock()

    discovery = Mock(
        side_effect=RuntimeError(
            "Database unavailable"
        )
    )

    retrieval = Mock()

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        discovery,
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    contexts = []

    with pytest.raises(
        RuntimeError,
        match="Database unavailable",
    ):

        build_employee_llm_request(
            db,
            employee,
            "Python course fee",
            enable_context_resolution=True,
            resolved_contexts=contexts,
        )

    retrieval.assert_not_called()

    assert contexts == []


def test_context_retrieval_ignores_assistant_subject(
    monkeypatch,
):

    from app.services import conversation_context

    employee = make_employee()
    db = Mock()

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        Mock(
            return_value=(
                "Python",
                "Java",
            )
        ),
    )

    retrieval = Mock(
        return_value=[]
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    contexts = []

    request = build_employee_llm_request(
        db,
        employee,
        "How long is it?",
        history=[
            LLMMessage(
                role="user",
                content="Python course fee",
            ),
            LLMMessage(
                role="assistant",
                content="Java course duration is six months.",
            ),
        ],
        enable_context_resolution=True,
        resolved_contexts=contexts,
    )

    retrieval.assert_called_once_with(
        db,
        employee.organization_id,
        "Python course duration",
        preferred_language=employee.language,
        limit=5,
    )

    assert contexts[0].resolved_subject == "Python"

    assert contexts[0].requested_attribute == "duration"

    assert request.messages[-1].content == (
        "How long is it?"
    )


def test_context_retrieval_rejects_rewritten_intent(
    monkeypatch,
):

    from app.services import conversation_context

    employee = make_employee()
    db = Mock()

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        Mock(return_value=("Python", "Java")),
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        Mock(return_value=[]),
    )

    original_message = "What about Java?"

    incorrect_intent = detect_intent(
        "Java course fee"
    )

    assert incorrect_intent != detect_intent(
        original_message
    )

    with pytest.raises(
        LLMRequestError,
        match="Intent context does not match user message",
    ):

        build_employee_llm_request(
            db,
            employee,
            original_message,
            history=[
                LLMMessage(
                    role="user",
                    content="Python course fee",
                ),
            ],
            intent_detection=incorrect_intent,
            enable_context_resolution=True,
        )

# ==================================================
# DETERMINISTIC CONVERSATION CLARIFICATION
# ==================================================


@pytest.mark.parametrize(
    "message, history_messages",
    [
        (
            "How long is it?",
            [],
        ),
        (
            "What about the fee?",
            [],
        ),
        (
            "Python and Java course fees",
            [],
        ),
        (
            "How long is it?",
            ["Python and Java course fees"],
        ),
        (
            "What about that one?",
            ["Python course fee"],
        ),
        (
            "How long is it?",
            [
                "Python course fee",
                "Quantum Computing course duration",
            ],
        ),
        (
            "Python Robotics course fee",
            ["Python course duration"],
        ),
    ],
)
def test_context_clarification_skips_generation(
    monkeypatch,
    message,
    history_messages,
):

    from app.services import conversation_context

    from app.services.response_safety import (
        SAFETY_PROVIDER,
        SAFETY_MODEL,
        CONTEXT_CLARIFICATION_RESPONSES,
    )

    employee = make_employee()
    db = Mock()

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    discovery = Mock(
        return_value=(
            "Python",
            "Java",
            "Data Analytics",
        )
    )

    retrieval = Mock()

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        discovery,
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    history = [
        LLMMessage(
            role="user",
            content=content,
        )
        for content in history_messages
    ]

    contexts = []

    response = generate_employee_response(
        db,
        employee,
        message,
        history=history,
        service=service,
        enable_context_resolution=True,
        resolved_contexts=contexts,
    )

    discovery.assert_called_once()

    retrieval.assert_not_called()

    assert provider.requests == []

    assert len(contexts) == 1

    assert contexts[0].requires_clarification

    assert contexts[0].retrieval_query is None

    assert contexts[0].resolved_subject is None

    assert contexts[0].original_message == message

    assert response.provider == SAFETY_PROVIDER

    assert response.model == SAFETY_MODEL

    assert response.finish_reason == "stop"

    assert response.usage is None

    assert response.attempted_generation is None

    assert response.content == (
        CONTEXT_CLARIFICATION_RESPONSES["en"]
    )


@pytest.mark.parametrize(
    "language, message",
    [
        (
            "en",
            "How long is it?",
        ),
        (
            "te",
            "\u0c2b\u0c40\u0c1c\u0c41?",
        ),
        (
            "hi",
            "\u092b\u0940\u0938?",
        ),
    ],
)
def test_context_clarification_localized_response(
    monkeypatch,
    language,
    message,
):

    from app.schemas.conversation_context import (
        ConversationContextResolution,
    )

    from app.services.response_safety import (
        SAFETY_PROVIDER,
        CONTEXT_CLARIFICATION_RESPONSES,
    )

    employee = make_employee(
        language=language,
    )

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    context = ConversationContextResolution(
        original_message=message,
        resolution_type="unresolved",
        requires_clarification=True,
    )

    resolver = Mock(
        return_value=context
    )

    retrieval = Mock()

    monkeypatch.setattr(
        llm_service,
        "resolve_safe_organization_conversation_context",
        resolver,
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    response = generate_employee_response(
        Mock(),
        employee,
        message,
        service=service,
        enable_context_resolution=True,
    )

    resolver.assert_called_once()

    retrieval.assert_not_called()

    assert provider.requests == []

    assert response.provider == SAFETY_PROVIDER

    assert response.content == (
        CONTEXT_CLARIFICATION_RESPONSES[language]
    )

    assert response.attempted_generation is None

    if language == "te":

        assert any(
            "\u0c00" <= char <= "\u0c7f"
            for char in response.content
        )

    elif language == "hi":

        assert any(
            "\u0900" <= char <= "\u097f"
            for char in response.content
        )


def test_context_clarification_overflow_skips_generation(
    monkeypatch,
):

    from app.services import conversation_context

    from app.services.response_safety import (
        SAFETY_PROVIDER,
        CONTEXT_CLARIFICATION_RESPONSES,
    )

    employee = make_employee()

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    discovery = Mock(
        side_effect=(
            conversation_context.SubjectDiscoveryLimitExceeded(
                limit=200
            )
        )
    )

    retrieval = Mock()

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        discovery,
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    contexts = []

    response = generate_employee_response(
        Mock(),
        employee,
        "What about Java?",
        history=[
            LLMMessage(
                role="user",
                content="Python course fee",
            ),
        ],
        service=service,
        enable_context_resolution=True,
        resolved_contexts=contexts,
    )

    discovery.assert_called_once()

    retrieval.assert_not_called()

    assert provider.requests == []

    assert len(contexts) == 1

    assert contexts[0].resolution_type == "unresolved"

    assert contexts[0].requires_clarification

    assert response.provider == SAFETY_PROVIDER

    assert response.content == (
        CONTEXT_CLARIFICATION_RESPONSES["en"]
    )


@pytest.mark.parametrize(
    "message, expected_reason",
    [
        (
            "Book a demo appointment",
            "external_action",
        ),
        (
            "Can I get a 50% discount?",
            "unconfirmed_discount",
        ),
    ],
)
def test_context_clarification_preserves_safety_priority(
    monkeypatch,
    message,
    expected_reason,
):

    from app.schemas.conversation_context import (
        ConversationContextResolution,
    )

    from app.services.response_safety import (
        SAFE_RESPONSES,
        SAFETY_PROVIDER,
    )

    employee = make_employee()

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    context = ConversationContextResolution(
        original_message=message,
        resolution_type="unresolved",
        requires_clarification=True,
    )

    monkeypatch.setattr(
        llm_service,
        "resolve_safe_organization_conversation_context",
        Mock(return_value=context),
    )

    retrieval = Mock()

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    response = generate_employee_response(
        Mock(),
        employee,
        message,
        service=service,
        enable_context_resolution=True,
    )

    retrieval.assert_not_called()

    assert provider.requests == []

    assert response.provider == SAFETY_PROVIDER

    assert response.content == (
        SAFE_RESPONSES["en"][expected_reason]
    )

    assert response.attempted_generation is None


def test_context_clarification_employment_never_generated(
    monkeypatch,
):

    from app.schemas.conversation_context import (
        ConversationContextResolution,
    )

    from app.services.response_safety import (
        SAFETY_PROVIDER,
        CONTEXT_CLARIFICATION_RESPONSES,
    )

    employee = make_employee()

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    message = "Does it guarantee a job?"

    context = ConversationContextResolution(
        original_message=message,
        resolution_type="unresolved",
        requires_clarification=True,
    )

    monkeypatch.setattr(
        llm_service,
        "resolve_safe_organization_conversation_context",
        Mock(return_value=context),
    )

    retrieval = Mock()

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    response = generate_employee_response(
        Mock(),
        employee,
        message,
        service=service,
        enable_context_resolution=True,
    )

    retrieval.assert_not_called()

    assert provider.requests == []

    assert response.provider == SAFETY_PROVIDER

    assert response.content == (
        "I cannot promise or guarantee employment. "
        "Please contact the institute staff for "
        "confirmed placement policy details."
    )

    assert response.attempted_generation is None


def test_context_clarification_disabled_provider(
    monkeypatch,
):

    employee = make_employee()

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_settings(
            llm_enabled=False,
        ),
    )

    resolver = Mock()
    retrieval = Mock()

    monkeypatch.setattr(
        llm_service,
        "resolve_safe_organization_conversation_context",
        resolver,
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    with pytest.raises(LLMDisabledError):

        generate_employee_response(
            Mock(),
            employee,
            "How long is it?",
            service=service,
            enable_context_resolution=True,
        )

    resolver.assert_not_called()

    retrieval.assert_not_called()

    assert provider.requests == []



def test_context_resolved_generation_allowed(
    monkeypatch,
):

    from app.services import conversation_context

    employee = make_employee()

    expected_response = make_response(
        content="The Python course fee is INR 15000.",
    )

    provider = MockProvider(
        response=expected_response,
    )

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        Mock(return_value=("Python", "Java")),
    )

    knowledge = make_knowledge(
        employee,
        title="Python Course Fees",
        content="The Python course fee is INR 15000.",
    )

    unrelated_knowledge = make_knowledge(
        employee,
        title="Java Course Fees",
        content="The Java course fee is INR 25000.",
    )

    retrieval = Mock(
        return_value=[
            unrelated_knowledge,
            knowledge,
        ]
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    resolved_contexts = []

    response = generate_employee_response(
        Mock(),
        employee,
        "Python course fee",
        service=service,
        enable_context_resolution=True,
        resolved_contexts=resolved_contexts,
    )

    retrieval.assert_called_once()

    assert len(provider.requests) == 1

    assert response.content == expected_response.content

    assert response.provider == "mock"

    assert response.attempted_generation is None

    assert len(resolved_contexts) == 1

    context = resolved_contexts[0]

    assert context.resolved_subject == "Python"

    assert context.requested_attribute == "fee"

    assert not context.requires_clarification

    request = provider.requests[0]

    assert request.messages[-1].role == "user"

    assert (
        request.messages[-1].content
        == "Python course fee"
    )

    system_prompt = request.messages[0].content

    assert (
        "# Resolved Conversation Context"
        in system_prompt
    )

    assert (
        "Resolved subject: Python"
        in system_prompt
    )

    assert (
        "Requested attribute: fee"
        in system_prompt
    )

    assert str(knowledge.entry_id) in system_prompt

    assert (
        str(unrelated_knowledge.entry_id)
        not in system_prompt
    )

    assert "INR 15000" in system_prompt

    assert "INR 25000" not in system_prompt

# ==================================================
# CONTEXT-AWARE GUARDED GENERATION TESTS
# ==================================================


@pytest.mark.parametrize(
    "title,content,expected_generation",
    [
        (
            "Python Course Duration",
            "Python course duration is three months.",
            True,
        ),
        (
            "Java Course Duration",
            "Java course duration is six months.",
            False,
        ),
        (
            "Advanced Python Course",
            "Advanced Python duration is nine months.",
            False,
        ),
        (
            "General Fees",
            "General institute fee information.",
            False,
        ),
        (
            "Python Robotics Course",
            "Python Robotics duration is six months.",
            False,
        ),
    ],
)
def test_context_guarded_follow_up_generation(
    monkeypatch,
    title,
    content,
    expected_generation,
):

    from app.services import conversation_context

    employee = make_employee()

    provider = MockProvider(
        response=make_response(
            content="The Python course lasts three months.",
        )
    )

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        Mock(
            return_value=(
                "Python",
                "Java",
                "Advanced Python",
                "Python Robotics",
            )
        ),
    )

    knowledge = make_knowledge(
        employee,
        title=title,
        content=content,
        category="course",
    )

    retrieval = Mock(
        return_value=[knowledge]
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    history = [
        LLMMessage(
            role="user",
            content="Python course fee",
        ),
        LLMMessage(
            role="assistant",
            content="The Python course fee is INR 15000.",
        ),
    ]

    resolved_contexts = []

    response = generate_employee_response(
        Mock(),
        employee,
        "How long is it?",
        history=history,
        service=service,
        enable_context_resolution=True,
        resolved_contexts=resolved_contexts,
    )

    retrieval.assert_called_once()

    assert (
        retrieval.call_args.args[2]
        == "Python course duration"
    )

    assert len(resolved_contexts) == 1

    context = resolved_contexts[0]

    assert context.resolved_subject == "Python"

    assert context.requested_attribute == "duration"

    assert not context.requires_clarification

    if expected_generation:

        assert len(provider.requests) == 1

        assert response.provider == "mock"

        request = provider.requests[0]

        assert (
            request.messages[-1].content
            == "How long is it?"
        )

        system_prompt = request.messages[0].content

        assert (
            "Resolved subject: Python"
            in system_prompt
        )

        assert (
            "Requested attribute: duration"
            in system_prompt
        )

        assert (
            str(knowledge.entry_id)
            in system_prompt
        )

    else:

        assert provider.requests == []

        assert response.provider == "madhu_safety"

        assert response.usage is None

        assert response.attempted_generation is None


def test_context_guarded_topic_switch_generation(
    monkeypatch,
):

    from app.services import conversation_context

    employee = make_employee()

    provider = MockProvider(
        response=make_response(
            content="The Java course lasts six months.",
        )
    )

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        Mock(return_value=("Python", "Java")),
    )

    python_knowledge = make_knowledge(
        employee,
        title="Python Course Duration",
        content="Python duration is three months.",
        category="course",
    )

    java_knowledge = make_knowledge(
        employee,
        title="Java Course Duration",
        content="Java duration is six months.",
        category="course",
    )

    retrieval = Mock(
        return_value=[
            python_knowledge,
            java_knowledge,
        ]
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    history = [
        LLMMessage(
            role="user",
            content="Python course duration",
        ),
        LLMMessage(
            role="assistant",
            content="Python lasts three months.",
        ),
    ]

    resolved_contexts = []

    response = generate_employee_response(
        Mock(),
        employee,
        "What about Java?",
        history=history,
        service=service,
        enable_context_resolution=True,
        resolved_contexts=resolved_contexts,
    )

    retrieval.assert_called_once()

    assert (
        retrieval.call_args.args[2]
        == "Java course duration"
    )

    assert len(provider.requests) == 1

    assert response.provider == "mock"

    assert len(resolved_contexts) == 1

    context = resolved_contexts[0]

    assert context.resolution_type == "topic_switch"

    assert context.previous_subject == "Python"

    assert context.resolved_subject == "Java"

    assert context.requested_attribute == "duration"

    request = provider.requests[0]

    assert (
        request.messages[-1].content
        == "What about Java?"
    )

    system_prompt = request.messages[0].content

    assert "Resolved subject: Java" in system_prompt

    assert (
        str(java_knowledge.entry_id)
        in system_prompt
    )

    assert (
        str(python_knowledge.entry_id)
        not in system_prompt
    )


@pytest.mark.parametrize(
    "evidence_type",
    [
        "missing",
        "oversized",
    ],
)
def test_context_guarded_missing_prompt_evidence(
    monkeypatch,
    evidence_type,
):

    from app.services import conversation_context

    from app.services.knowledge_retrieval import (
        MAX_CONTEXT_LENGTH,
    )

    employee = make_employee()

    provider = MockProvider()

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        Mock(return_value=("Python",)),
    )

    knowledge_results = []

    if evidence_type == "oversized":

        knowledge_results.append(
            make_knowledge(
                employee,
                title="Python Course Duration",
                content="X" * MAX_CONTEXT_LENGTH,
                category="course",
            )
        )

    retrieval = Mock(
        return_value=knowledge_results
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        retrieval,
    )

    history = [
        LLMMessage(
            role="user",
            content="Python course duration",
        ),
        LLMMessage(
            role="assistant",
            content="Python lasts three months.",
        ),
    ]

    response = generate_employee_response(
        Mock(),
        employee,
        "How long is it?",
        history=history,
        service=service,
        enable_context_resolution=True,
    )

    retrieval.assert_called_once()

    assert provider.requests == []

    assert response.provider == "madhu_safety"

    assert response.usage is None

    assert response.attempted_generation is None


def test_context_guarded_post_generation_safety(
    monkeypatch,
):

    from app.services import conversation_context

    employee = make_employee()

    provider = MockProvider(
        response=make_response(
            content="Incomplete response",
            finish_reason="length",
        )
    )

    service = LLMService(
        provider=provider,
        configuration=make_enabled_settings(),
    )

    monkeypatch.setattr(
        conversation_context,
        "discover_organization_subjects",
        Mock(return_value=("Python",)),
    )

    knowledge = make_knowledge(
        employee,
        title="Python Course Fees",
    )

    monkeypatch.setattr(
        llm_service,
        "retrieve_knowledge",
        Mock(return_value=[knowledge]),
    )

    response = generate_employee_response(
        Mock(),
        employee,
        "Python course fee",
        service=service,
        enable_context_resolution=True,
    )

    assert len(provider.requests) == 1

    assert response.provider == "madhu_safety"

    assert response.attempted_generation is not None

    assert (
        response.attempted_generation.provider
        == "mock"
    )

    assert (
        response.attempted_generation.finish_reason
        == "length"
    )

    assert response.content != "Incomplete response"
