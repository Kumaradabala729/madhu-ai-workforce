
"""Integration tests for secure local LLM provider configuration."""

import json

import httpx
import pytest

from pydantic import ValidationError

from app.core.config import Settings, settings

from app.schemas.llm import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
)

from app.services.llm_service import (
    LLMService,
    create_llm_provider,
)

from app.services.llm_providers.base import (
    LLMConfigurationError,
    LLMDisabledError,
    LLMResponseError,
)

from app.services.llm_providers.openai_compatible import (
    OpenAICompatibleProvider,
)


# --------------------------------------------------
# TEST HELPERS
# --------------------------------------------------


def make_settings(**overrides):
    values = {
        "database_url": (
            "postgresql://test:test@localhost/test"
        ),
        "jwt_secret_key": "integration-test-secret",
        "llm_enabled": True,
        "llm_allow_local_http": False,
        "llm_provider": "openai_compatible",
        "llm_api_key": "mock-test-key",
        "llm_base_url": "https://provider.example/v1",
        "llm_model": "test-model",
        "llm_timeout_seconds": 30,
        "llm_temperature": 0.3,
        "llm_max_output_tokens": 512,
    }

    values.update(overrides)

    return Settings(
        _env_file=None,
        **values,
    )


def make_local_settings(**overrides):
    values = {
        "llm_enabled": True,
        "llm_allow_local_http": True,
        "llm_api_key": "ollama",
        "llm_base_url": "http://127.0.0.1:11434/v1",
        "llm_model": "llama3:latest",
        "llm_timeout_seconds": 180,
        "llm_temperature": 0.3,
        "llm_max_output_tokens": 256,
    }

    values.update(overrides)

    return make_settings(**values)


def make_provider(**overrides):
    values = {
        "api_key": "mock-test-key",
        "base_url": "https://provider.example/v1",
        "model": "test-model",
        "timeout_seconds": 30,
        "temperature": 0.3,
        "max_output_tokens": 512,
    }

    values.update(overrides)

    return OpenAICompatibleProvider(**values)


def make_request():
    return LLMRequest(
        messages=[
            LLMMessage(
                role="system",
                content="You are an admissions assistant.",
            ),
            LLMMessage(
                role="user",
                content="What is the Python course fee?",
            ),
        ],
    )


def make_response_payload(
    model="llama3:latest",
    content="Please contact our admissions team.",
):
    return {
        "model": model,
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": "stop",
            },
        ],
        "usage": {
            "prompt_tokens": 25,
            "completion_tokens": 10,
            "total_tokens": 35,
        },
    }


# --------------------------------------------------
# SECURE DEFAULTS
# --------------------------------------------------


def test_llm_disabled_by_default():
    assert (
        Settings.model_fields["llm_enabled"].default
        is False
    )


def test_local_http_disabled_by_default():
    assert (
        Settings.model_fields[
            "llm_allow_local_http"
        ].default
        is False
    )


def test_disabled_configuration_requires_no_provider():
    config = make_settings(
        llm_enabled=False,
        llm_api_key=None,
        llm_base_url=None,
        llm_model=None,
    )

    assert config.llm_enabled is False


def test_disabled_configuration_blocks_factory():
    config = make_local_settings(
        llm_enabled=False,
    )

    with pytest.raises(LLMDisabledError):
        create_llm_provider(config)


def test_disabled_configuration_blocks_service():
    config = make_local_settings(
        llm_enabled=False,
    )

    service = LLMService(
        configuration=config,
    )

    with pytest.raises(LLMDisabledError):
        service.generate(make_request())


# --------------------------------------------------
# CONFIGURATION AND FACTORY ACCEPTANCE
# --------------------------------------------------


@pytest.mark.parametrize(
    ("base_url", "allow_local_http", "expected"),
    [
        (
            "https://provider.example/v1",
            False,
            "https://provider.example/v1",
        ),
        (
            "https://provider.example/v1/",
            False,
            "https://provider.example/v1",
        ),
        (
            " https://provider.example/v1/ ",
            False,
            "https://provider.example/v1",
        ),
        (
            "https://provider.example/v1",
            True,
            "https://provider.example/v1",
        ),
        (
            "http://127.0.0.1:11434/v1",
            True,
            "http://127.0.0.1:11434/v1",
        ),
        (
            " http://127.0.0.1:11434/v1/ ",
            True,
            "http://127.0.0.1:11434/v1",
        ),
        (
            "http://[::1]:11434/v1",
            True,
            "http://[::1]:11434/v1",
        ),
        (
            "http://[::1]:11434/v1/",
            True,
            "http://[::1]:11434/v1",
        ),
        (
            "https://[2001:db8::1]:443/v1",
            False,
            "https://[2001:db8::1]:443/v1",
        ),
        (
            "http://127.0.0.1:8080/custom/v1",
            True,
            "http://127.0.0.1:8080/custom/v1",
        ),
    ],
)
def test_settings_factory_and_provider_agree(
    base_url,
    allow_local_http,
    expected,
):
    config = make_settings(
        llm_base_url=base_url,
        llm_allow_local_http=allow_local_http,
    )

    provider = create_llm_provider(config)

    assert config.llm_base_url == expected

    assert isinstance(
        provider,
        OpenAICompatibleProvider,
    )

    assert provider.endpoint == (
        f"{expected}/chat/completions"
    )


# --------------------------------------------------
# INVALID CONFIGURATION REJECTION
# --------------------------------------------------


INVALID_URL_CASES = [
    ("http://127.0.0.1:11434/v1", False),
    ("http://[::1]:11434/v1", False),
    ("http://localhost:11434/v1", True),
    ("http://127.0.0.2:11434/v1", True),
    ("http://192.168.1.10/v1", True),
    ("http://10.0.0.1/v1", True),
    ("http://0.0.0.0/v1", True),
    ("http://provider.example/v1", True),
    ("http://127.0.0.1.example.com/v1", True),
    ("http://2130706433/v1", True),
    ("http://0x7f000001/v1", True),
    ("http://[::ffff:127.0.0.1]/v1", True),
    ("http://127.0.0.1:011434/v1", True),
    ("https://user:password@provider.example/v1", False),
    ("https://provider.example/v1?token=test", False),
    ("https://provider.example/v1#fragment", False),
    ("https://provider.example:99999/v1", False),
    ("https://[invalid]/v1", False),
    ("https://[::1]example.com/v1", False),
    ("https://[::1]:443:80/v1", False),
    ("https://provider example/v1", False),
    ("https://provider.example/\nv1", False),
    ("ftp://provider.example/v1", True),
    ("https://", False),
]


@pytest.mark.parametrize(
    ("base_url", "allow_local_http"),
    INVALID_URL_CASES,
)
def test_settings_reject_invalid_urls(
    base_url,
    allow_local_http,
):
    with pytest.raises(ValidationError):
        make_settings(
            llm_base_url=base_url,
            llm_allow_local_http=allow_local_http,
        )


@pytest.mark.parametrize(
    ("base_url", "allow_local_http"),
    INVALID_URL_CASES,
)
def test_direct_provider_rejects_invalid_urls(
    base_url,
    allow_local_http,
):
    with pytest.raises(LLMConfigurationError):
        make_provider(
            base_url=base_url,
            allow_local_http=allow_local_http,
        )


@pytest.mark.parametrize(
    ("base_url", "allow_local_http"),
    INVALID_URL_CASES,
)
def test_factory_rejects_validation_bypass(
    base_url,
    allow_local_http,
):
    config = make_settings().model_copy(
        update={
            "llm_base_url": base_url,
            "llm_allow_local_http": allow_local_http,
        },
    )

    with pytest.raises(LLMConfigurationError):
        create_llm_provider(config)


# --------------------------------------------------
# INVALID PERMISSION TYPES
# --------------------------------------------------


@pytest.mark.parametrize(
    "permission",
    [
        None,
        0,
        1,
        "true",
        "false",
        [],
        {},
    ],
)
def test_provider_requires_boolean_permission(
    permission,
):
    with pytest.raises(LLMConfigurationError):
        make_provider(
            allow_local_http=permission,
        )


@pytest.mark.parametrize(
    "permission",
    [
        None,
        0,
        1,
        "true",
        "false",
        [],
        {},
    ],
)
def test_factory_rejects_invalid_permission_bypass(
    permission,
):
    config = make_settings().model_copy(
        update={
            "llm_allow_local_http": permission,
        },
    )

    with pytest.raises(LLMConfigurationError):
        create_llm_provider(config)


# --------------------------------------------------
# FACTORY CONFIGURATION FORWARDING
# --------------------------------------------------


def test_factory_forwards_all_local_settings(
    monkeypatch,
):
    captured = {}

    def fake_provider(**kwargs):
        captured.update(kwargs)

        return object()

    monkeypatch.setattr(
        "app.services.llm_service.OpenAICompatibleProvider",
        fake_provider,
    )

    config = make_local_settings()

    create_llm_provider(config)

    assert captured == {
        "api_key": "ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "llama3:latest",
        "timeout_seconds": 180,
        "temperature": 0.3,
        "max_output_tokens": 256,
        "allow_local_http": True,
    }


def test_factory_preserves_https_defaults(
    monkeypatch,
):
    captured = {}

    def fake_provider(**kwargs):
        captured.update(kwargs)

        return object()

    monkeypatch.setattr(
        "app.services.llm_service.OpenAICompatibleProvider",
        fake_provider,
    )

    create_llm_provider(make_settings())

    assert captured["allow_local_http"] is False

    assert captured["base_url"] == (
        "https://provider.example/v1"
    )

    assert captured["timeout_seconds"] == 30

    assert captured["max_output_tokens"] == 512


# --------------------------------------------------
# ENVIRONMENT CONFIGURATION
# --------------------------------------------------


@pytest.mark.parametrize(
    ("environment_value", "expected"),
    [
        ("true", True),
        ("false", False),
        ("1", True),
        ("0", False),
    ],
)
def test_environment_boolean_parsing(
    monkeypatch,
    environment_value,
    expected,
):
    monkeypatch.setenv(
        "LLM_ALLOW_LOCAL_HTTP",
        environment_value,
    )

    config = Settings(
        _env_file=None,
        database_url=(
            "postgresql://test:test@localhost/test"
        ),
        jwt_secret_key="test-secret",
        llm_enabled=False,
    )

    assert config.llm_allow_local_http is expected


def test_environment_opt_in_enables_local_factory(
    monkeypatch,
):
    monkeypatch.setenv(
        "LLM_ALLOW_LOCAL_HTTP",
        "true",
    )

    config = Settings(
        _env_file=None,
        database_url=(
            "postgresql://test:test@localhost/test"
        ),
        jwt_secret_key="test-secret",
        llm_enabled=True,
        llm_provider="openai_compatible",
        llm_api_key="ollama",
        llm_base_url="http://127.0.0.1:11434/v1",
        llm_model="llama3:latest",
    )

    provider = create_llm_provider(config)

    assert provider.endpoint == (
        "http://127.0.0.1:11434/v1/chat/completions"
    )


def test_environment_opt_out_blocks_local_factory(
    monkeypatch,
):
    monkeypatch.setenv(
        "LLM_ALLOW_LOCAL_HTTP",
        "false",
    )

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            database_url=(
                "postgresql://test:test@localhost/test"
            ),
            jwt_secret_key="test-secret",
            llm_enabled=True,
            llm_api_key="ollama",
            llm_base_url="http://127.0.0.1:11434/v1",
            llm_model="llama3:latest",
        )


# --------------------------------------------------
# LAZY PROVIDER INITIALIZATION
# --------------------------------------------------


def test_service_creates_local_provider_lazily():
    service = LLMService(
        configuration=make_local_settings(),
    )

    provider = service._get_provider()

    assert isinstance(
        provider,
        OpenAICompatibleProvider,
    )

    assert provider.endpoint == (
        "http://127.0.0.1:11434/v1/chat/completions"
    )


def test_service_reuses_local_provider():
    service = LLMService(
        configuration=make_local_settings(),
    )

    first = service._get_provider()
    second = service._get_provider()

    assert first is second


def test_service_rejects_invalid_configuration_bypass():
    config = make_local_settings().model_copy(
        update={
            "llm_base_url": "http://provider.example/v1",
        },
    )

    service = LLMService(
        configuration=config,
    )

    with pytest.raises(LLMConfigurationError):
        service.generate(make_request())


# --------------------------------------------------
# MOCKED END-TO-END GENERATION
# --------------------------------------------------


@pytest.mark.parametrize(
    ("base_url", "allow_local_http", "model"),
    [
        (
            "https://provider.example/v1",
            False,
            "test-model",
        ),
        (
            "http://127.0.0.1:11434/v1",
            True,
            "llama3:latest",
        ),
        (
            "http://[::1]:11434/v1",
            True,
            "llama3:latest",
        ),
    ],
)
def test_service_generation_through_factory(
    monkeypatch,
    base_url,
    allow_local_http,
    model,
):
    requests = []

    def handler(request):
        requests.append(request)

        assert request.method == "POST"

        assert str(request.url) == (
            f"{base_url}/chat/completions"
        )

        assert request.headers["Authorization"] == (
            "Bearer mock-test-key"
        )

        payload = json.loads(request.content)

        assert payload["model"] == model
        assert payload["stream"] is False
        assert payload["temperature"] == 0.3
        assert payload["max_tokens"] == 256

        assert payload["messages"] == [
            {
                "role": "system",
                "content": "You are an admissions assistant.",
            },
            {
                "role": "user",
                "content": "What is the Python course fee?",
            },
        ]

        return httpx.Response(
            200,
            json=make_response_payload(model=model),
        )

    transport = httpx.MockTransport(handler)

    def provider_with_transport(**kwargs):
        return OpenAICompatibleProvider(
            **kwargs,
            transport=transport,
        )

    monkeypatch.setattr(
        "app.services.llm_service.OpenAICompatibleProvider",
        provider_with_transport,
    )

    config = make_settings(
        llm_base_url=base_url,
        llm_allow_local_http=allow_local_http,
        llm_model=model,
        llm_max_output_tokens=256,
    )

    service = LLMService(
        configuration=config,
    )

    response = service.generate(make_request())

    assert isinstance(response, LLMResponse)

    assert response.provider == "openai_compatible"
    assert response.model == model
    assert response.finish_reason == "stop"

    assert response.content == (
        "Please contact our admissions team."
    )

    assert response.usage.input_tokens == 25
    assert response.usage.output_tokens == 10
    assert response.usage.total_tokens == 35

    assert len(requests) == 1


# --------------------------------------------------
# REDIRECT SECURITY
# --------------------------------------------------


@pytest.mark.parametrize(
    "status_code",
    [301, 302, 303, 307, 308],
)
@pytest.mark.parametrize(
    "destination",
    [
        "http://external.example/v1/chat/completions",
        "https://external.example/v1/chat/completions",
        "http://127.0.0.1:9999/v1/chat/completions",
    ],
)
def test_local_provider_does_not_follow_redirects(
    status_code,
    destination,
):
    requests = []

    def handler(request):
        requests.append(request)

        return httpx.Response(
            status_code,
            headers={
                "Location": destination,
            },
        )

    provider = make_provider(
        base_url="http://127.0.0.1:11434/v1",
        allow_local_http=True,
        api_key="ollama",
        model="llama3:latest",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(LLMResponseError):
        provider.generate(make_request())

    assert len(requests) == 1

    assert str(requests[0].url) == (
        "http://127.0.0.1:11434/v1/chat/completions"
    )


# --------------------------------------------------
# HTTP CLIENT SECURITY CONFIGURATION
# --------------------------------------------------


@pytest.mark.parametrize(
    ("base_url", "allow_local_http"),
    [
        ("https://provider.example/v1", False),
        ("http://127.0.0.1:11434/v1", True),
        ("http://[::1]:11434/v1", True),
    ],
)
def test_http_client_disables_redirects_and_env_proxies(
    monkeypatch,
    base_url,
    allow_local_http,
):
    captured = {}

    original_client = httpx.Client

    def client_spy(*args, **kwargs):
        captured.update(kwargs)

        return original_client(
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        "app.services.llm_providers.openai_compatible.httpx.Client",
        client_spy,
    )

    def handler(request):
        return httpx.Response(
            200,
            json=make_response_payload(
                model="test-model",
            ),
        )

    provider = make_provider(
        base_url=base_url,
        allow_local_http=allow_local_http,
        transport=httpx.MockTransport(handler),
    )

    response = provider.generate(make_request())

    assert isinstance(response, LLMResponse)

    assert captured["follow_redirects"] is False

    assert captured["trust_env"] is False


# --------------------------------------------------
# ERROR SANITIZATION
# --------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "https://user:private-secret@provider.example/v1",
        "https://provider.example/v1?token=private-secret",
        "https://provider.example/v1#private-secret",
    ],
)
def test_provider_configuration_error_is_sanitized(
    base_url,
):
    with pytest.raises(LLMConfigurationError) as error:
        make_provider(base_url=base_url)

    assert "private-secret" not in str(error.value)

    assert base_url not in str(error.value)


# --------------------------------------------------
# GLOBAL CONFIGURATION ISOLATION
# --------------------------------------------------


def test_local_settings_do_not_mutate_global_settings():
    original_enabled = settings.llm_enabled

    original_permission = (
        settings.llm_allow_local_http
    )

    original_url = settings.llm_base_url

    config = make_local_settings()

    create_llm_provider(config)

    assert settings.llm_enabled == original_enabled

    assert (
        settings.llm_allow_local_http
        == original_permission
    )

    assert settings.llm_base_url == original_url
