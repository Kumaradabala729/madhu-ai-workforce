from typing import Optional
from urllib.parse import urlsplit

import httpx
from pydantic import ValidationError

from app.schemas.llm import (
    LLMRequest,
    LLMResponse,
    LLMUsage,
)

from app.services.llm_providers.base import (
    BaseLLMProvider,
    LLMConfigurationError,
    LLMAuthenticationError,
    LLMRequestError,
    LLMTimeoutError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMProviderError,
    LLMResponseError,
)


class OpenAICompatibleProvider(BaseLLMProvider):
    """
    HTTP-based provider for compatible chat completion APIs.

    Converts provider responses into MADHU's standardized
    LLM response schema.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout_seconds: float = 30.0,
        temperature: float = 0.3,
        max_output_tokens: int = 512,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:

        if not isinstance(api_key, str) or not api_key.strip():
            raise LLMConfigurationError(
                "Provider API key is required"
            )

        if "\r" in api_key or "\n" in api_key:
            raise LLMConfigurationError(
                "Invalid provider API key"
            )

        if not isinstance(base_url, str) or not base_url.strip():
            raise LLMConfigurationError(
                "Provider base URL is required"
            )

        if not isinstance(model, str) or not model.strip():
            raise LLMConfigurationError(
                "Provider model is required"
            )

        normalized_url = base_url.strip().rstrip("/")

        try:
            parsed_url = urlsplit(normalized_url)

            valid_url = (
                parsed_url.scheme == "https"
                and bool(parsed_url.hostname)
                and parsed_url.username is None
                and parsed_url.password is None
                and not parsed_url.query
                and not parsed_url.fragment
            )

            # Validate the port when explicitly supplied.
            parsed_url.port

        except ValueError:
            raise LLMConfigurationError(
                "Invalid provider base URL"
            ) from None

        if not valid_url:
            raise LLMConfigurationError(
                "Provider base URL must be a valid HTTPS URL"
            )

        if any(
            character.isspace()
            for character in normalized_url
        ):
            raise LLMConfigurationError(
                "Invalid provider base URL"
            )

        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not 0 < timeout_seconds <= 300
        ):
            raise LLMConfigurationError(
                "Invalid provider timeout"
            )

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not 0 <= temperature <= 2
        ):
            raise LLMConfigurationError(
                "Invalid provider temperature"
            )

        if (
            type(max_output_tokens) is not int
            or not 1 <= max_output_tokens <= 32768
        ):
            raise LLMConfigurationError(
                "Invalid provider output token limit"
            )

        self._api_key = api_key.strip()
        self._base_url = normalized_url
        self._model = model.strip()
        self._timeout_seconds = timeout_seconds
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._transport = transport

    @property
    def provider_name(self) -> str:
        return "openai_compatible"

    @property
    def endpoint(self) -> str:
        """Return the chat completion endpoint."""

        return (
            f"{self._base_url}/chat/completions"
        )

    def _build_payload(
        self,
        request: LLMRequest,
    ) -> dict:
        """Convert a MADHU request into a provider payload."""

        return {
            "model": request.model or self._model,
            "messages": [
                {
                    "role": message.role,
                    "content": message.content,
                }
                for message in request.messages
            ],
            "temperature": (
                request.temperature
                if request.temperature is not None
                else self._temperature
            ),
            "max_tokens": (
                request.max_output_tokens
                if request.max_output_tokens is not None
                else self._max_output_tokens
            ),
            "stream": False,
        }

    @staticmethod
    def _handle_status_code(
        response: httpx.Response,
    ) -> None:
        """Translate HTTP errors into standardized exceptions."""

        status_code = response.status_code

        if 200 <= status_code < 300:
            return

        if status_code in (401, 403):
            raise LLMAuthenticationError(
                "Provider authentication failed"
            )

        if status_code == 408:
            raise LLMTimeoutError(
                "Provider request timed out"
            )

        if status_code == 429:
            raise LLMRateLimitError(
                "Provider rate limit exceeded"
            )

        if 500 <= status_code < 600:
            raise LLMProviderError(
                "Provider encountered a server error"
            )

        if 400 <= status_code < 500:
            raise LLMRequestError(
                f"Provider rejected the request "
                f"(HTTP {status_code})"
            )

        raise LLMResponseError(
            "Provider returned an unexpected HTTP status"
        )

    @staticmethod
    def _parse_usage(
        data: dict,
    ) -> Optional[LLMUsage]:
        """Parse optional provider token usage."""

        usage_data = data.get("usage")

        if usage_data is None:
            return None

        if not isinstance(usage_data, dict):
            raise LLMResponseError(
                "Provider returned invalid token usage"
            )

        try:
            return LLMUsage(
                input_tokens=usage_data["prompt_tokens"],
                output_tokens=usage_data["completion_tokens"],
                total_tokens=usage_data.get("total_tokens"),
            )

        except (KeyError, TypeError, ValidationError):
            raise LLMResponseError(
                "Provider returned invalid token usage"
            ) from None

    def _parse_response(
        self,
        response: httpx.Response,
        requested_model: str,
    ) -> LLMResponse:
        """Convert provider JSON into a validated response."""

        try:
            data = response.json()

        except (ValueError, UnicodeError):
            raise LLMResponseError(
                "Provider returned invalid JSON"
            ) from None

        if not isinstance(data, dict):
            raise LLMResponseError(
                "Provider returned an invalid response structure"
            )

        try:
            choices = data["choices"]

            if not isinstance(choices, list) or not choices:
                raise LLMResponseError(
                    "Provider returned no completion choices"
                )

            choice = choices[0]

            if not isinstance(choice, dict):
                raise LLMResponseError(
                    "Provider returned an invalid completion choice"
                )

            message = choice["message"]

            if not isinstance(message, dict):
                raise LLMResponseError(
                    "Provider returned an invalid message"
                )

            if message.get("role") != "assistant":
                raise LLMResponseError(
                    "Provider returned an unexpected message role"
                )

            content = message["content"]

            return LLMResponse(
                content=content,
                model=data.get("model", requested_model),
                provider=self.provider_name,
                finish_reason=choice.get("finish_reason"),
                usage=self._parse_usage(data),
            )

        except LLMResponseError:
            raise

        except (KeyError, TypeError, ValidationError):
            raise LLMResponseError(
                "Provider returned an invalid completion response"
            ) from None

    def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        """Generate a response using the configured provider."""

        if not isinstance(request, LLMRequest):
            raise LLMRequestError(
                "A validated LLM request is required"
            )

        payload = self._build_payload(request)

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        try:
            with httpx.Client(
                timeout=httpx.Timeout(
                    self._timeout_seconds
                ),
                transport=self._transport,
                follow_redirects=False,
                trust_env=False,
            ) as client:

                response = client.post(
                    self.endpoint,
                    headers=headers,
                    json=payload,
                )

        except httpx.TimeoutException:
            raise LLMTimeoutError(
                "Provider request timed out"
            ) from None

        except httpx.RequestError:
            raise LLMConnectionError(
                "Unable to connect to the provider"
            ) from None

        except (httpx.InvalidURL, ValueError):
            raise LLMConfigurationError(
                "Invalid provider request configuration"
            ) from None

        self._handle_status_code(response)

        return self._parse_response(
            response,
            requested_model=payload["model"],
        )