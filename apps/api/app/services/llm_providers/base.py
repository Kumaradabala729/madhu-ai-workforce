from abc import ABC, abstractmethod

from app.schemas.llm import LLMRequest, LLMResponse


# --------------------------------------------------
# LLM EXCEPTION HIERARCHY
# --------------------------------------------------


class LLMError(Exception):
    """Base exception for language model operations."""

    retryable = False


class LLMDisabledError(LLMError):
    """Raised when LLM functionality is disabled."""


class LLMConfigurationError(LLMError):
    """Raised when provider configuration is invalid."""


class LLMAuthenticationError(LLMError):
    """Raised when provider authentication fails."""


class LLMRequestError(LLMError):
    """Raised when a provider rejects a request."""


class LLMTimeoutError(LLMError):
    """Raised when a provider request times out."""

    retryable = True


class LLMConnectionError(LLMError):
    """Raised when a provider cannot be reached."""

    retryable = True


class LLMRateLimitError(LLMError):
    """Raised when a provider rate limit is exceeded."""

    retryable = True


class LLMProviderError(LLMError):
    """Raised when a provider encounters a server error."""

    retryable = True


class LLMResponseError(LLMError):
    """Raised when a provider returns an invalid response."""


# --------------------------------------------------
# ABSTRACT LLM PROVIDER
# --------------------------------------------------


class BaseLLMProvider(ABC):
    """
    Common interface for all MADHU language model providers.

    Provider implementations must accept a validated
    LLMRequest and return a standardized LLMResponse.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the provider identifier."""

        raise NotImplementedError

    @abstractmethod
    def generate(
        self,
        request: LLMRequest,
    ) -> LLMResponse:
        """
        Generate a language model response.

        Implementations must translate provider-specific
        failures into the common LLM exception hierarchy.

        Implementations must not expose API keys,
        authorization headers or raw sensitive payloads
        through exception messages.
        """

        raise NotImplementedError