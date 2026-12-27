class LLMProviderError(Exception):
    """
    Base exception for errors raised by an LLM provider.

    Provider-specific implementations should translate their
    SDK exceptions into this common exceptions hierarchy.
    """

class LLMAuthenticationError(LLMProviderError):
    """Raised when provider authentication fails."""

class LLMRateLimitError(LLMProviderError):
    """Raised when the provider's rate limit is exceeded."""

class LLMTimeoutError(LLMProviderError):
    """Raised when an LLM request exceeds its configured timeout."""

class LLMResponseError(LLMProviderError):
    """Raised when the provider returns an invalid or unexpected response."""