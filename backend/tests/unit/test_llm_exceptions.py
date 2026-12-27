import pytest

from backend.app.llm.exceptions import (
    LLMAuthenticationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
)

@pytest.mark.parametrize(
    "exception_class",
    [
        LLMAuthenticationError,
        LLMRateLimitError,
        LLMTimeoutError,
        LLMResponseError,
    ]
)
def test_specialized_exceptions_inherit_from_base(exception_class):
    assert issubclass(exception_class, LLMProviderError)

@pytest.mark.parametrize(
    "exception_class",
    [
        LLMProviderError,
        LLMAuthenticationError,
        LLMRateLimitError,
        LLMTimeoutError,
        LLMResponseError,
    ]
)
def test_exceptions_can_be_raised_and_caught(exception_class):
    with pytest.raises(LLMProviderError):
        raise exception_class("Test provider error.")

def test_exception_preserves_error_message():
    message = "Groq authentication failed."

    with pytest.raises(LLMAuthenticationError, match=message):
        raise LLMAuthenticationError(message)

def test_specialized_exceptions_are_distinguishable():
    error = LLMRateLimitError("Rate limit exceeded.")

    assert isinstance(error, LLMRateLimitError)
    assert isinstance(error, LLMProviderError)
    assert not isinstance(error, LLMTimeoutError)