from unittest.mock import AsyncMock, patch
from types import SimpleNamespace
import httpx

import pytest

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from backend.app.llm.config import LLMSettings
from backend.app.llm.exceptions import (
    LLMAuthenticationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
)
from backend.app.llm.groq_client import GroqLLMClient
from backend.app.llm.schemas import LLMMessage, LLMRequest

def test_groq_client_requires_groq_provider():
    settings = LLMSettings(
        _env_file=None,
        provider="ollama",
        api_key="test-key",
    )

    with pytest.raises(ValueError, match="provider='groq'"):
        GroqLLMClient(settings)

def test_groq_client_requires_api_key():
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key=None,
    )

    with pytest.raises(
        LLMAuthenticationError,
        match="Groq API key is required",
    ):
        GroqLLMClient(settings)

def test_groq_client_initializes_sdk_with_settings(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT", "45")
    monkeypatch.setenv("LLM_MAX_RETRIES", "3")

    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key="test-secret-key",
    )

    with patch(
        "backend.app.llm.groq_client.AsyncGroq"
    ) as mock_async_groq:
        client = GroqLLMClient(settings)

    mock_async_groq.assert_called_once_with(
        api_key="test-secret-key",
        timeout=45.0,
        max_retries=3,
    )

    assert client._owns_client is True

def test_groq_client_accepts_injected_client():
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key=None,
    )

    injected_client = AsyncMock()

    with patch(
        "backend.app.llm.groq_client.AsyncGroq"
    ) as mock_async_groq:
        client = GroqLLMClient(
            settings,
            client=injected_client,
        )

    mock_async_groq.assert_not_called()
    assert client._client is injected_client
    assert client._owns_client is False

@pytest.mark.anyio
async def test_close_closes_owned_client():
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key="test-secret-key",
    )

    mock_sdk_client = AsyncMock()

    with patch(
        "backend.app.llm.groq_client.AsyncGroq",
        return_value=mock_sdk_client,
    ):
        client = GroqLLMClient(settings)

    await client.close()

    mock_sdk_client.close.assert_awaited_once()

@pytest.mark.anyio
async def test_close_does_not_close_injected_client():
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key=None,
    )

    injected_client = AsyncMock()
    client = GroqLLMClient(settings, client=injected_client)

    await client.close()

    injected_client.close.assert_not_awaited()

def create_mock_completion(
    content="PlacementDesk AI response",
    model="openai/gpt-oss-20b",
):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        model=model,
        usage=SimpleNamespace(
            prompt_tokens=25,
            completion_tokens=40,
        ),
    )

def create_mock_groq_error(error_type):
    """Create a realistic Groq SDK exception for testing."""

    request = httpx.Request(
        "POST", 
        "https://api.groq.com/openai/v1/chat/completions",
    )

    if error_type is APITimeoutError:
        return APITimeoutError(request=request)

    if error_type is APIConnectionError:
        return APIConnectionError(
            message="Connection failed",
            request=request,
        )

    status_code = {
        AuthenticationError: 401,
        RateLimitError: 429,
        APIStatusError: 503,
    }

    response = httpx.Response(
        status_code=status_code[error_type],
        request=request,
    )

    return error_type(
        "Mock Groq API error",
        response=response,
        body=None,
    )


@pytest.mark.anyio
async def test_generate_returns_normalized_llm_response():
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key=None,
    )

    mock_sdk_client = AsyncMock()
    mock_sdk_client.chat.completions.create.return_value = (
        create_mock_completion()
    )

    client = GroqLLMClient(settings, client=mock_sdk_client)

    request = LLMRequest(
        messages=[
            LLMMessage(
                role="system",
                content="You are a placement assistant.",
            ),
            LLMMessage(
                role="user",
                content="Explain RAG.",
            ),
        ],
        temperature=0.2,
        max_completion_tokens=500,
    )

    response = await client.generate(request)

    assert response.content == "PlacementDesk AI response"
    assert response.provider == "groq"
    assert response.model == "openai/gpt-oss-20b"
    assert response.input_tokens == 25
    assert response.output_tokens == 40
    assert response.finish_reason == "stop"

    mock_sdk_client.chat.completions.create.assert_awaited_once_with(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": "You are a placement assistant.",
            },
            {
                "role": "user",
                "content": "Explain RAG.",
            },
        ],
        temperature=0.2,
        max_completion_tokens=500,
    )


@pytest.mark.anyio
async def test_generate_supports_structured_output():
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key=None,
    )

    mock_sdk_client = AsyncMock()
    mock_sdk_client.chat.completions.create.return_value = (
        create_mock_completion('{"answer": "RAG uses retrieval."}')
    )

    client = GroqLLMClient(settings, client=mock_sdk_client)

    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
        },
        "required": ["answer"],
        "additionalProperties": False,
    }

    request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="Explain RAG in JSON.",
            )
        ],
        response_schema=schema,
        schema_name="rag_answer",
        strict=True,
    )

    response = await client.generate(request)

    assert response.content == '{"answer": "RAG uses retrieval."}'

    call_kwargs = (
        mock_sdk_client.chat.completions.create.call_args.kwargs
    )

    assert call_kwargs["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "rag_answer",
            "schema": schema,
            "strict": True,
        },
    }


@pytest.mark.anyio
async def test_generate_omits_optional_parameters_when_not_provided():
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key=None,
    )

    mock_sdk_client = AsyncMock()
    mock_sdk_client.chat.completions.create.return_value = (
        create_mock_completion()
    )

    client = GroqLLMClient(settings, client=mock_sdk_client)

    request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="What is an embedding?",
            )
        ]
    )

    await client.generate(request)

    call_kwargs = (
        mock_sdk_client.chat.completions.create.call_args.kwargs
    )

    assert "temperature" not in call_kwargs
    assert "max_completion_tokens" not in call_kwargs
    assert "response_format" not in call_kwargs


@pytest.mark.anyio
async def test_generate_raises_error_when_no_choices_returned():
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key=None,
    )

    mock_sdk_client = AsyncMock()
    mock_sdk_client.chat.completions.create.return_value = (
        SimpleNamespace(choices=[], model="openai/gpt-oss-20b", usage=None)
    )

    client = GroqLLMClient(settings, client=mock_sdk_client)

    request = LLMRequest(
        messages=[
            LLMMessage(role="user", content="Explain RAG.")
        ]
    )

    with pytest.raises(LLMResponseError, match="without any choices"):
        await client.generate(request)


@pytest.mark.anyio
async def test_generate_raises_error_when_response_content_is_empty():
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key=None,
    )

    mock_sdk_client = AsyncMock()
    mock_sdk_client.chat.completions.create.return_value = (
        create_mock_completion(content="   ")
    )

    client = GroqLLMClient(settings, client=mock_sdk_client)

    request = LLMRequest(
        messages=[
            LLMMessage(role="user", content="Explain RAG.")
        ]
    )

    with pytest.raises(LLMResponseError, match="empty or invalid"):
        await client.generate(request)

@pytest.mark.anyio
async def test_generate_uses_fallback_model_when_model_is_missing():
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key=None,
    )

    mock_sdk_client = AsyncMock()
    mock_sdk_client.chat.completions.create.return_value = (
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="RAG retrieves relevant context."
                    ),
                    finish_reason=None,
                )
            ],
            model=None,
            usage=None,
        )
    )

    client = GroqLLMClient(settings, client=mock_sdk_client)

    request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="Explain RAG.",
            )
        ]
    )

    response = await client.generate(request)

    assert response.model == settings.model
    assert response.input_tokens is None
    assert response.output_tokens is None
    assert response.finish_reason is None


@pytest.mark.anyio
async def test_generate_raises_error_when_message_is_missing():
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key=None,
    )

    mock_sdk_client = AsyncMock()
    mock_sdk_client.chat.completions.create.return_value = (
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=None,
                    finish_reason="stop",
                )
            ],
            model=settings.model,
            usage=None,
        )
    )

    client = GroqLLMClient(settings, client=mock_sdk_client)

    request = LLMRequest(
        messages=[
            LLMMessage(role="user", content="Explain RAG.")
        ]
    )

    with pytest.raises(LLMResponseError, match="without a message"):
        await client.generate(request)


@pytest.mark.anyio
async def test_generate_handles_invalid_token_usage():
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key=None,
    )

    mock_sdk_client = AsyncMock()
    mock_sdk_client.chat.completions.create.return_value = (
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="RAG retrieves relevant context."
                    ),
                    finish_reason="stop",
                )
            ],
            model=settings.model,
            usage=SimpleNamespace(
                prompt_tokens=-10,
                completion_tokens="invalid",
            ),
        )
    )

    client = GroqLLMClient(settings, client=mock_sdk_client)

    request = LLMRequest(
        messages=[
            LLMMessage(role="user", content="Explain RAG.")
        ]
    )

    response = await client.generate(request)

    assert response.input_tokens is None
    assert response.output_tokens is None

@pytest.mark.anyio
@pytest.mark.parametrize(
    ("groq_error_type", "expected_exception"),
    [
        (AuthenticationError, LLMAuthenticationError),
        (RateLimitError, LLMRateLimitError),
        (APITimeoutError, LLMTimeoutError),
        (APIConnectionError, LLMProviderError),
        (APIStatusError, LLMProviderError),
    ],
)
async def test_generate_maps_groq_errors_to_provider_exceptions(
    groq_error_type,
    expected_exception,
):
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key=None,
    )

    groq_error = create_mock_groq_error(groq_error_type)

    mock_sdk_client = AsyncMock()
    mock_sdk_client.chat.completions.create.side_effect = groq_error

    client = GroqLLMClient(settings, client=mock_sdk_client)

    request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="Explain RAG.",
            )
        ]
    )

    with pytest.raises(expected_exception) as exc_info:
        await client.generate(request)

    # Verify the original Groq exception is preserved.
    assert exc_info.value.__cause__ is groq_error

    # Verify the SDK request was attempted exactly once.
    mock_sdk_client.chat.completions.create.assert_awaited_once()