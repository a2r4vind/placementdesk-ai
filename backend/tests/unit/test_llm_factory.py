
from unittest.mock import patch

import pytest

from backend.app.llm.config import LLMSettings
from backend.app.llm.factory import create_llm_client
from backend.app.llm.groq_client import GroqLLMClient


def test_factory_creates_groq_client():
    settings = LLMSettings(
        _env_file=None,
        provider="groq",
        api_key="test-secret-key",
    )

    with patch(
        "backend.app.llm.factory.GroqLLMClient"
    ) as mock_groq_client:
        client = create_llm_client(settings)

    mock_groq_client.assert_called_once_with(settings)
    assert client is mock_groq_client.return_value


@pytest.mark.parametrize(
    "provider",
    ["gemini", "ollama", "openai"],
)
def test_factory_rejects_unimplemented_providers(provider):
    settings = LLMSettings(
        _env_file=None,
        provider=provider,
    )

    with pytest.raises(
        NotImplementedError,
        match=f"LLM provider '{provider}' is not implemented yet.",
    ):
        create_llm_client(settings)
