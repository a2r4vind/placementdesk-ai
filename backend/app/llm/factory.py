
from backend.app.llm.base import LLMClient
from backend.app.llm.config import LLMSettings
from backend.app.llm.groq_client import GroqLLMClient


def create_llm_client(settings: LLMSettings) -> LLMClient:
    """
    Create an LLM client based on the configured provider.

    Args:
        settings: Provider-independent LLM configuration.

    Returns:
        An implementation of the LLMClient protocol.

    Raises:
        NotImplementedError: If the configured provider is not implemented.
    """

    if settings.provider == "groq":
        return GroqLLMClient(settings)

    raise NotImplementedError(
        f"LLM provider '{settings.provider}' is not implemented yet."
    )
