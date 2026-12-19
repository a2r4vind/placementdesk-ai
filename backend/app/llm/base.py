from typing import Protocol, runtime_checkable

from backend.app.llm.schemas import LLMRequest, LLMResponse

@runtime_checkable
class LLMClient(Protocol):
    """
    Provider-independent interface for asynchronous
    Large Language Model (LLM) generation.

    Any provider implementation that exposes a compatible 
    generate() method can satisfy this protocol.
    """

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """
        Generate a response using the configured LLM provider.

        Args:
            request (LLMRequest): Provider-independent generation request.

        Returns:
            Normalized LLMResponse containing generated content and provider metadata.
        """

        ...