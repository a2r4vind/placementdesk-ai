from typing import Protocol, runtime_checkable

from backend.app.llm.schemas import LLMRequest, LLMResponse

@runtime_checkable
class LLMClient(Protocol):
    """
    Provider-independent interface for asynchronous
    Large Language Model (LLM) generation.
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

    async def close(self) -> None:
        """
        Release provider client resources.
        """
        ...
