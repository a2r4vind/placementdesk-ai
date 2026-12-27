import pytest
from backend.app.llm.base import LLMClient
from backend.app.llm.config import LLMSettings
from backend.app.llm.schemas import (
    LLMMessage,
    LLMRequest,
    LLMResponse,
)

class MockLLMClient:
    """
    Mock provider for testing LLM component integration.
    """
    def __init__(self, settings: LLMSettings):
        self.provider = settings.provider
        self.model = settings.model

    async def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            content="Students must meet the eligibility criteria.",
            provider=self.provider,
            model=self.model,
            input_tokens=40,
            output_tokens=12,
            finish_reason="stop",
        )

    async def close(self) -> None:
        pass

def test_llm_settings_and_client_initialization():
    settings = LLMSettings(_env_file=None)
    client = MockLLMClient(settings)

    assert isinstance(client, LLMClient)
    assert client.provider == settings.provider
    assert client.model == settings.model

@pytest.mark.anyio
async def test_llm_components_work_together():
    # 1. Load provider-independent settings.
    settings = LLMSettings(_env_file=None)

    # 2. Initialize the mock provider.
    client = MockLLMClient(settings)

    # 3. Construct a standardized request.
    request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="What are the eligibility criteria?",
            )
        ]
    )

    # 4. Generate a response.
    response = await client.generate(request)

    # 5. Verify the normalized response.
    assert isinstance(response, LLMResponse)
    assert response.content
    assert response.provider == settings.provider
    assert response.model == settings.model
    assert response.input_tokens == 40
    assert response.output_tokens == 12
    assert response.finish_reason == "stop"