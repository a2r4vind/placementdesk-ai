import pytest

from backend.app.llm.base import LLMClient
from backend.app.llm.schemas import LLMRequest, LLMResponse

class MockLLMClient:
    """
    Mock provider used to test the LLMClient contract.
    """

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """
        Mock implementation of the generate() method.

        Args:
            request (LLMRequest): Provider-independent generation request.

        Returns:
            Normalized LLMResponse containing generated content and provider metadata.
        """

        return LLMResponse(
            content="Students must satisfy the eligibility criteria.",
            provider="mock",
            model="mock_model",
            input_tokens=50,
            output_tokens=20,
            finish_reason="stop",
        )

    async def close(self) -> None:
        pass

def test_mock_client_satisfies_llm_protocol():
    client = MockLLMClient()

    assert isinstance(client, LLMClient)

@pytest.mark.anyio
async def test_generate_returns_llm_response():
    client = MockLLMClient()

    request = LLMRequest(
        messages=[
            {
                "role": "user",
                "content": "What are the eligibility criteria?"
            }
        ]
    )

    response = await client.generate(request)

    assert isinstance(response, LLMResponse)
    assert response.content == (
        "Students must satisfy the eligibility criteria."
    )
    assert response.provider == "mock"
    assert response.model == "mock_model"

@pytest.mark.anyio
async def test_generate_preserves_token_usage():
    client = MockLLMClient()

    request = LLMRequest(
        messages=[
            {
                "role": "user",
                "content": "Explain the placement policy."
            }
        ]
    )

    response = await client.generate(request)

    assert response.input_tokens == 50
    assert response.output_tokens == 20
    assert response.finish_reason == "stop"

def test_protocol_does_not_require_inheritance():
    client = MockLLMClient()

    # MockLLMClient does not explicitly inherit from LLMClient.
    assert LLMClient not in MockLLMClient.__mro__

    # It still satisfies the protocol structurally.
    assert isinstance(client, LLMClient)