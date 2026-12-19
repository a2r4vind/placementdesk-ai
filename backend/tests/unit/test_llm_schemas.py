import pytest
from pydantic import ValidationError

from backend.app.llm.schemas import ( LLMMessage, LLMRequest, LLMResponse )

def test_llm_message_creation():
    message = LLMMessage(
        role="user",
        content="What is the minimum CGPA requirement?",
    )

    assert message.role == "user"
    assert message.content == "What is the minimum CGPA requirement?"

def test_llm_message_rejects_invalid_role():
    with pytest.raises(ValidationError):
        LLMMessage(
            role="developer",
            content="You are a helpful assistant.",
        )

@pytest.mark.parametrize("content", ["", " ", "\n\t"])
def test_llm_message_rejects_empty_content(content):
    with pytest.raises(ValidationError):
        LLMMessage(
            role="user",
            content=content
        )

def test_llm_request_creation():
    request = LLMRequest(
        messages=[
            LLMMessage(
                role="system",
                content="Answer using the supplied evidence.",
            ),
            LLMMessage(
                role="user",
                content="What is the eligibility criteria?",
            ),
        ],
        temperature=0.2,
        max_completion_tokens=500,
    )

    assert len(request.messages) == 2
    assert request.temperature == 0.2
    assert request.max_completion_tokens == 500
    assert request.response_schema is None
    assert request.strict is False

def test_llm_request_supports_structured_output():
    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "citation_ids": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["answer", "citation_ids"],
    }

    request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="Answer the question using the evidence.",
            )
        ],
        response_schema=schema,
        schema_name="placement_answer",
        strict=True,
    )

    assert request.response_schema == schema
    assert request.schema_name == "placement_answer"
    assert request.strict is True

def test_llm_request_rejects_empty_messages():
    with pytest.raises(ValidationError):
        LLMRequest(messages=[])

def test_llm_request_rejects_negative_temperature():
    with pytest.raises(ValidationError):
        LLMRequest(
            messages=[
                LLMMessage(role="user", content="Hello")
            ],
            temperature=-0.1
        )

def test_llm_request_rejects_non_positive_max_tokens():
    with pytest.raises(ValidationError):
        LLMRequest(
            messages=[
                LLMMessage(role="user", content="Hello")
            ],
            max_completion_tokens=0
        )

def test_llm_response_creation():
    response = LLMResponse(
        content="Students must meet the stated CGPA requirement.",
        provider="groq",
        model="example-model",
        input_tokens=120,
        output_tokens=35,
        finish_reason="stop",
    )

    assert response.provider == "groq"
    assert response.model == "example-model"
    assert response.input_tokens == 120
    assert response.output_tokens == 35
    assert response.finish_reason == "stop"


def test_llm_response_allows_missing_usage_information():
    response = LLMResponse(
        content="Generated response.",
        provider="ollama",
        model="local-model",
    )

    assert response.input_tokens is None
    assert response.output_tokens is None
    assert response.finish_reason is None


def test_llm_response_rejects_negative_token_usage():
    with pytest.raises(ValidationError):
        LLMResponse(
            content="Generated response.",
            provider="groq",
            model="example-model",
            input_tokens=-1,
        )