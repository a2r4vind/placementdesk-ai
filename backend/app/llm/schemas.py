from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

class LLMMessage(BaseModel):
    """A provider-independent chat message."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message content cannot be empty or whitespace.")
        return value

class LLMRequest(BaseModel):
    """Input contract for an LLM generation request."""

    model_config = ConfigDict(extra="forbid")

    messages: list[LLMMessage] = Field(min_length=1)

    # Optional structure-output configuration.
    response_schema: dict[str, Any] | None = None
    schema_name: str | None = Field(default=None, min_length=1)
    strict: bool = False

    # Optional generation parameters. Providers may apply their own defaults.
    temperature: float | None = Field(default=None, ge=0.0)
    max_completion_tokens: int | None = Field(default=None, gt=0)

class LLMResponse(BaseModel):
    """Normalized output returned by an LLM provider."""

    model_config = ConfigDict(extra="forbid")

    content: str
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)

    # Token usage may not be available from every provider.
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)

    # Examples: "stop", "length", or provider-specific finish reasons.
    finish_reason: str | None = None