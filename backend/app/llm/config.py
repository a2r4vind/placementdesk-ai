from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["groq", "gemini", "ollama", "openai"]

class LLMSettings(BaseSettings):
    """
    Provider-independent configuration for LLM integration.

    Values can be supplied via environment variables or a local .env file.
    """

    model_config = SettingsConfigDict(
        env_prefix="LLM_",
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    provider: LLMProvider = "groq"

    model: str = Field(
        default="openai/gpt-oss-20b",
        min_length=1,
    )

    api_key: SecretStr | None = None

    timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        validation_alias="LLM_TIMEOUT",
    )

    max_retries: int = Field(
        default=2,
        ge=0,
    )

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Model identifier cannot be empty.")

        return value