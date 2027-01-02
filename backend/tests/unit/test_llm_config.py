import pytest 
from pydantic import SecretStr, ValidationError

from backend.app.llm.config import LLMSettings

def test_default_settings(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)


    settings = LLMSettings(_env_file=None)

    assert settings.provider == "groq"
    assert settings.model == "openai/gpt-oss-20b"
    assert settings.api_key is None
    assert settings.timeout_seconds == 30.0
    assert settings.max_retries == 2

def test_environment_variables_override_defaults(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "llama3.1")
    monkeypatch.setenv("LLM_TIMEOUT", "60.0")
    monkeypatch.setenv("LLM_MAX_RETRIES", "5")

    settings = LLMSettings(_env_file=None)

    assert settings.provider == "ollama"
    assert settings.model == "llama3.1"
    assert settings.timeout_seconds == 60.0
    assert settings.max_retries == 5

def test_api_key_can_be_set(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-secret-key")

    settings = LLMSettings(_env_file=None)

    assert isinstance(settings.api_key, SecretStr)
    assert settings.api_key.get_secret_value() == "test-secret-key"
    assert "test-secret-key" not in str(settings.api_key)
    assert "test-secret-key" not in repr(settings.api_key)

def test_missing_api_key_does_not_prevent_initialization(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    settings = LLMSettings(_env_file=None)

    assert settings.api_key is None

def test_invalid_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "invalid-provider")

    with pytest.raises(ValidationError):
        LLMSettings(_env_file=None)

@pytest.mark.parametrize("timeout", ["0", "-1"])
def test_invalid_timeout_is_rejected(monkeypatch, timeout):
    monkeypatch.setenv("LLM_TIMEOUT", timeout)

    with pytest.raises(ValidationError):
        LLMSettings(_env_file=None)

def test_negative_retry_count_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_MAX_RETRIES", "-1")

    with pytest.raises(ValidationError):
        LLMSettings(_env_file=None)

def test_empty_model_indentifier_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", " ")

    with pytest.raises(ValidationError):
        LLMSettings(_env_file=None)

