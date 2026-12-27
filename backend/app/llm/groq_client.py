from groq import (
    AsyncGroq,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from backend.app.llm.config import LLMSettings
from backend.app.llm.exceptions import (
    LLMAuthenticationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
)
from backend.app.llm.schemas import LLMRequest, LLMResponse


class GroqLLMClient:
    """Manages the lifecycle of an asynchronous Groq SDK client."""

    def __init__(
            self,
            settings: LLMSettings,
            *,
            client: AsyncGroq | None = None,
    ) -> None:
        if settings.provider != "groq":
            raise ValueError(
                "GroqLLMClient requires settings.provider='groq'."
            )

        self._settings = settings
        self._owns_client = client is None

        if client is not None:
            # An injected client is externally managed.
            self._client = client
            return

        if settings.api_key is None:
            raise LLMAuthenticationError(
                "A Groq API key is required to initialize the Groq client."
            )

        self._client = AsyncGroq(
            api_key=settings.api_key.get_secret_value(),
            timeout=settings.timeout_seconds,
            max_retries=settings.max_retries,
        )

    async def close(self) -> None:
        """Close the SDK client if this class created and own it."""
        if self._owns_client:
            await self._client.close()

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a completion using the configured Groq model."""

        # Convert provider-independent message into the SDK format.
        messages = [
            {
                "role": message.role,
                "content": message.content,
            }
            for message in request.messages
        ]

        # Build the request using the configured model.
        completion_params = {
            "model": self._settings.model,
            "messages": messages,
        }

        # Include optional generation parameters only when provided.
        if request.temperature is not None:
            completion_params["temperature"] = request.temperature

        if request.max_completion_tokens is not None:
            completion_params["max_completion_tokens"] = (
                request.max_completion_tokens
            )

        # Request structured JSON output when a schema is supplied.
        if request.response_schema is not None:
            completion_params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": request.schema_name or "structured_response",
                    "schema": request.response_schema,
                    "strict": request.strict,
                },
            }

        # Make the asynchronous API request.
        try:
            completion = await self._client.chat.completions.create(
                **completion_params
            )

        except AuthenticationError as exc:
            raise LLMAuthenticationError(
                "Groq authentication failed. Check the configured API key."
            ) from exc

        except RateLimitError as exc:
            raise LLMRateLimitError(
                "Groq rate limit exceeded."
            ) from exc

        except APITimeoutError as exc:
            raise LLMTimeoutError(
                "Groq request timed out."
            ) from exc

        except APIConnectionError as exc:
            raise LLMProviderError(
                "Unable to connect to the Groq API."
            ) from exc

        except APIStatusError as exc:
            raise LLMProviderError(
                f"Groq API returned an HTTP error (status {exc.status_code})."
            ) from exc

        # Normalize the provider response.
        return self._normalize_response(completion)

    def _normalize_response(self, completion) -> LLMResponse:
        """Convert a Groq completion into the provider-independent response."""

        choices = getattr(completion, "choices", None)

        if not choices:
            raise LLMResponseError(
                "Groq returned a completion without any choices."
            )

        choice = choices[0]
        message = getattr(choice, "message", None)

        if message is None:
            raise LLMResponseError(
                "Groq returned a choice without a message."
            )

        content = getattr(message, "content", None)

        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError(
                "Groq returned an empty or invalid response."
            )

        # Extract usage information when available.
        usage = getattr(completion, "usage", None)

        input_tokens = (
            getattr(usage, "prompt_tokens", None)
            if usage is not None
            else None
        )

        output_tokens = (
            getattr(usage, "completion_tokens", None)
            if usage is not None
            else None
        )

        # Keep only valid, non-negative integer token counts.
        if (
            not isinstance(input_tokens, int)
            or isinstance(input_tokens, bool)
            or input_tokens < 0
        ):
            input_tokens = None

        if (
            not isinstance(output_tokens, int)
            or isinstance(output_tokens, bool)
            or output_tokens < 0
        ):
            output_tokens = None

        # Use the configured model if the response doesn't identify one.
        response_model = getattr(completion, "model", None)

        if not isinstance(response_model, str) or not response_model.strip():
            response_model = self._settings.model

        return LLMResponse(
            content=content,
            provider="groq",
            model=response_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason=getattr(choice, "finish_reason", None),
        )

'''
### Why this separation matters

`generate()` now has two responsibilities:

1. Construct and execute the provider-specific API request.
2. Delegate the response conversion to `_normalize_response()`.

This makes response normalization independently testable and easier to reuse if we add more response-handling logic later.
'''