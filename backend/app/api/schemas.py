from pydantic import BaseModel, ConfigDict, Field, field_validator


class QueryRequest(BaseModel):
    """Validated request for the RAG query endpoint."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, strict=True)
    top_k: int = Field(default=5, ge=1, le=20, strict=True)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query cannot be empty or whitespace.")

        return value.strip()
