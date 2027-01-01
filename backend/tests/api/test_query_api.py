from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.app.api.dependencies import get_rag_pipeline
from backend.app.api.routes import router
from backend.app.llm.exceptions import (
    LLMAuthenticationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
)
from backend.app.main import (
    llm_provider_error_handler,
    rag_response_error_handler,
)
from backend.app.rag.exceptions import RAGResponseError
from backend.app.rag.pipeline import RAGPipeline
from backend.app.rag.schemas import RAGResponse


@pytest.fixture
def api_app():
    app = FastAPI()

    app.include_router(router)

    app.add_exception_handler(
        RAGResponseError,
        rag_response_error_handler,
    )

    app.add_exception_handler(
        LLMProviderError,
        llm_provider_error_handler,
    )

    return app


@pytest.fixture
def mock_rag_pipeline(api_app):
    pipeline = AsyncMock(spec=RAGPipeline)

    pipeline.run.return_value = RAGResponse(
        answer="Students must meet the eligibility criteria.",
        citations=[],
        abstained=False,
    )

    api_app.dependency_overrides[get_rag_pipeline] = (
        lambda: pipeline
    )

    yield pipeline

    api_app.dependency_overrides.clear()


def test_query_endpoint_returns_successful_response(
    api_app,
    mock_rag_pipeline,
):
    with TestClient(api_app) as client:
        response = client.post(
            "/api/v1/query",
            json={
                "query": "What are the eligibility criteria?",
            },
        )

    assert response.status_code == 200

    assert response.json() == {
        "answer": "Students must meet the eligibility criteria.",
        "citations": [],
        "abstained": False,
    }

    mock_rag_pipeline.run.assert_awaited_once_with(
        query="What are the eligibility criteria?",
        top_k=5,
    )


def test_query_endpoint_passes_custom_top_k(
    api_app,
    mock_rag_pipeline,
):
    with TestClient(api_app) as client:
        response = client.post(
            "/api/v1/query",
            json={
                "query": "What are the eligibility criteria?",
                "top_k": 3,
            },
        )

    assert response.status_code == 200

    mock_rag_pipeline.run.assert_awaited_once_with(
        query="What are the eligibility criteria?",
        top_k=3,
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": "\n\t"},
        {"query": "Valid query", "top_k": 0},
        {"query": "Valid query", "top_k": 21},
        {"query": "Valid query", "top_k": 2.5},
        {"query": "Valid query", "top_k": "5"},
        {
            "query": "Valid query",
            "unexpected": "field",
        },
    ],
)
def test_query_endpoint_rejects_invalid_requests(
    api_app,
    mock_rag_pipeline,
    payload,
):
    with TestClient(api_app) as client:
        response = client.post(
            "/api/v1/query",
            json=payload,
        )

    assert response.status_code == 422

    mock_rag_pipeline.run.assert_not_awaited()


def test_query_endpoint_returns_rag_abstention(
    api_app,
    mock_rag_pipeline,
):
    mock_rag_pipeline.run.return_value = RAGResponse(
        answer=RAGPipeline.ABSTENTION_MESSAGE,
        citations=[],
        abstained=True,
    )

    with TestClient(api_app) as client:
        response = client.post(
            "/api/v1/query",
            json={
                "query": "What is the placement deadline?",
            },
        )

    assert response.status_code == 200

    assert response.json()["abstained"] is True
    assert response.json()["citations"] == []


def test_rag_response_error_maps_to_502(
    api_app,
    mock_rag_pipeline,
):
    mock_rag_pipeline.run.side_effect = RAGResponseError(
        "Invalid generated answer."
    )

    with TestClient(api_app) as client:
        response = client.post(
            "/api/v1/query",
            json={"query": "What are the eligibility criteria?"},
        )

    assert response.status_code == 502
    assert response.json()["error"] == "rag_response_error"


@pytest.mark.parametrize(
    ("exception", "expected_status", "expected_error"),
    [
        (
            LLMAuthenticationError("Authentication failed."),
            502,
            "llm_provider_error",
        ),
        (
            LLMRateLimitError("Rate limit exceeded."),
            503,
            "llm_rate_limit",
        ),
        (
            LLMTimeoutError("Request timed out."),
            504,
            "llm_timeout",
        ),
        (
            LLMResponseError("Invalid provider response."),
            502,
            "llm_provider_error",
        ),
        (
            LLMProviderError("Provider unavailable."),
            502,
            "llm_provider_error",
        ),
    ],
)
def test_llm_provider_errors_map_to_http_responses(
    api_app,
    mock_rag_pipeline,
    exception,
    expected_status,
    expected_error,
):
    mock_rag_pipeline.run.side_effect = exception

    with TestClient(api_app) as client:
        response = client.post(
            "/api/v1/query",
            json={"query": "What are the eligibility criteria?"},
        )

    assert response.status_code == expected_status
    assert response.json()["error"] == expected_error

    # Provider exception details must not leak to API consumers.
    assert "Authentication failed." not in response.text
    assert "Rate limit exceeded." not in response.text
    assert "Request timed out." not in response.text
    assert "Invalid provider response." not in response.text
    assert "Provider unavailable." not in response.text
