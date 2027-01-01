from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from backend.app import main


def mock_application_dependencies(monkeypatch):
    """Mock startup dependencies without loading external resources."""

    settings = Mock()

    mock_llm_client = Mock()
    mock_llm_client.close = AsyncMock()

    mock_embedding_model = Mock()
    mock_retriever = Mock()

    mock_settings = Mock(return_value=settings)
    mock_create_client = Mock(return_value=mock_llm_client)
    mock_create_embedding = Mock(return_value=mock_embedding_model)
    mock_load_retriever = Mock(return_value=mock_retriever)

    monkeypatch.setattr(
        main,
        "LLMSettings",
        mock_settings,
    )

    monkeypatch.setattr(
        main,
        "create_llm_client",
        mock_create_client,
    )

    monkeypatch.setattr(
        main,
        "EmbeddingModel",
        mock_create_embedding,
    )

    monkeypatch.setattr(
        main.RetrievalPipeline,
        "load",
        mock_load_retriever,
    )

    return {
        "settings": settings,
        "llm_client": mock_llm_client,
        "embedding_model": mock_embedding_model,
        "retriever": mock_retriever,
        "mock_settings": mock_settings,
        "mock_create_client": mock_create_client,
        "mock_create_embedding": mock_create_embedding,
        "mock_load_retriever": mock_load_retriever,
    }


def test_application_initializes_dependencies_and_closes_llm(
    monkeypatch,
):
    dependencies = mock_application_dependencies(monkeypatch)

    with TestClient(main.app) as client:
        dependencies["mock_settings"].assert_called_once_with()

        dependencies["mock_create_client"].assert_called_once_with(
            dependencies["settings"]
        )

        dependencies["mock_create_embedding"].assert_called_once_with()

        dependencies["mock_load_retriever"].assert_called_once_with(
            embedding_model=dependencies["embedding_model"],
            storage_dir=main.VECTOR_INDEX_DIR,
        )

        assert (
            client.app.state.llm_client
            is dependencies["llm_client"]
        )

        assert (
            client.app.state.embedding_model
            is dependencies["embedding_model"]
        )

        assert (
            client.app.state.retriever
            is dependencies["retriever"]
        )

        assert client.app.state.rag_pipeline is not None

    dependencies["llm_client"].close.assert_awaited_once_with()


def test_existing_endpoints_still_work(monkeypatch):
    dependencies = mock_application_dependencies(monkeypatch)

    with TestClient(main.app) as client:
        root_response = client.get("/")
        health_response = client.get("/health")

    assert root_response.status_code == 200

    assert root_response.json() == {
        "project": "PlacementDesk AI",
        "status": "running",
        "version": "0.1.0",
    }

    assert health_response.status_code == 200

    assert health_response.json() == {
        "status": "healthy",
        "message": "The application is running smoothly.",
    }

    dependencies["llm_client"].close.assert_awaited_once_with()


def test_llm_client_is_closed_if_startup_initialization_fails(
    monkeypatch,
):
    dependencies = mock_application_dependencies(monkeypatch)

    dependencies["mock_create_embedding"].side_effect = RuntimeError(
        "Embedding model initialization failed."
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding model initialization failed",
    ):
        with TestClient(main.app):
            pass

    dependencies["llm_client"].close.assert_awaited_once_with()