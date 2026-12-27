from unittest.mock import AsyncMock, Mock

from fastapi.testclient import TestClient

from backend.app import main


def test_llm_client_initialization_and_shutdown(monkeypatch):
    settings = Mock()
    mock_llm_client = Mock()
    mock_llm_client.close = AsyncMock()

    mock_settings = Mock(return_value=settings)
    mock_create_client = Mock(return_value=mock_llm_client)

    monkeypatch.setattr(main, "LLMSettings", mock_settings)
    monkeypatch.setattr(
        main,
        "create_llm_client",
        mock_create_client,
    )

    with TestClient(main.app) as test_client:
        mock_settings.assert_called_once_with()

        mock_create_client.assert_called_once_with(settings)

        assert (
            test_client.app.state.llm_client
            is mock_llm_client
        )

    mock_llm_client.close.assert_awaited_once_with()


def test_existing_endpoints_still_work(monkeypatch):
    mock_llm_client = Mock()
    mock_llm_client.close = AsyncMock()

    monkeypatch.setattr(
        main,
        "LLMSettings",
        Mock(),
    )

    monkeypatch.setattr(
        main,
        "create_llm_client",
        Mock(return_value=mock_llm_client),
    )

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

    mock_llm_client.close.assert_awaited_once_with()