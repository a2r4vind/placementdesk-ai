import json
from unittest.mock import AsyncMock, Mock

import pytest

from backend.app.ingestion.schemas import DocumentChunk
from backend.app.llm.schemas import LLMRequest, LLMResponse
from backend.app.rag.citation_validator import CitationValidator
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.pipeline import RAGPipeline
from backend.app.rag.prompt_builder import PromptBuilder
from backend.app.retrieval.schemas import RetrievalResult


@pytest.fixture
def retrieval_results():
    """Provide realistic retrieval results for integration tests."""

    chunk_1 = DocumentChunk(
        chunk_id="chunk_001",
        source_filename="placement_policy.pdf",
        document_id="doc_001",
        document_version="v1",
        page_number=2,
        chunk_index=0,
        start_char=0,
        end_char=100,
        text=(
            "Students must complete the placement registration "
            "process before participating in campus placements."
        ),
    )

    chunk_2 = DocumentChunk(
        chunk_id="chunk_002",
        source_filename="placement_policy.pdf",
        document_id="doc_001",
        document_version="v1",
        page_number=3,
        chunk_index=1,
        start_char=100,
        end_char=200,
        text=(
            "Students must maintain an updated resume "
            "and submit it through the placement portal."
        ),
    )

    return [
        RetrievalResult(chunk=chunk_1, score=0.92),
        RetrievalResult(chunk=chunk_2, score=0.87),
    ]


def make_integration_pipeline(retrieval_results, llm_content):
    """
    Build the RAG pipeline using real RAG components.

    Retrieval and LLM generation are controlled test boundaries.
    """

    retriever = Mock()
    retriever.retrieve.return_value = retrieval_results

    llm_client = Mock()
    llm_client.generate = AsyncMock(
        return_value=LLMResponse(
            content=llm_content,
            provider="groq",
            model="test-model",
        )
    )

    pipeline = RAGPipeline(
        retriever=retriever,
        llm_client=llm_client,
        context_builder=ContextBuilder(),
        prompt_builder=PromptBuilder(),
        citation_validator=CitationValidator(),
    )

    return pipeline, retriever, llm_client


@pytest.mark.anyio
async def test_end_to_end_rag_flow_with_valid_citations(
    retrieval_results,
):
    """Verify the complete successful RAG orchestration flow."""

    llm_content = json.dumps(
        {
            "answer": (
                "Students must complete placement registration "
                "and maintain an updated resume."
            ),
            "citation_ids": ["chunk_001", "chunk_002"],
            "abstain": False,
        }
    )

    pipeline, retriever, llm_client = make_integration_pipeline(
        retrieval_results,
        llm_content,
    )

    query = "What are the placement registration requirements?"

    response = await pipeline.run(query=query, top_k=2)

    # Verify retrieval was invoked correctly.
    retriever.retrieve.assert_called_once_with(
        query=query,
        top_k=2,
    )

    # Verify the actual LLM request was generated.
    llm_client.generate.assert_awaited_once()

    llm_request = llm_client.generate.await_args.args[0]

    assert isinstance(llm_request, LLMRequest)
    assert len(llm_request.messages) > 0
    assert any(
        query in message.content
        for message in llm_request.messages
    )

    # Verify final answer.
    assert response.abstained is False
    assert response.answer == (
        "Students must complete placement registration "
        "and maintain an updated resume."
    )

    # Verify citation metadata and ordering.
    assert len(response.citations) == 2

    assert response.citations[0].citation_id == "chunk_001"
    assert response.citations[0].source_filename == (
        "placement_policy.pdf"
    )
    assert response.citations[0].document_id == "doc_001"
    assert response.citations[0].page_number == 2

    assert response.citations[1].citation_id == "chunk_002"
    assert response.citations[1].source_filename == (
        "placement_policy.pdf"
    )
    assert response.citations[1].page_number == 3


@pytest.mark.anyio
async def test_end_to_end_rag_flow_abstains_without_evidence():
    """Verify empty retrieval prevents unnecessary LLM generation."""

    pipeline, retriever, llm_client = make_integration_pipeline(
        retrieval_results=[],
        llm_content="",
    )

    response = await pipeline.run(
        query="What is the placement registration deadline?"
    )

    retriever.retrieve.assert_called_once()

    llm_client.generate.assert_not_awaited()

    assert response.abstained is True
    assert response.answer == RAGPipeline.ABSTENTION_MESSAGE
    assert response.citations == []


@pytest.mark.anyio
async def test_end_to_end_rag_flow_rejects_invalid_citations(
    retrieval_results,
):
    """Verify invalid generated citations produce safe abstention."""

    llm_content = json.dumps(
        {
            "answer": "The registration deadline is 30 September.",
            "citation_ids": ["unknown_chunk"],
            "abstain": False,
        }
    )

    pipeline, retriever, llm_client = make_integration_pipeline(
        retrieval_results,
        llm_content,
    )

    response = await pipeline.run(
        query="What is the placement registration deadline?"
    )

    retriever.retrieve.assert_called_once()

    llm_client.generate.assert_awaited_once()

    assert response.abstained is True
    assert response.answer == RAGPipeline.ABSTENTION_MESSAGE
    assert response.citations == []
