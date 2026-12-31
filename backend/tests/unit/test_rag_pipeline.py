import json
from unittest.mock import AsyncMock, Mock

import pytest

from backend.app.llm.exceptions import LLMRateLimitError
from backend.app.llm.schemas import LLMResponse
from backend.app.rag.citation_validator import CitationValidator
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.exceptions import RAGResponseError
from backend.app.rag.pipeline import RAGPipeline
from backend.app.rag.prompt_builder import PromptBuilder
from backend.app.rag.schemas import RAGResponse, RAGContext, ContextItem
from backend.app.ingestion.schemas import DocumentChunk
from backend.app.retrieval.schemas import RetrievalResult


@pytest.fixture
def retrieval_results():
    chunk_1 = DocumentChunk(
        chunk_id="chunk_001",
        source_filename="placement_policy.pdf",
        document_id="doc_001",
        document_version="v1",
        page_number=1,
        chunk_index=0,
        start_char=0,
        end_char=100,
        text="Students must meet the eligibility criteria.",
    )

    chunk_2 = DocumentChunk(
        chunk_id="chunk_002",
        source_filename="placement_policy.pdf",
        document_id="doc_001",
        document_version="v1",
        page_number=2,
        chunk_index=1,
        start_char=100,
        end_char=200,
        text="Students must complete the registration process.",
    )

    return [
        RetrievalResult(chunk=chunk_1, score=0.95),
        RetrievalResult(chunk=chunk_2, score=0.88),
    ]


def make_pipeline(retrieval_results, llm_content=None):
    retriever = Mock()
    retriever.retrieve.return_value = retrieval_results

    llm_client = AsyncMock()

    if llm_content is not None:
        llm_client.generate.return_value = LLMResponse(
            content=llm_content,
            provider="groq",
            model="test-model",
            input_tokens=100,
            output_tokens=50,
            finish_reason="stop",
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
async def test_run_returns_valid_answer_with_citations(retrieval_results):
    llm_content = json.dumps(
        {
            "answer": "Students must meet the eligibility criteria.",
            "citation_ids": ["chunk_001"],
            "abstain": False,
        }
    )

    pipeline, retriever, llm_client = make_pipeline(
        retrieval_results,
        llm_content,
    )

    result = await pipeline.run("What are the eligibility criteria?")

    assert isinstance(result, RAGResponse)
    assert result.answer == (
        "Students must meet the eligibility criteria."
    )
    assert result.abstained is False
    assert len(result.citations) == 1

    citation = result.citations[0]

    assert citation.citation_id == "chunk_001"
    assert citation.source_filename == "placement_policy.pdf"
    assert citation.document_id == "doc_001"
    assert citation.document_version == "v1"
    assert citation.page_number == 1

    retriever.retrieve.assert_called_once_with(
        query="What are the eligibility criteria?",
        top_k=5,
    )
    llm_client.generate.assert_awaited_once()


@pytest.mark.anyio
async def test_run_preserves_multiple_valid_citations(retrieval_results):
    llm_content = json.dumps(
        {
            "answer": "Students must meet the criteria and register.",
            "citation_ids": ["chunk_002", "chunk_001"],
            "abstain": False,
        }
    )

    pipeline, _, _ = make_pipeline(retrieval_results, llm_content)

    result = await pipeline.run("What must students do?")

    assert result.abstained is False
    assert [
        citation.citation_id for citation in result.citations
    ] == ["chunk_002", "chunk_001"]

    assert result.citations[0].page_number == 2
    assert result.citations[1].page_number == 1


@pytest.mark.anyio
async def test_run_returns_llm_abstention(retrieval_results):
    llm_content = json.dumps(
        {
            "answer": "The supplied evidence is insufficient.",
            "citation_ids": [],
            "abstain": True,
        }
    )

    pipeline, _, llm_client = make_pipeline(
        retrieval_results,
        llm_content,
    )

    result = await pipeline.run("What is the placement deadline?")

    assert result.answer == RAGPipeline.ABSTENTION_MESSAGE
    assert result.citations == []
    assert result.abstained is True
    llm_client.generate.assert_awaited_once()


@pytest.mark.anyio
async def test_run_abstains_when_retrieval_is_empty():
    pipeline, retriever, llm_client = make_pipeline(
        retrieval_results=[]
    )

    result = await pipeline.run("What are the eligibility criteria?")

    assert result.abstained is True
    assert result.citations == []
    assert result.answer == pipeline.ABSTENTION_MESSAGE

    retriever.retrieve.assert_called_once()
    llm_client.generate.assert_not_awaited()


@pytest.mark.anyio
async def test_run_abstains_when_context_builder_returns_empty_context():
    retriever = Mock()
    retriever.retrieve.return_value = [object()]

    context_builder = Mock()
    context_builder.build.return_value = RAGContext(items=[])

    llm_client = AsyncMock()

    pipeline = RAGPipeline(
        retriever=retriever,
        llm_client=llm_client,
        context_builder=context_builder,
        prompt_builder=PromptBuilder(),
        citation_validator=CitationValidator(),
    )

    result = await pipeline.run("What are the eligibility criteria?")

    assert result.abstained is True
    assert result.citations == []
    assert result.answer == pipeline.ABSTENTION_MESSAGE
    llm_client.generate.assert_not_awaited()


@pytest.mark.anyio
async def test_run_abstains_when_generated_citation_is_invalid(
    retrieval_results,
):
    llm_content = json.dumps(
        {
            "answer": "The eligibility requirement is 70%.",
            "citation_ids": ["chunk_999"],
            "abstain": False,
        }
    )

    pipeline, _, llm_client = make_pipeline(
        retrieval_results,
        llm_content,
    )

    result = await pipeline.run("What is the eligibility requirement?")

    assert result.abstained is True
    assert result.answer == pipeline.ABSTENTION_MESSAGE
    assert result.citations == []
    llm_client.generate.assert_awaited_once()


@pytest.mark.anyio
async def test_run_abstains_when_one_of_multiple_citations_is_invalid(
    retrieval_results,
):
    llm_content = json.dumps(
        {
            "answer": "Students must meet the criteria and register.",
            "citation_ids": ["chunk_001", "chunk_999"],
            "abstain": False,
        }
    )

    pipeline, _, _ = make_pipeline(retrieval_results, llm_content)

    result = await pipeline.run("What must students do?")

    assert result.abstained is True
    assert result.citations == []
    assert result.answer == pipeline.ABSTENTION_MESSAGE


@pytest.mark.anyio
async def test_run_accepts_answer_without_citations(retrieval_results):
    llm_content = json.dumps(
        {
            "answer": "A general answer without citations.",
            "citation_ids": [],
            "abstain": False,
        }
    )

    pipeline, _, _ = make_pipeline(retrieval_results, llm_content)

    result = await pipeline.run("Give a general answer.")

    assert result.answer == "A general answer without citations."
    assert result.citations == []
    assert result.abstained is False


@pytest.mark.anyio
async def test_run_accepts_generated_answer_with_default_fields(
    retrieval_results,
):
    llm_content = json.dumps(
        {
            "answer": "Students must complete the registration process."
        }
    )

    pipeline, _, _ = make_pipeline(retrieval_results, llm_content)

    result = await pipeline.run("What is the registration process?")

    assert result.abstained is False
    assert result.answer == (
        "Students must complete the registration process."
    )
    assert result.citations == []


@pytest.mark.anyio
async def test_run_raises_error_for_malformed_json(retrieval_results):
    pipeline, _, _ = make_pipeline(
        retrieval_results,
        '{"answer": "Incomplete JSON"',
    )

    with pytest.raises(
        RAGResponseError,
        match="not a valid structured RAG answer",
    ):
        await pipeline.run("What are the eligibility criteria?")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "llm_content",
    [
        # Invalid citation structure: string instead of list.
        json.dumps(
            {
                "answer": "Invalid citation structure.",
                "citation_ids": "chunk_001",
                "abstain": False,
            }
        ),

        # Empty answer.
        json.dumps(
            {
                "answer": "",
                "citation_ids": [],
                "abstain": False,
            }
        ),

        # Unexpected extra field.
        json.dumps(
            {
                "answer": "Unexpected extra field.",
                "citation_ids": [],
                "abstain": False,
                "unexpected": "value",
            }
        ),

        # Invalid boolean value: list instead of bool.
        json.dumps(
            {
                "answer": "Wrong abstain type.",
                "citation_ids": [],
                "abstain": [],
            }
        ),
    ],
)
async def test_run_raises_error_for_invalid_generated_answer(
    retrieval_results,
    llm_content,
):
    pipeline, _, _ = make_pipeline(retrieval_results, llm_content)

    with pytest.raises(
        RAGResponseError,
        match="not a valid structured RAG answer",
    ):
        await pipeline.run("What is the registration process?")


@pytest.mark.anyio
async def test_run_propagates_llm_provider_errors(retrieval_results):
    pipeline, _, llm_client = make_pipeline(retrieval_results)

    llm_client.generate.side_effect = LLMRateLimitError(
        "Rate limit exceeded."
    )

    with pytest.raises(LLMRateLimitError, match="Rate limit exceeded"):
        await pipeline.run("What are the eligibility criteria?")


@pytest.mark.anyio
async def test_run_rejects_invalid_llm_response_type(retrieval_results):
    pipeline, _, llm_client = make_pipeline(retrieval_results)

    llm_client.generate.return_value = "invalid response"

    with pytest.raises(
        RAGResponseError,
        match="invalid response type",
    ):
        await pipeline.run("What are the eligibility criteria?")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "invalid_query",
    [
        None,
        123,
        [],
    ],
)
async def test_run_rejects_invalid_query_type(invalid_query):
    pipeline, retriever, llm_client = make_pipeline([])

    with pytest.raises(TypeError, match="query must be a string"):
        await pipeline.run(invalid_query)

    retriever.retrieve.assert_not_called()
    llm_client.generate.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "invalid_query",
    [
        "",
        "   ",
        "\n\t",
    ],
)
async def test_run_rejects_empty_query(invalid_query):
    pipeline, retriever, llm_client = make_pipeline([])

    with pytest.raises(
        ValueError,
        match="query cannot be empty or whitespace",
    ):
        await pipeline.run(invalid_query)

    retriever.retrieve.assert_not_called()
    llm_client.generate.assert_not_awaited()


@pytest.mark.anyio
async def test_run_passes_custom_top_k_to_retriever(retrieval_results):
    llm_content = json.dumps(
        {
            "answer": "Students must meet the eligibility criteria.",
            "citation_ids": ["chunk_001"],
            "abstain": False,
        }
    )

    pipeline, retriever, _ = make_pipeline(
        retrieval_results,
        llm_content,
    )

    await pipeline.run("What are the eligibility criteria?", top_k=3)

    retriever.retrieve.assert_called_once_with(
        query="What are the eligibility criteria?",
        top_k=3,
    )


@pytest.mark.anyio
async def test_run_propagates_retrieval_errors():
    pipeline, retriever, llm_client = make_pipeline([])

    retriever.retrieve.side_effect = ValueError(
        "Retrieval failed."
    )

    with pytest.raises(ValueError, match="Retrieval failed"):
        await pipeline.run("What are the eligibility criteria?")

    llm_client.generate.assert_not_awaited()


@pytest.mark.anyio
async def test_explicit_llm_abstention_returns_standardized_response():
    context = RAGContext(
        items=[
            ContextItem(
                citation_id="chunk-1",
                chunk_id="chunk-1",
                source_filename="test.pdf",
                document_id="doc-1",
                document_version="v1",
                page_number=1,
                text="Test evidence.",
                score=0.85,
            )
        ]
    )

    retriever = Mock()
    retriever.retrieve.return_value = [Mock()]

    context_builder = Mock()
    context_builder.build.return_value = context

    prompt_builder = Mock()
    prompt_builder.build.return_value = Mock()

    llm_client = Mock()
    llm_client.generate = AsyncMock(
        return_value=LLMResponse(
            content=json.dumps(
                {
                    "answer": "I cannot answer this question.",
                    "citation_ids": ["chunk-1"],
                    "abstain": True,
                }
            ),
            provider="groq",
            model="test-model",
        )
    )

    pipeline = RAGPipeline(
        retriever=retriever,
        llm_client=llm_client,
        context_builder=context_builder,
        prompt_builder=prompt_builder,
        citation_validator=CitationValidator(),
    )

    response = await pipeline.run("What does the document say?")

    assert response.abstained is True
    assert response.answer == RAGPipeline.ABSTENTION_MESSAGE
    assert response.citations == []

    llm_client.generate.assert_awaited_once()


def test_parse_generated_answer_rejects_non_string_content():

    with pytest.raises(
        RAGResponseError,
        match="content must be a string",
    ):
        RAGPipeline._parse_generated_answer(None)
