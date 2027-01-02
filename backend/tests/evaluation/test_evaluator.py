import json
from unittest.mock import AsyncMock, Mock

import pytest

from backend.app.evaluation.evaluator import EvaluationRunner
from backend.app.evaluation.schemas import (
    EvaluationCase,
    EvaluationDataset,
)
from backend.app.ingestion.schemas import DocumentChunk
from backend.app.llm.schemas import LLMResponse
from backend.app.rag.citation_validator import CitationValidator
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.pipeline import RAGPipeline
from backend.app.rag.prompt_builder import PromptBuilder
from backend.app.retrieval.schemas import RetrievalResult


@pytest.fixture
def sample_chunk():
    return DocumentChunk(
        chunk_id="chunk-1",
        source_filename="placement.pdf",
        document_id="doc-1",
        document_version="v1",
        page_number=1,
        chunk_index=0,
        start_char=0,
        end_char=100,
        text="The minimum eligibility requirement is 70%.",
    )


@pytest.fixture
def dataset():
    return EvaluationDataset(
        dataset_name="test_dataset",
        dataset_version="1.0",
        cases=[
            EvaluationCase(
                id="Q1",
                query="What is the eligibility percentage?",
                answerable=True,
                relevant_chunk_ids=["chunk-1"],
                expected_answer="The requirement is 70%.",
                expected_facts=["70%"],
                expected_citation_ids=["chunk-1"],
            )
        ],
    )


def test_retrieval_only_evaluation(
    sample_chunk,
    dataset,
):
    retriever = Mock()

    retriever.retrieve.return_value = [
        RetrievalResult(
            chunk=sample_chunk,
            score=0.95,
        )
    ]

    runner = EvaluationRunner(retriever=retriever)

    import asyncio

    run = asyncio.run(
        runner.evaluate(dataset, top_k=3)
    )

    assert len(run.results) == 1

    result = run.results[0]

    assert result.retrieved_chunk_ids == ["chunk-1"]
    assert result.retrieval_metrics.precision_at_k == pytest.approx(
        1 / 3
    )
    assert result.retrieval_metrics.recall_at_k == 1.0

    assert result.response is None
    assert result.abstained is None
    assert result.generation_latency_ms is None

    retriever.retrieve.assert_called_once_with(
        query="What is the eligibility percentage?",
        top_k=3,
    )


@pytest.mark.anyio
async def test_full_rag_evaluation(
    sample_chunk,
    dataset,
):
    retriever = Mock()

    retriever.retrieve.return_value = [
        RetrievalResult(
            chunk=sample_chunk,
            score=0.95,
        )
    ]

    llm_client = Mock()

    llm_client.generate = AsyncMock(
        return_value=LLMResponse(
            content=json.dumps(
                {
                    "answer": "The minimum eligibility requirement is 70%.",
                    "citation_ids": ["chunk-1"],
                    "abstain": False,
                }
            ),
            provider="groq",
            model="test-model",
            input_tokens=100,
            output_tokens=30,
            finish_reason="stop",
        )
    )

    original_pipeline = RAGPipeline(
        retriever=retriever,
        llm_client=llm_client,
        context_builder=ContextBuilder(),
        prompt_builder=PromptBuilder(),
        citation_validator=CitationValidator(),
    )

    runner = EvaluationRunner(
        retriever=retriever,
        rag_pipeline=original_pipeline,
    )

    run = await runner.evaluate(
        dataset,
        top_k=3,
    )

    result = run.results[0]

    assert result.abstained is False

    assert result.answer_metrics.fact_coverage == 1.0
    assert result.answer_metrics.citation_precision == 1.0
    assert result.answer_metrics.citation_recall == 1.0

    assert result.input_tokens == 100
    assert result.output_tokens == 30

    assert result.retrieval_latency_ms >= 0
    assert result.generation_latency_ms >= 0

    retriever.retrieve.assert_called_once()
    llm_client.generate.assert_awaited_once()


def test_runner_rejects_invalid_top_k(dataset):
    runner = EvaluationRunner(retriever=Mock())

    import asyncio

    with pytest.raises(ValueError, match="positive integer"):
        asyncio.run(
            runner.evaluate(dataset, top_k=0)
        )


def test_runner_rejects_invalid_dataset():
    runner = EvaluationRunner(retriever=Mock())

    import asyncio

    with pytest.raises(TypeError, match="EvaluationDataset"):
        asyncio.run(
            runner.evaluate({}, top_k=5)
        )
