import time
from typing import Any

from backend.app.evaluation.answer_metrics import evaluate_answer
from backend.app.evaluation.retrieval_metrics import evaluate_retrieval
from backend.app.evaluation.schemas import (
    EvaluationCase,
    EvaluationCaseResult,
    EvaluationDataset,
    EvaluationRun,
)
from backend.app.llm.schemas import LLMRequest, LLMResponse
from backend.app.rag.pipeline import RAGPipeline
from backend.app.retrieval.retriever import RetrievalPipeline


class _TimedRetriever:
    """Transparent retrieval wrapper that records latency and results."""

    def __init__(self, retriever: RetrievalPipeline):
        self.retriever = retriever
        self.last_latency_ms = 0.0
        self.last_results = []

    def reset(self) -> None:
        self.last_latency_ms = 0.0
        self.last_results = []

    def retrieve(self, query: str, top_k: int = 5):
        start = time.perf_counter()

        try:
            results = self.retriever.retrieve(
                query=query,
                top_k=top_k,
            )
            self.last_results = results
            return results

        finally:
            self.last_latency_ms = (
                time.perf_counter() - start
            ) * 1000.0


class _TimedLLMClient:
    """Transparent LLM wrapper that records latency and usage."""

    def __init__(self, llm_client: Any):
        self.llm_client = llm_client
        self.last_latency_ms = None
        self.last_response = None

    def reset(self) -> None:
        self.last_latency_ms = None
        self.last_response = None

    async def generate(self, request: LLMRequest) -> LLMResponse:
        start = time.perf_counter()

        try:
            response = await self.llm_client.generate(request)
            self.last_response = response
            return response

        finally:
            self.last_latency_ms = (
                time.perf_counter() - start
            ) * 1000.0

    async def close(self) -> None:
        await self.llm_client.close()


class EvaluationRunner:
    """Run a versioned dataset against the existing RAG architecture."""

    def __init__(
        self,
        retriever: RetrievalPipeline,
        rag_pipeline: RAGPipeline | None = None,
    ):
        self.timed_retriever = _TimedRetriever(retriever)

        self.rag_pipeline = None
        self.timed_llm = None

        if rag_pipeline is not None:
            self.timed_llm = _TimedLLMClient(
                rag_pipeline.llm_client
            )

            # Reuse existing RAG components and behavior.
            # Only the retrieval and LLM dependencies are wrapped.
            self.rag_pipeline = RAGPipeline(
                retriever=self.timed_retriever,
                llm_client=self.timed_llm,
                context_builder=rag_pipeline.context_builder,
                prompt_builder=rag_pipeline.prompt_builder,
                citation_validator=rag_pipeline.citation_validator,
            )

    async def evaluate(
        self,
        dataset: EvaluationDataset,
        top_k: int = 5,
    ) -> EvaluationRun:
        """Execute all dataset cases and return measured results."""

        if not isinstance(dataset, EvaluationDataset):
            raise TypeError(
                "dataset must be an EvaluationDataset instance."
            )

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        case_results = []

        for case in dataset.cases:
            self.timed_retriever.reset()

            if self.timed_llm is not None:
                self.timed_llm.reset()

            response = None

            if self.rag_pipeline is not None:
                response = await self.rag_pipeline.run(
                    query=case.query,
                    top_k=top_k,
                )

            else:
                self.timed_retriever.retrieve(
                    query=case.query,
                    top_k=top_k,
                )

            retrieved_chunk_ids = [
                result.chunk.chunk_id
                for result in self.timed_retriever.last_results
            ]

            retrieval_metrics = None

            # Retrieval relevance is measured only for answerable
            # questions with manually annotated relevant chunks.
            if case.answerable:
                retrieval_metrics = evaluate_retrieval(
                    retrieved_chunk_ids=retrieved_chunk_ids,
                    relevant_chunk_ids=case.relevant_chunk_ids,
                    k=top_k,
                )

            answer_metrics = None
            abstained = None

            generation_latency_ms = None
            input_tokens = None
            output_tokens = None

            if response is not None:
                abstained = response.abstained

                if case.answerable:
                    answer_metrics = evaluate_answer(
                        answer=response.answer,
                        predicted_citation_ids=[
                            citation.citation_id
                            for citation in response.citations
                        ],
                        expected_facts=case.expected_facts,
                        expected_citation_ids=(
                            case.expected_citation_ids
                        ),
                    )

                generation_latency_ms = (
                    self.timed_llm.last_latency_ms
                )

                llm_response = self.timed_llm.last_response

                if llm_response is not None:
                    input_tokens = llm_response.input_tokens
                    output_tokens = llm_response.output_tokens

            case_results.append(
                EvaluationCaseResult(
                    case_id=case.id,
                    retrieved_chunk_ids=retrieved_chunk_ids,
                    retrieval_metrics=retrieval_metrics,
                    answer_metrics=answer_metrics,
                    abstained=abstained,
                    retrieval_latency_ms=(
                        self.timed_retriever.last_latency_ms
                    ),
                    generation_latency_ms=generation_latency_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    response=response,
                    retrieval_scores=[
                        float(result.score)
                        for result in self.timed_retriever.last_results
                    ],
                )
            )

        return EvaluationRun(
            dataset_name=dataset.dataset_name,
            dataset_version=dataset.dataset_version,
            top_k=top_k,
            results=case_results,
        )
