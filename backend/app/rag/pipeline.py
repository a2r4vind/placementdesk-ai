import json

from pydantic import ValidationError

from backend.app.llm.base import LLMClient
from backend.app.llm.schemas import LLMResponse
from backend.app.rag.citation_validator import CitationValidator
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.exceptions import RAGResponseError
from backend.app.rag.prompt_builder import PromptBuilder
from backend.app.rag.schemas import (
    GeneratedAnswer,
    RAGCitation,
    RAGContext,
    RAGResponse,
)
from backend.app.retrieval.retriever import RetrievalPipeline


class RAGPipeline:
    """Orchestrate retrieval, LLM generation, and citation validation."""

    ABSTENTION_MESSAGE = (
        "I don't have enough relevant information in the available "
        "documents to answer this question."
    )

    def __init__(
        self,
        retriever: RetrievalPipeline,
        llm_client: LLMClient,
        context_builder: ContextBuilder,
        prompt_builder: PromptBuilder,
        citation_validator: CitationValidator,
    ) -> None:
        """Initialize the RAG pipeline using dependency injection."""

        self.retriever = retriever
        self.llm_client = llm_client
        self.context_builder = context_builder
        self.prompt_builder = prompt_builder
        self.citation_validator = citation_validator

    async def run(
        self,
        query: str,
        top_k: int = 5,
    ) -> RAGResponse:
        """Execute the complete RAG workflow for a user query.

        Args:
            query: Natural-language question.
            top_k: Maximum number of retrieval results.

        Returns:
            RAGResponse containing the answer, citations, and
            abstention status.

        Raises:
            TypeError: If query is not a string.
            ValueError: If query is empty or whitespace.
            RAGResponseError: If the generated LLM response is
                malformed or does not match GeneratedAnswer.
            Exception: Retrieval and LLM provider errors propagate.
        """

        if not isinstance(query, str):
            raise TypeError("query must be a string.")

        if not query.strip():
            raise ValueError("query cannot be empty or whitespace.")

        # Step 1: Retrieve relevant document chunks.
        retrieval_results = self.retriever.retrieve(
            query=query,
            top_k=top_k,
        )

        # Step 2: Abstain immediately if no evidence is available.
        # Do not invoke the LLM with an empty context.
        if not retrieval_results:
            return self._build_abstention_response()

        # Step 3: Build the structured RAG context.
        context = self.context_builder.build(retrieval_results)

        # Defensive check in case a custom ContextBuilder returns
        # an empty context despite non-empty retrieval results.
        if not context.items:
            return self._build_abstention_response()

        # Step 4: Build the structured LLM request.
        llm_request = self.prompt_builder.build(
            query=query,
            context=context,
        )

        # Step 5: Generate an answer asynchronously.
        # Provider exceptions intentionally propagate unchanged.
        llm_response = await self.llm_client.generate(llm_request)

        if not isinstance(llm_response, LLMResponse):
            raise RAGResponseError(
                "LLM client returned an invalid response type."
            )

        # Step 6: Parse and validate the structured LLM output.
        generated_answer = self._parse_generated_answer(
            llm_response.content
        )

        # Step 7: Validate citation references.
        validation_result = self.citation_validator.validate(
            answer=generated_answer,
            context=context,
        )

        # Step 8: Safely abstain if any citation is invalid.
        # Never return a partially trusted generated answer.
        # Never return an answer containing unverified citations.
        if not validation_result.valid:
            return self._build_abstention_response()

        # Normalize explicit LLM abstentions.
        if validation_result.answer.abstain:
            return self._build_abstention_response()

        # Step 9: Build the final response.
        return self._build_response(
            answer=validation_result.answer,
            context=context,
        )

    @staticmethod
    def _parse_generated_answer(content: str) -> GeneratedAnswer:
        """Parse and validate JSON returned by the LLM."""

        if not isinstance(content, str):
            raise RAGResponseError(
                "LLM response content must be a string."
            )

        try:
            parsed_content = json.loads(content)
            return GeneratedAnswer.model_validate(parsed_content)

        except (json.JSONDecodeError, ValidationError) as exc:
            raise RAGResponseError(
                "LLM response is not a valid structured RAG answer."
            ) from exc

    @staticmethod
    def _build_response(
        answer: GeneratedAnswer,
        context: RAGContext,
    ) -> RAGResponse:
        """Construct the final RAG response with citation metadata."""

        context_by_citation_id = {
            item.citation_id: item for item in context.items
        }

        citations = [
            RAGCitation(
                citation_id=citation_id,
                source_filename=context_by_citation_id[
                    citation_id
                ].source_filename,
                document_id=context_by_citation_id[
                    citation_id
                ].document_id,
                document_version=context_by_citation_id[
                    citation_id
                ].document_version,
                page_number=context_by_citation_id[
                    citation_id
                ].page_number,
            )
            for citation_id in answer.citation_ids
        ]

        return RAGResponse(
            answer=answer.answer,
            citations=citations,
            abstained=answer.abstain,
        )

    @classmethod
    def _build_abstention_response(cls) -> RAGResponse:
        """Build a safe response when sufficient evidence is unavailable."""

        return RAGResponse(
            answer=cls.ABSTENTION_MESSAGE,
            citations=[],
            abstained=True,
        )
