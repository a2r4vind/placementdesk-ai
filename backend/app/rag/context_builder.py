
from backend.app.rag.schemas import ContextItem, RAGContext
from backend.app.retrieval.schemas import RetrievalResult


class ContextBuilder:
    """Build a validated RAG context from retrieval results."""

    def build(
        self,
        results: list[RetrievalResult],
    ) -> RAGContext:
        """Convert ranked retrieval results into a structured RAG context.

        Args:
            results: Ranked retrieval results returned by RetrievalPipeline.

        Returns:
            A validated RAGContext containing the retrieved evidence.

        Raises:
            TypeError: If results is not a list or contains invalid objects.
            pydantic.
            ValidationError: If the retrieved metadata is invalid.
        """

        if not isinstance(results, list):
            raise TypeError("results must be a list of RetrievalResult objects.")

        if not all(
            isinstance(result, RetrievalResult)
            for result in results
        ):
            raise TypeError(
                "All items in results must be RetrievalResult instances."
            )

        context_items = [
            ContextItem(
                citation_id=result.chunk.chunk_id,
                chunk_id=result.chunk.chunk_id,
                source_filename=result.chunk.source_filename,
                document_id=result.chunk.document_id,
                document_version=result.chunk.document_version,
                page_number=result.chunk.page_number,
                text=result.chunk.text,
                score=result.score,
            )
            for result in results
        ]

        return RAGContext(items=context_items)
