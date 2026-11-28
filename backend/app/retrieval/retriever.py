
from pathlib import Path

from backend.app.embeddings.model import EmbeddingModel
from backend.app.embeddings.schemas import EmbeddingRecord
from backend.app.ingestion.schemas import DocumentChunk
from backend.app.retrieval.schemas import RetrievalResult
from backend.app.retrieval.vector_store import LocalVectorStore


class RetrievalPipeline:
    """
    Orchestrates document indexing, query retrieval, and persistence.

    Responsibilities:
        1. Generate embeddings for document chunks.
        2. Store embedding records in LocalVectorStore.
        3. Generate embeddings for natural-language queries.
        4. Retrieve the most relevant document chunks.
        5. Save and restore the vector store.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: LocalVectorStore,
        storage_dir: str | Path,
    ) -> None:
        """
        Initialize the retrieval pipeline using dependency injection.

        Args:
            embedding_model: Initialized embedding model.
            vector_store: Vector store instance.
            storage_dir: Directory used for vector store persistence.

        Raises:
            TypeError: If the supplied dependencies or storage path
                have invalid types.
            ValueError: If the storage path is empty.
        """

        if not isinstance(storage_dir, (str, Path)):
            raise TypeError(
                "storage_dir must be a string or pathlib.Path."
            )

        if isinstance(storage_dir, str) and not storage_dir.strip():
            raise ValueError("storage_dir cannot be empty.")

        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.storage_dir = Path(storage_dir)

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        """
        Generate embeddings for document chunks and add them
        to the vector store.

        All chunk embeddings are generated in a single batch.

        Args:
            chunks: List of DocumentChunk objects.

        Returns:
            Number of chunks successfully indexed.

        Raises:
            TypeError: If chunks is not a list or contains
                invalid objects.
            ValueError: If the list is empty or the underlying
                embedding/vector-store validation fails.
        """

        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list of DocumentChunk objects.")

        if not chunks:
            raise ValueError("chunks cannot be empty.")

        if not all(isinstance(chunk, DocumentChunk) for chunk in chunks):
            raise TypeError(
                "All items in chunks must be DocumentChunk instances."
            )

        # Extract text from each document chunk.
        texts = [chunk.text for chunk in chunks]

        # Generate all embeddings in one batch.
        embeddings = self.embedding_model.encode(texts)

        # Associate each embedding with its original document chunk.
        embedding_records = [
            EmbeddingRecord(chunk=chunk, embedding=embedding)
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]

        # Add records to the vector store.
        self.vector_store.add(embedding_records)

        return len(embedding_records)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """
        Retrieve the most relevant document chunks for a query.

        Args:
            query: Natural-language search query.
            top_k: Maximum number of results to return.

        Returns:
            Ranked list of RetrievalResult objects.

        Raises:
            ValueError: If the query is invalid or top_k is invalid,
                according to the underlying component validation.
        """

        # Generate the normalized query embedding.
        query_embedding = self.embedding_model.encode_query(query)

        # Search the vector store for the most similar chunks.
        results = self.vector_store.search(
            query_vector=query_embedding,
            top_k=top_k,
        )

        return results

    def save(self) -> None:
        """
        Persist the vector store to the configured storage directory.
        """

        self.vector_store.save(self.storage_dir)

    @classmethod
    def load(
        cls,
        embedding_model: EmbeddingModel,
        storage_dir: str | Path,
    ) -> "RetrievalPipeline":
        """
        Restore a retrieval pipeline from persisted vector-store data.

        The embedding model is supplied by the caller because the
        model itself is not stored inside the vector-store directory.

        Args:
            embedding_model: Initialized embedding model.
            storage_dir: Directory containing persisted vector-store data.

        Returns:
            A RetrievalPipeline with the restored vector store.
        """

        vector_store = LocalVectorStore.load(storage_dir)

        return cls(
            embedding_model=embedding_model,
            vector_store=vector_store,
            storage_dir=storage_dir,
        )
