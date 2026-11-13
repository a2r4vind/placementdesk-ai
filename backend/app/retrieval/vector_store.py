from pathlib import Path
import json

import numpy as np

from backend.app.embeddings.schemas import EmbeddingRecord
from backend.app.ingestion.schemas import DocumentChunk
from backend.app.retrieval.schemas import RetrievalResult
from backend.app.retrieval.similarity import cosine_similarity

class LocalVectorStore:
    """
    Lightweight in-memory vector store.

    Stores document chunks alongside their embedding vectors.
    Supports local persistence and similarity-based retrieval.
    """

    def __init__(self):
        self._records: list[EmbeddingRecord] = []
        self._embeddings: np.ndarray  | None = None
        self._embedding_dimension: int | None = None

    def add(self, records: list[EmbeddingRecord]) -> None:
        """
        Add a batch of embedding records to the vector store.

        Validates the complete batch before modifying the store.
        """

        if not records:
            raise ValueError("Records cannot be empty.")

        # Validate record types.
        if not all(isinstance(record, EmbeddingRecord) for record in records):
            raise TypeError("All records must be EmbeddingRecord instances.")

        # Extract chunk IDs.
        incoming_chunk_ids = [
            record.chunk.chunk_id for record in records
        ]

        # Rejects duplicates within the incomming batch.
        if len(incoming_chunk_ids) != len(set(incoming_chunk_ids)):
            raise ValueError("Duplicate chunk IDs found in incoming records.")

        # Rejects duplicates against existing records.
        existing_chunk_ids = {
            record.chunk.chunk_id for record in self._records
        }

        if existing_chunk_ids.intersection(incoming_chunk_ids):
            raise ValueError("Some chunk IDs already exist in the vector store.")

        # Validate embedding dimensions.
        dimensions = {
            record.embedding.shape[0] for record in records
        }

        if len(dimensions) != 1:
            raise ValueError("All embeddings must have the same dimension.")

        incoming_dimension = dimensions.pop()

        if (
            self._embedding_dimension is not None
            and incoming_dimension != self._embedding_dimension
        ):
            raise ValueError(
                "Embedding dimension does not match the vectore store."
            )

        # Validate vector values and norms.
        for record in records:
            if not np.isfinite(record.embedding).all():
                raise ValueError("Embedding contains non-finite values.")

            if np.linalg.norm(record.embedding) == 0:
                raise ValueError("Zero embeddings cannot be added.")

        # Ensure each document has only one version in the store.
        document_versions = {
            record.chunk.document_id: record.chunk.document_version
            for record in self._records
        }

        for record in records:
            document_id = record.chunk.document_id
            document_version = record.chunk.document_version

            existing_version = document_versions.get(document_id)

            if (
                existing_version is not None
                and existing_version != document_version
            ):
                raise ValueError(
                    f"Document '{document_id}' already exists with a "
                    "different version. Use replace_document() instead."
                )

            document_versions[document_id] = document_version

        # Build the new embedding matrix before madifying the store.
        incoming_embeddings = np.stack(
            [record.embedding for record in records]
        ).astype(np.float32)

        if self._embeddings is None:
            updated_embeddings = incoming_embeddings
        else:
            updated_embeddings = np.vstack(
                [self._embeddings, incoming_embeddings]
            )

        updated_records = self._records + records

        # Update the store only after all validation succeeds.
        self._records = updated_records
        self._embeddings = updated_embeddings
        self._embedding_dimension = incoming_dimension

    def delete_document(self, document_id: str) -> int:
        """
        Delete all chunks belonging to a document.

        Returns the number of records deleted.
        """

        if not document_id:
            raise ValueError("Document ID cannot be empty.")

        matching_indices = [
            index
            for index, record in enumerate(self._records)
            if record.chunk.document_id == document_id
        ]

        if not matching_indices:
            return 0

        matching_indices = set(matching_indices)

        remaining_records = [
            record
            for index, record in enumerate(self._records)
            if index not in matching_indices
        ]

        if remaining_records:
            remaining_embeddings = np.stack(
                [record.embedding for record in remaining_records]
            ).astype(np.float32)

        else:
            remaining_embeddings = None

        # Update the store after preparing the new state.
        self._records = remaining_records
        self._embeddings = remaining_embeddings

        # Reset dimension when the store becomes empty.
        if not remaining_records:
            self._embedding_dimension = None

        return len(matching_indices)

    def replace_document(
            self,
            document_id: str,
            records: list[EmbeddingRecord],
    ) -> None:
        """
        Replace all existing chunks for a document with new records.

        Validates the complete replacement before modifying the store.
        """

        if not document_id:
            raise ValueError("Document ID cannot be empty.")

        if not records:
            raise ValueError("Replacement records cannot be empty.")

        # Confirm the document currently exists.
        if not any(
            record.chunk.document_id == document_id
            for record in self._records
        ):
            raise ValueError(
                f"Document '{document_id}' does not exist in the vectore store."
            )

        # Validate record types.
        if not all(
            isinstance(record, EmbeddingRecord)
            for record in records
        ):
            raise TypeError(
                "All records must be EmbeddingRecord instances."
            )

        # Every incoming record must belong to the target document.
        if any(
            record.chunk.document_id != document_id
            for record in records
        ):
            raise ValueError(
                "All replacement records must belong to the specified document."
            )

        # A replacement batch must contain only one document version.
        versions = {
            record.chunk.document_version for record in records
        }

        if len(versions) != 1:
            raise ValueError(
                "Replacement records must have the same document version."
            )

        # Reject duplicate chunk IDs withing the replacement batch.
        incoming_chunk_ids = [
            record.chunk.chunk_id for record in records
        ]

        if len(incoming_chunk_ids) != len(set(incoming_chunk_ids)):
            raise ValueError(
                "Duplicate chunk IDs found in replacement records."
            )

        # Indentify records belonging to other documents.
        remaining_records = [
            record
            for record in self._records
            if record.chunk.document_id != document_id
        ]

        # New chunk IDs must not collide with other documents.
        remaining_chunk_ids = {
            record.chunk.chunk_id for record in remaining_records
        }

        if remaining_chunk_ids.intersection(incoming_chunk_ids):
            raise ValueError(
                "Some replacement chunk IDs already belong to other documents."
            )

        # Validate embedding dimensions.
        dimensions = {
            record.embedding.shape[0] for record in records
        }

        if len(dimensions) != 1:
            raise ValueError(
                "All replacement embeddings must have the same dimension."
            )

        incoming_dimension = dimensions.pop()
        
        if (
            self._embedding_dimension is not None
            and incoming_dimension != self._embedding_dimension
        ):
            raise ValueError(
                "Replacement embedding dimension does not match the vector store."
            )

        # Validate vector values.
        for record in records:
            if not np.isfinite(record.embedding).all():
                raise ValueError(
                    "Replacement embedding contains non-finite values."
                )

            if np.linalg.norm(record.embedding) == 0:
                raise ValueError(
                    "Zero embeddings cannot be used for replacement."
                )

        # Preserve other documents and append the replacement records.
        updated_records = remaining_records + records

        updated_embeddings = np.stack(
            [record.embedding for record in updated_records]
        ).astype(np.float32)

        # Commit the replacement only after every validation succeeds.
        self._records = updated_records
        self._embeddings = updated_embeddings
        self._embedding_dimension = incoming_dimension

    def save(self, directory: str | Path) -> None:
        """
        Persist embeddings and document metadata to disk.
        """

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        embeddings_path = directory / "embeddings.npy"
        metadata_path = directory / "metadata.json"

        embeddings_temp_path = directory / "embeddings.npy.tmp"
        metadata_temp_path = directory / "metadata.json.tmp"

        # Prepare the embedding matrix.
        if self._embeddings is None:
            embeddings = np.empty((0,0), dtype=np.float32)
        else:
            embeddings = self._embeddings

        # Prepare the document metadata.
        metadata = {
            "format_version": 1,
            "embedding_dimension": self._embedding_dimension,
            "record_count": len(self._records),
            "records": [
                {
                    "chunk_id": record.chunk.chunk_id,
                    "document_id": record.chunk.document_id,
                    "document_version": record.chunk.document_version,
                    "source_filename": record.chunk.source_filename,
                    "page_number": record.chunk.page_number,
                    "chunk_index": record.chunk.chunk_index,
                    "start_char": record.chunk.start_char,
                    "end_char": record.chunk.end_char,
                    "text": record.chunk.text,
                }
                for record in self._records
            ],
        }

        try:
            # Write embeddings to a temporary file.
            with embeddings_temp_path.open("wb") as file:
                np.save(file, embeddings, allow_pickle=False)

            # Write metadata to a temporary file.
            with metadata_temp_path.open("w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=4, ensure_ascii=False)

            # Replace the saved files after both temporary writes succeed.
            metadata_temp_path.replace(metadata_path)
            embeddings_temp_path.replace(embeddings_path)

        finally:
            # Clean up temporary files if they remain.
            embeddings_temp_path.unlink(missing_ok=True)
            metadata_temp_path.unlink(missing_ok=True)
    @classmethod
    def load(cls, directory: str | Path) -> "LocalVectorStore":
        """
        Load embeddings and document metadata from disk.
        """

        directory = Path(directory)

        embeddings_path = directory / "embeddings.npy"
        metadata_path = directory / "metadata.json"

        # check that both the files exist.
        if not embeddings_path.is_file():
            raise FileNotFoundError(
                f"Embedding file not found: {embeddings_path}"
            )

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Metadata file not found: {metadata_path}"
            )

        # Load metadata.
        try:
            with metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
        except json.JSONDecodeError as exc:
            raise ValueError("Metadata file contains invalid JSON.") from exc

        if not isinstance(metadata, dict):
            raise ValueError("Metadata must be a JSON object.")

        format_version =  metadata.get("format_version")

        # Validate metadata format.
        if (
            not isinstance(format_version, int)
            or isinstance(format_version, bool)
            or format_version != 1
        ):
            raise ValueError("Unsupported metadata format version.")

        required_fields = {
            "embedding_dimension",
            "record_count",
            "records",
        }

        if not required_fields.issubset(metadata):
            raise ValueError("Metadata is missing required fields.")

        records_metadata = metadata["records"]
        record_count = metadata["record_count"]
        embedding_dimension = metadata["embedding_dimension"]

        if not isinstance(records_metadata, list):
            raise ValueError("Metadata records must be a list.")

        if (
            not isinstance(record_count, int)
            or isinstance(record_count, bool)
            or record_count < 0
        ):
            raise ValueError("Metadata record count must be non-negative integer.")

        if record_count != len(records_metadata):
            raise ValueError("Metadata record count does not match records list.")

        # Load embeddings without enabling pickle deserialization
        try:
            embeddings = np.load(
                embeddings_path,
                allow_pickle=False,
            )

        except (ValueError, OSError, EOFError) as exc:
            raise ValueError("Embedding file is invalid or corrupted.") from exc

        # Validate embedding matrix.
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D matrix.")

        if embeddings.dtype != np.float32:
            raise ValueError("Embeddings must have float32 dtype.")

        if embeddings.shape[0] != record_count:
            raise ValueError("Embedding count does not match metadata record count.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain non-finite values.")

        # Validate empty and populated store dimensions.
        if record_count == 0:
            if embedding_dimension is not None:
                raise ValueError(
                    "Empty store must have a null embedding dimension."
                )

            if embeddings.shape != (0,0):
                raise ValueError(
                    "Empty store must have an embedding matrix of shape (0,0)."
                )
        else:
            if (
                not isinstance(embedding_dimension, int)
                or isinstance(embedding_dimension, bool)
                or embedding_dimension <= 0
            ):
                raise ValueError("Invalid embedding dimension in metadata.")

            if embeddings.shape[1] != embedding_dimension:
                raise ValueError(
                    "Embedding dimension does not match metadata."
                )

            if np.any(np.linalg.norm(embeddings, axis=1) == 0):
                raise ValueError("Embeddings contain zero vectors.")

        # Reconstruct document chunks and embedding records.
        reconstructed_records = []
        seen_chunk_ids = set()

        required_record_fields = {
            "chunk_id",
            "document_id",
            "document_version",
            "source_filename",
            "page_number",
            "chunk_index",
            "start_char",
            "end_char",
            "text",
        }

        for item in records_metadata:
            if not isinstance(item, dict):
                raise ValueError("Each metadata record must be a JSON object.")

            if not required_record_fields.issubset(item):
                raise ValueError("A metadata record is missing required fields.")

            chunk_id = item["chunk_id"]

            if not isinstance(chunk_id, str) or not chunk_id:
                raise ValueError("Chunk ID must be a non-empty string.")

            if chunk_id in seen_chunk_ids:
                raise ValueError("Duplicate chunk IDs found in metadata.")

            seen_chunk_ids.add(chunk_id)

            string_fields = (
                "document_id",
                "document_version",
                "source_filename",
                "text",
            )

            if any(
                not isinstance(item[field], str) or not item[field]
                for field in string_fields
            ):
                raise ValueError("Document metadata string fields must be non-empty.")

            integer_fields = (
                "page_number",
                "chunk_index",
                "start_char",
                "end_char",
            )

            if any(
                not isinstance(item[field], int) or isinstance(item[field], bool)
                for field in integer_fields
            ):
                raise ValueError("Document metadata positions must be integers.")

            if (
                item["page_number"] < 1
                or item["chunk_index"] < 0
                or item["start_char"] < 0
                or item["end_char"] < item["start_char"]
            ):
                raise ValueError("Document metadata contains invalid positions.")

            try:
                chunk = DocumentChunk(
                    chunk_id=item["chunk_id"],
                    document_id=item["document_id"],
                    document_version=item["document_version"],
                    source_filename=item["source_filename"],
                    page_number=item["page_number"],
                    chunk_index=item["chunk_index"],
                    start_char=item["start_char"],
                    end_char=item["end_char"],
                    text=item["text"],
                )

                record = EmbeddingRecord(
                    chunk=chunk,
                    embedding=embeddings[len(reconstructed_records)],
                )

            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Invalid document metadata or embedding record."
                ) from exc

            reconstructed_records.append(record)

        # Validate document version consistency.
        document_versions = {}
        for record in reconstructed_records:
            document_id = record.chunk.document_id
            document_version = record.chunk.document_version

            if (
                document_id in document_versions
                and document_versions[document_id] != document_version
            ):
                raise ValueError(
                    "Metadata contains multiple versions of the same document."
                )

            document_versions[document_id] = document_version

        # Construct the restored store.
        store = cls()

        store._records = reconstructed_records

        if record_count > 0:
            store._embeddings = embeddings.copy()
            store._embedding_dimension = embedding_dimension

        return store

    def search(
            self,
            query_vector: np.ndarray,
            top_k: int = 5,
    ) -> list[RetrievalResult]:
        """
        Retrieve the most similar document chunks for a query embedding.

        Args:
            query_vector: A 1D query embedding.
            top_k: Maximum number of results to return.

        Returns:
            A list of RetrievalResult objects sorted by descending cosine similarity.

        Raises:
            TypeError: If top_k is not an integer.
            ValueError: If top_k is not positive or the query vector is invalid or has an incompatible dimension.
        """

        # Validate top_k.
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # An empty store has nothing to search.
        if not self._records:
            return []

        # Ensure the embedding matrix is available.
        if self._embeddings is None:
            raise ValueError("Embedding matrix is not initialized.")

        # Calculate cosine similarity between the query and all stored vectors.
        scores = cosine_similarity(
            query_vector,
            self._embeddings,
        )

        # Rank results by descending similarity.
        # Stable sorting preserves insertion order for equal scores.
        ranked_indices = np.argsort(-scores, kind="stable")[:top_k]

        # Constructed retrieval results.
        results = [
            RetrievalResult(
                chunk=self._records[int(index)].chunk,
                score=float(scores[index]),
            )
            for index in ranked_indices
        ]

        return results