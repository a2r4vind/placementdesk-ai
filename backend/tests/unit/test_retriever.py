
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from backend.app.embeddings.model import EmbeddingModel
from backend.app.embeddings.schemas import EmbeddingRecord
from backend.app.ingestion.schemas import DocumentChunk
from backend.app.retrieval.retriever import RetrievalPipeline
from backend.app.retrieval.schemas import RetrievalResult
from backend.app.retrieval.vector_store import LocalVectorStore


@pytest.fixture
def embedding_model():
    return MagicMock(spec=EmbeddingModel)


@pytest.fixture
def vector_store():
    return MagicMock(spec=LocalVectorStore)


@pytest.fixture
def storage_dir(tmp_path):
    return tmp_path / "vector_store"


@pytest.fixture
def pipeline(embedding_model, vector_store, storage_dir):
    return RetrievalPipeline(
        embedding_model=embedding_model,
        vector_store=vector_store,
        storage_dir=storage_dir,
    )


@pytest.fixture
def sample_chunks():
    return [
        DocumentChunk(
            chunk_id="chunk_1",
            source_filename="placement_policy.pdf",
            document_id="doc_1",
            document_version="v1",
            page_number=1,
            chunk_index=0,
            start_char=0,
            end_char=100,
            text="Eligibility criteria for campus placements.",
        ),
        DocumentChunk(
            chunk_id="chunk_2",
            source_filename="placement_policy.pdf",
            document_id="doc_1",
            document_version="v1",
            page_number=1,
            chunk_index=1,
            start_char=100,
            end_char=200,
            text="Students must maintain the required academic score.",
        ),
    ]


# ---------------------------------------------------------
# Initialization tests
# ---------------------------------------------------------

def test_pipeline_initialization(
    embedding_model, vector_store, storage_dir
):
    pipeline = RetrievalPipeline(
        embedding_model,
        vector_store,
        storage_dir,
    )

    assert pipeline.embedding_model is embedding_model
    assert pipeline.vector_store is vector_store
    assert pipeline.storage_dir == storage_dir


def test_pipeline_rejects_invalid_storage_dir(
    embedding_model, vector_store
):
    with pytest.raises(TypeError):
        RetrievalPipeline(
            embedding_model,
            vector_store,
            storage_dir=123,
        )


def test_pipeline_rejects_empty_storage_dir(
    embedding_model, vector_store
):
    with pytest.raises(ValueError):
        RetrievalPipeline(
            embedding_model,
            vector_store,
            storage_dir=" ",
        )


# ---------------------------------------------------------
# Indexing tests
# ---------------------------------------------------------

def test_index_chunks_success(
    pipeline,
    embedding_model,
    vector_store,
    sample_chunks,
):
    embeddings = np.array(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ],
        dtype=np.float32,
    )

    embedding_model.encode.return_value = embeddings

    indexed_count = pipeline.index_chunks(sample_chunks)

    assert indexed_count == 2

    embedding_model.encode.assert_called_once_with(
        [chunk.text for chunk in sample_chunks]
    )

    vector_store.add.assert_called_once()

    records = vector_store.add.call_args.args[0]

    assert len(records) == 2
    assert all(isinstance(record, EmbeddingRecord) for record in records)

    assert records[0].chunk is sample_chunks[0]
    assert records[1].chunk is sample_chunks[1]

    np.testing.assert_array_equal(records[0].embedding, embeddings[0])
    np.testing.assert_array_equal(records[1].embedding, embeddings[1])


def test_index_chunks_rejects_non_list(pipeline):
    with pytest.raises(TypeError):
        pipeline.index_chunks("invalid input")


def test_index_chunks_rejects_empty_list(pipeline):
    with pytest.raises(ValueError):
        pipeline.index_chunks([])


def test_index_chunks_rejects_invalid_chunk_type(pipeline):
    with pytest.raises(TypeError):
        pipeline.index_chunks(["invalid chunk"])


def test_index_chunks_does_not_add_records_when_embedding_fails(
    pipeline,
    embedding_model,
    vector_store,
    sample_chunks,
):
    embedding_model.encode.side_effect = ValueError(
        "Embedding generation failed."
    )

    with pytest.raises(ValueError, match="Embedding generation failed"):
        pipeline.index_chunks(sample_chunks)

    vector_store.add.assert_not_called()


def test_index_chunks_propagates_vector_store_errors(
    pipeline,
    embedding_model,
    vector_store,
    sample_chunks,
):
    embedding_model.encode.return_value = np.array(
        [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        dtype=np.float32,
    )

    vector_store.add.side_effect = ValueError(
        "Duplicate chunk ID."
    )

    with pytest.raises(ValueError, match="Duplicate chunk ID"):
        pipeline.index_chunks(sample_chunks)


# ---------------------------------------------------------
# Retrieval tests
# ---------------------------------------------------------

def test_retrieve_success(
    pipeline,
    embedding_model,
    vector_store,
    sample_chunks,
):
    query_embedding = np.array(
        [0.1, 0.2, 0.3],
        dtype=np.float32,
    )

    expected_results = [
        RetrievalResult(
            chunk=sample_chunks[0],
            score=0.95,
        )
    ]

    embedding_model.encode_query.return_value = query_embedding
    vector_store.search.return_value = expected_results

    results = pipeline.retrieve(
        query="What are the placement eligibility criteria?",
        top_k=3,
    )

    embedding_model.encode_query.assert_called_once_with(
        "What are the placement eligibility criteria?"
    )

    vector_store.search.assert_called_once_with(
        query_vector=query_embedding,
        top_k=3,
    )

    assert results == expected_results


def test_retrieve_uses_default_top_k(
    pipeline,
    embedding_model,
    vector_store,
):
    embedding_model.encode_query.return_value = np.array(
        [0.1, 0.2, 0.3],
        dtype=np.float32,
    )

    vector_store.search.return_value = []

    results = pipeline.retrieve("Find placement information.")

    assert results == []

    assert vector_store.search.call_args.kwargs["top_k"] == 5


def test_retrieve_propagates_invalid_query(
    pipeline,
    embedding_model,
    vector_store,
):
    embedding_model.encode_query.side_effect = ValueError(
        "Query cannot be empty."
    )

    with pytest.raises(ValueError, match="Query cannot be empty"):
        pipeline.retrieve("")

    vector_store.search.assert_not_called()


def test_retrieve_propagates_search_errors(
    pipeline,
    embedding_model,
    vector_store,
):
    embedding_model.encode_query.return_value = np.array(
        [0.1, 0.2, 0.3],
        dtype=np.float32,
    )

    vector_store.search.side_effect = ValueError(
        "top_k must be positive."
    )

    with pytest.raises(ValueError, match="top_k must be positive"):
        pipeline.retrieve("placement eligibility", top_k=0)


# ---------------------------------------------------------
# Persistence tests
# ---------------------------------------------------------

def test_save_delegates_to_vector_store(
    pipeline,
    vector_store,
    storage_dir,
):
    pipeline.save()

    vector_store.save.assert_called_once_with(storage_dir)


def test_load_restores_pipeline(
    embedding_model,
    storage_dir,
    monkeypatch,
):
    restored_store = MagicMock(spec=LocalVectorStore)

    load_mock = MagicMock(return_value=restored_store)

    monkeypatch.setattr(
        LocalVectorStore,
        "load",
        load_mock,
    )

    restored_pipeline = RetrievalPipeline.load(
        embedding_model=embedding_model,
        storage_dir=storage_dir,
    )

    load_mock.assert_called_once_with(storage_dir)

    assert isinstance(restored_pipeline, RetrievalPipeline)
    assert restored_pipeline.embedding_model is embedding_model
    assert restored_pipeline.vector_store is restored_store
    assert restored_pipeline.storage_dir == storage_dir

def test_retrieval_pipeline_persistence_integration(
        sample_chunks, 
        tmp_path,
):
    embedding_model = MagicMock(spec=EmbeddingModel)

    embeddings = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    query_embedding = np.array(
        [1.0, 0.0, 0.0],
        dtype=np.float32,
    )

    embedding_model.encode.return_value = embeddings
    embedding_model.encode_query.return_value = query_embedding

    storage_dir = tmp_path / "vector_store"

    # Create pipeline with a real vector store.
    pipeline = RetrievalPipeline(
        embedding_model=embedding_model,
        vector_store=LocalVectorStore(),
        storage_dir=storage_dir,
    )

    # Index document chunks.
    indexed_count = pipeline.index_chunks(sample_chunks)

    assert indexed_count == 2

    # Retrieve results before persistence.
    results_before_save = pipeline.retrieve(
        "What are the placement eligibility criteria?",
        top_k=2,
    )

    assert len(results_before_save) == 2
    assert results_before_save[0].chunk.chunk_id == "chunk_1"
    assert results_before_save[0].score == pytest.approx(1.0)

    # Persist the vector store.
    pipeline.save()

    assert (storage_dir / "embeddings.npy").exists()
    assert (storage_dir / "metadata.json").exists()

    # Restore the pipeline from persisted data.
    restored_pipeline = RetrievalPipeline.load(
        embedding_model=embedding_model,
        storage_dir=storage_dir,
    )

    # Retrieve again after restoration.
    results_after_load = restored_pipeline.retrieve(
        "What are the placement eligibility criteria?",
        top_k=2,
    )

    # Verify that retrieval results remain consistent.
    assert len(results_after_load) == len(results_before_save)

    assert [
        result.chunk.chunk_id for result in results_after_load
    ] == [
        result.chunk.chunk_id for result in results_before_save
    ]

    for before, after in zip(
        results_before_save,
        results_after_load,
        strict=True,
    ):
        assert after.score == pytest.approx(before.score)