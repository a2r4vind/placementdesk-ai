
import pytest
from pydantic import ValidationError

from backend.app.ingestion.schemas import DocumentChunk
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.schemas import RAGContext
from backend.app.retrieval.schemas import RetrievalResult


@pytest.fixture
def context_builder():
    return ContextBuilder()


@pytest.fixture
def document_chunk():
    return DocumentChunk(
        chunk_id="chunk_001",
        source_filename="placement_policy.pdf",
        document_id="placement_policy",
        document_version="version_001",
        page_number=1,
        chunk_index=0,
        start_char=0,
        end_char=45,
        text="Students must maintain the required CGPA.",
    )


@pytest.fixture
def retrieval_result(document_chunk):
    return RetrievalResult(
        chunk=document_chunk,
        score=0.91,
    )


# ---------------------------------------------------------
# Successful context construction
# ---------------------------------------------------------

def test_build_returns_rag_context(
    context_builder,
    retrieval_result,
):
    context = context_builder.build([retrieval_result])

    assert isinstance(context, RAGContext)
    assert len(context.items) == 1


def test_build_maps_all_retrieval_metadata(
    context_builder,
    retrieval_result,
):
    context = context_builder.build([retrieval_result])
    item = context.items[0]

    assert item.citation_id == "chunk_001"
    assert item.chunk_id == "chunk_001"
    assert item.source_filename == "placement_policy.pdf"
    assert item.document_id == "placement_policy"
    assert item.document_version == "version_001"
    assert item.page_number == 1
    assert item.text == "Students must maintain the required CGPA."
    assert item.score == 0.91


def test_build_uses_chunk_id_as_citation_id(
    context_builder,
    retrieval_result,
):
    context = context_builder.build([retrieval_result])

    assert (
        context.items[0].citation_id
        == retrieval_result.chunk.chunk_id
    )


def test_build_preserves_retrieval_order(context_builder):
    first_chunk = DocumentChunk(
        chunk_id="chunk_001",
        source_filename="placement_policy.pdf",
        document_id="placement_policy",
        document_version="version_001",
        page_number=1,
        chunk_index=0,
        start_char=0,
        end_char=20,
        text="First retrieved chunk.",
    )

    second_chunk = DocumentChunk(
        chunk_id="chunk_002",
        source_filename="placement_policy.pdf",
        document_id="placement_policy",
        document_version="version_001",
        page_number=2,
        chunk_index=0,
        start_char=0,
        end_char=21,
        text="Second retrieved chunk.",
    )

    results = [
        RetrievalResult(chunk=first_chunk, score=0.95),
        RetrievalResult(chunk=second_chunk, score=0.82),
    ]

    context = context_builder.build(results)

    assert [
        item.chunk_id for item in context.items
    ] == ["chunk_001", "chunk_002"]

    assert [
        item.score for item in context.items
    ] == [0.95, 0.82]


def test_build_preserves_similarity_scores(
    context_builder,
    retrieval_result,
):
    context = context_builder.build([retrieval_result])

    assert context.items[0].score == retrieval_result.score


# ---------------------------------------------------------
# Empty retrieval results
# ---------------------------------------------------------

def test_build_returns_empty_context_for_empty_results(
    context_builder,
):
    context = context_builder.build([])

    assert isinstance(context, RAGContext)
    assert context.items == []


# ---------------------------------------------------------
# Input validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        "invalid",
        (),
        {},
    ],
)
def test_build_rejects_non_list_input(
    context_builder,
    invalid_input,
):
    with pytest.raises(TypeError):
        context_builder.build(invalid_input)


@pytest.mark.parametrize(
    "invalid_results",
    [
        [None],
        ["invalid"],
        [123],
    ],
)
def test_build_rejects_invalid_result_objects(
    context_builder,
    invalid_results,
):
    with pytest.raises(TypeError):
        context_builder.build(invalid_results)


# ---------------------------------------------------------
# Retrieved metadata validation
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "field",
    [
        "source_filename",
        "document_id",
        "document_version",
        "text",
    ],
)
def test_build_rejects_blank_metadata(
    context_builder,
    document_chunk,
    field,
):
    invalid_chunk = document_chunk.__class__(
        **{
            **document_chunk.__dict__,
            field: "   ",
        }
    )

    result = RetrievalResult(
        chunk=invalid_chunk,
        score=0.91,
    )

    with pytest.raises(ValidationError):
        context_builder.build([result])


def test_build_rejects_missing_source_metadata(
    context_builder,
    document_chunk,
):
    invalid_chunk = document_chunk.__class__(
        **{
            **document_chunk.__dict__,
            "source_filename": None,
        }
    )

    result = RetrievalResult(
        chunk=invalid_chunk,
        score=0.91,
    )

    with pytest.raises(ValidationError):
        context_builder.build([result])


@pytest.mark.parametrize(
    "page_number",
    [0, -1],
)
def test_build_rejects_invalid_page_number(
    context_builder,
    document_chunk,
    page_number,
):
    invalid_chunk = document_chunk.__class__(
        **{
            **document_chunk.__dict__,
            "page_number": page_number,
        }
    )

    result = RetrievalResult(
        chunk=invalid_chunk,
        score=0.91,
    )

    with pytest.raises(ValidationError):
        context_builder.build([result])


@pytest.mark.parametrize(
    "score",
    [-1.01, 1.01],
)
def test_build_rejects_out_of_range_similarity_score(
    context_builder,
    document_chunk,
    score,
):
    result = RetrievalResult(
        chunk=document_chunk,
        score=score,
    )

    with pytest.raises(ValidationError):
        context_builder.build([result])


# ---------------------------------------------------------
# Duplicate citation validation
# ---------------------------------------------------------

def test_build_rejects_duplicate_chunk_ids(context_builder):
    first_chunk = DocumentChunk(
        chunk_id="chunk_001",
        source_filename="placement_policy.pdf",
        document_id="placement_policy",
        document_version="version_001",
        page_number=1,
        chunk_index=0,
        start_char=0,
        end_char=20,
        text="First chunk content.",
    )

    second_chunk = DocumentChunk(
        chunk_id="chunk_001",
        source_filename="placement_policy.pdf",
        document_id="placement_policy",
        document_version="version_001",
        page_number=2,
        chunk_index=1,
        start_char=21,
        end_char=43,
        text="Second chunk content.",
    )

    results = [
        RetrievalResult(chunk=first_chunk, score=0.95),
        RetrievalResult(chunk=second_chunk, score=0.85),
    ]

    with pytest.raises(ValidationError):
        context_builder.build(results)
