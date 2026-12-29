
import pytest
from pydantic import ValidationError

from backend.app.rag.schemas import (
    CitationValidationResult,
    ContextItem,
    GeneratedAnswer,
    RAGCitation,
    RAGContext,
    RAGResponse,
)


@pytest.fixture
def generated_answer():
    return GeneratedAnswer(
        answer="Students must meet the required CGPA.",
        citation_ids=["chunk_001"],
        abstain=False,
    )


@pytest.fixture
def context_item():
    return ContextItem(
        citation_id="chunk_001",
        chunk_id="chunk_001",
        source_filename="placement_policy.pdf",
        document_id="placement_policy",
        document_version="version_001",
        page_number=1,
        text="Students must maintain the required CGPA.",
        score=0.91,
    )


@pytest.fixture
def rag_citation():
    return RAGCitation(
        citation_id="chunk_001",
        source_filename="placement_policy.pdf",
        document_id="placement_policy",
        document_version="version_001",
        page_number=1,
    )


# ---------------------------------------------------------
# GeneratedAnswer tests
# ---------------------------------------------------------

def test_generated_answer_creation(generated_answer):
    assert generated_answer.answer == (
        "Students must meet the required CGPA."
    )
    assert generated_answer.citation_ids == ["chunk_001"]
    assert generated_answer.abstain is False


def test_generated_answer_allows_abstention():
    answer = GeneratedAnswer(
        answer="The available documents do not contain this information.",
        abstain=True,
    )

    assert answer.abstain is True
    assert answer.citation_ids == []


def test_generated_answer_rejects_empty_answer():
    with pytest.raises(ValidationError):
        GeneratedAnswer(answer="")


def test_generated_answer_rejects_whitespace_answer():
    with pytest.raises(ValidationError):
        GeneratedAnswer(answer="   ")


def test_generated_answer_rejects_empty_citation_id():
    with pytest.raises(ValidationError):
        GeneratedAnswer(
            answer="A valid answer.",
            citation_ids=[""],
        )


def test_generated_answer_rejects_whitespace_citation_id():
    with pytest.raises(ValidationError):
        GeneratedAnswer(
            answer="A valid answer.",
            citation_ids=["   "],
        )


def test_generated_answer_rejects_duplicate_citation_ids():
    with pytest.raises(ValidationError):
        GeneratedAnswer(
            answer="A valid answer.",
            citation_ids=["chunk_001", "chunk_001"],
        )


# ---------------------------------------------------------
# ContextItem tests
# ---------------------------------------------------------

def test_context_item_creation(context_item):
    assert context_item.citation_id == "chunk_001"
    assert context_item.chunk_id == "chunk_001"
    assert context_item.source_filename == "placement_policy.pdf"
    assert context_item.document_id == "placement_policy"
    assert context_item.document_version == "version_001"
    assert context_item.page_number == 1
    assert context_item.text == (
        "Students must maintain the required CGPA."
    )
    assert context_item.score == 0.91


@pytest.mark.parametrize("page_number", [0, -1])
def test_context_item_rejects_invalid_page_number(
    context_item,
    page_number,
):
    data = context_item.model_dump()
    data["page_number"] = page_number

    with pytest.raises(ValidationError):
        ContextItem(**data)


@pytest.mark.parametrize("score", [-1.01, 1.01])
def test_context_item_rejects_out_of_range_score(
    context_item,
    score,
):
    data = context_item.model_dump()
    data["score"] = score

    with pytest.raises(ValidationError):
        ContextItem(**data)


@pytest.mark.parametrize(
    "field",
    [
        "citation_id",
        "chunk_id",
        "source_filename",
        "document_id",
        "document_version",
        "text",
    ],
)
def test_context_item_rejects_empty_string_fields(
    context_item,
    field,
):
    data = context_item.model_dump()
    data[field] = "   "

    with pytest.raises(ValidationError):
        ContextItem(**data)


def test_context_item_accepts_score_boundaries(context_item):
    lower_data = context_item.model_dump()
    lower_data["score"] = -1.0

    upper_data = context_item.model_dump()
    upper_data["score"] = 1.0

    assert ContextItem(**lower_data).score == -1.0
    assert ContextItem(**upper_data).score == 1.0


def test_context_item_rejects_missing_source_metadata(context_item):
    data = context_item.model_dump()
    data.pop("source_filename")

    with pytest.raises(ValidationError):
        ContextItem(**data)


# ---------------------------------------------------------
# RAGContext tests
# ---------------------------------------------------------

def test_rag_context_creation(context_item):
    context = RAGContext(items=[context_item])

    assert len(context.items) == 1
    assert context.items[0] is context_item


def test_rag_context_allows_empty_items():
    context = RAGContext()

    assert context.items == []


def test_rag_context_rejects_duplicate_citation_ids(
    context_item,
):
    duplicate_item = context_item.model_copy()

    with pytest.raises(ValidationError):
        RAGContext(items=[context_item, duplicate_item])


def test_rag_context_serialization(context_item):
    context = RAGContext(items=[context_item])

    serialized = context.model_dump()

    assert serialized["items"][0]["citation_id"] == "chunk_001"
    assert serialized["items"][0]["page_number"] == 1


# ---------------------------------------------------------
# RAGCitation tests
# ---------------------------------------------------------

def test_rag_citation_creation(rag_citation):
    assert rag_citation.citation_id == "chunk_001"
    assert rag_citation.source_filename == "placement_policy.pdf"
    assert rag_citation.document_id == "placement_policy"
    assert rag_citation.document_version == "version_001"
    assert rag_citation.page_number == 1


def test_rag_citation_rejects_invalid_page_number(rag_citation):
    data = rag_citation.model_dump()
    data["page_number"] = 0

    with pytest.raises(ValidationError):
        RAGCitation(**data)


@pytest.mark.parametrize(
    "field",
    [
        "citation_id",
        "source_filename",
        "document_id",
        "document_version",
    ],
)
def test_rag_citation_rejects_empty_string_fields(
    rag_citation,
    field,
):
    data = rag_citation.model_dump()
    data[field] = "   "

    with pytest.raises(ValidationError):
        RAGCitation(**data)


# ---------------------------------------------------------
# RAGResponse tests
# ---------------------------------------------------------

def test_rag_response_creation(rag_citation):
    response = RAGResponse(
        answer="Students must meet the required CGPA.",
        citations=[rag_citation],
    )

    assert response.answer == (
        "Students must meet the required CGPA."
    )
    assert len(response.citations) == 1
    assert response.abstained is False


def test_rag_response_allows_abstention():
    response = RAGResponse(
        answer="The available documents do not contain this information.",
        abstained=True,
    )

    assert response.abstained is True
    assert response.citations == []


def test_rag_response_rejects_empty_answer():
    with pytest.raises(ValidationError):
        RAGResponse(answer="")


def test_rag_response_rejects_whitespace_answer():
    with pytest.raises(ValidationError):
        RAGResponse(answer="   ")


def test_rag_response_allows_empty_citations():
    response = RAGResponse(answer="A response without citations.")

    assert response.citations == []


def test_rag_response_serialization(rag_citation):
    response = RAGResponse(
        answer="Students must meet the required CGPA.",
        citations=[rag_citation],
    )

    serialized = response.model_dump()

    assert serialized["answer"] == (
        "Students must meet the required CGPA."
    )
    assert serialized["citations"][0]["citation_id"] == "chunk_001"
    assert serialized["abstained"] is False


# ---------------------------------------------------------
# CitationValidationResult tests
# ---------------------------------------------------------

def test_citation_validation_result_accepts_valid_result(
    generated_answer,
):
    result = CitationValidationResult(
        answer=generated_answer,
        valid=True,
    )

    assert result.valid is True
    assert result.invalid_citation_ids == []


def test_citation_validation_result_accepts_invalid_result(
    generated_answer,
):
    result = CitationValidationResult(
        answer=generated_answer,
        valid=False,
        invalid_citation_ids=["unknown_chunk"],
    )

    assert result.valid is False
    assert result.invalid_citation_ids == ["unknown_chunk"]


def test_citation_validation_result_rejects_valid_result_with_invalid_ids(
    generated_answer,
):
    with pytest.raises(ValidationError):
        CitationValidationResult(
            answer=generated_answer,
            valid=True,
            invalid_citation_ids=["unknown_chunk"],
        )


def test_citation_validation_result_rejects_invalid_result_without_invalid_ids(
    generated_answer,
):
    with pytest.raises(ValidationError):
        CitationValidationResult(
            answer=generated_answer,
            valid=False,
            invalid_citation_ids=[],
        )


def test_citation_validation_result_rejects_duplicate_invalid_ids(
    generated_answer,
):
    with pytest.raises(ValidationError):
        CitationValidationResult(
            answer=generated_answer,
            valid=False,
            invalid_citation_ids=[
                "unknown_chunk",
                "unknown_chunk",
            ],
        )


# ---------------------------------------------------------
# Extra-field rejection tests
# ---------------------------------------------------------

@pytest.mark.parametrize(
    ("model_class", "valid_data"),
    [
        (
            GeneratedAnswer,
            {"answer": "A valid answer."},
        ),
        (
            ContextItem,
            {
                "citation_id": "chunk_001",
                "chunk_id": "chunk_001",
                "source_filename": "policy.pdf",
                "document_id": "policy",
                "document_version": "v1",
                "page_number": 1,
                "text": "Policy content.",
                "score": 0.9,
            },
        ),
        (
            RAGContext,
            {"items": []},
        ),
        (
            RAGCitation,
            {
                "citation_id": "chunk_001",
                "source_filename": "policy.pdf",
                "document_id": "policy",
                "document_version": "v1",
                "page_number": 1,
            },
        ),
        (
            RAGResponse,
            {"answer": "A valid response."},
        ),
        (
            CitationValidationResult,
            {
                "answer": {"answer": "A valid answer."},
                "valid": True,
            },
        ),
    ],
)

def test_rag_schemas_reject_extra_fields(model_class, valid_data):
    data = {
        **valid_data,
        "unexpected_field": "not allowed",
    }

    with pytest.raises(ValidationError):
        model_class.model_validate(data)
