
import pytest

from backend.app.rag.citation_validator import CitationValidator
from backend.app.rag.schemas import (
    ContextItem,
    GeneratedAnswer,
    RAGContext,
)


@pytest.fixture
def validator() -> CitationValidator:
    return CitationValidator()


@pytest.fixture
def context() -> RAGContext:
    return RAGContext(
        items=[
            ContextItem(
                citation_id="chunk_001",
                chunk_id="chunk_001",
                source_filename="placement_policy.pdf",
                document_id="doc_001",
                document_version="v1",
                page_number=1,
                text="Students must meet the eligibility criteria.",
                score=0.95,
            ),
            ContextItem(
                citation_id="chunk_002",
                chunk_id="chunk_002",
                source_filename="placement_policy.pdf",
                document_id="doc_001",
                document_version="v1",
                page_number=2,
                text="Students must complete the registration process.",
                score=0.88,
            ),
        ]
    )


def test_validate_single_valid_citation(validator, context):
    answer = GeneratedAnswer(
        answer="Students must meet the eligibility criteria.",
        citation_ids=["chunk_001"],
    )

    result = validator.validate(answer, context)

    assert result.valid is True
    assert result.invalid_citation_ids == []
    assert result.answer is answer


def test_validate_multiple_valid_citations(validator, context):
    answer = GeneratedAnswer(
        answer="Students must meet the eligibility criteria and register.",
        citation_ids=["chunk_001", "chunk_002"],
    )

    result = validator.validate(answer, context)

    assert result.valid is True
    assert result.invalid_citation_ids == []


def test_validate_no_citations(validator, context):
    answer = GeneratedAnswer(
        answer="No citation was generated.",
        citation_ids=[],
    )

    result = validator.validate(answer, context)

    assert result.valid is True
    assert result.invalid_citation_ids == []


def test_validate_unknown_citation(validator, context):
    answer = GeneratedAnswer(
        answer="Some unsupported answer.",
        citation_ids=["chunk_999"],
    )

    result = validator.validate(answer, context)

    assert result.valid is False
    assert result.invalid_citation_ids == ["chunk_999"]


def test_validate_mixed_valid_and_invalid_citations(
    validator,
    context,
):
    answer = GeneratedAnswer(
        answer="Some generated answer.",
        citation_ids=["chunk_001", "chunk_999", "chunk_002"],
    )

    result = validator.validate(answer, context)

    assert result.valid is False
    assert result.invalid_citation_ids == ["chunk_999"]


def test_validate_multiple_invalid_citations(validator, context):
    answer = GeneratedAnswer(
        answer="Some generated answer.",
        citation_ids=["chunk_999", "chunk_888"],
    )

    result = validator.validate(answer, context)

    assert result.valid is False
    assert result.invalid_citation_ids == [
        "chunk_999",
        "chunk_888",
    ]


def test_invalid_citation_order_is_preserved(validator, context):
    answer = GeneratedAnswer(
        answer="Some generated answer.",
        citation_ids=[
            "chunk_777",
            "chunk_001",
            "chunk_999",
            "chunk_888",
        ],
    )

    result = validator.validate(answer, context)

    assert result.invalid_citation_ids == [
        "chunk_777",
        "chunk_999",
        "chunk_888",
    ]


def test_empty_context_with_no_citations_is_valid(validator):
    answer = GeneratedAnswer(
        answer="No evidence available.",
        citation_ids=[],
        abstain=True,
    )

    result = validator.validate(answer, RAGContext(items=[]))

    assert result.valid is True
    assert result.invalid_citation_ids == []


def test_empty_context_with_citations_is_invalid(validator):
    answer = GeneratedAnswer(
        answer="Some generated answer.",
        citation_ids=["chunk_001"],
    )

    result = validator.validate(answer, RAGContext(items=[]))

    assert result.valid is False
    assert result.invalid_citation_ids == ["chunk_001"]


def test_abstained_answer_citations_are_still_validated(
    validator,
    context,
):
    answer = GeneratedAnswer(
        answer="Insufficient evidence.",
        citation_ids=["chunk_999"],
        abstain=True,
    )

    result = validator.validate(answer, context)

    assert result.valid is False
    assert result.invalid_citation_ids == ["chunk_999"]


def test_answer_is_not_mutated(validator, context):
    answer = GeneratedAnswer(
        answer="Some generated answer.",
        citation_ids=["chunk_001", "chunk_999"],
    )
    original_citation_ids = answer.citation_ids.copy()

    validator.validate(answer, context)

    assert answer.citation_ids == original_citation_ids


def test_context_is_not_mutated(validator, context):
    original_items = context.items.copy()

    answer = GeneratedAnswer(
        answer="Some generated answer.",
        citation_ids=["chunk_001"],
    )

    validator.validate(answer, context)

    assert context.items == original_items


@pytest.mark.parametrize(
    "invalid_answer",
    [
        None,
        "not an answer",
        {},
    ],
)
def test_validate_rejects_invalid_answer_type(
    validator,
    context,
    invalid_answer,
):
    with pytest.raises(
        TypeError,
        match="answer must be a GeneratedAnswer instance.",
    ):
        validator.validate(invalid_answer, context)


@pytest.mark.parametrize(
    "invalid_context",
    [
        None,
        "not a context",
        {},
    ],
)
def test_validate_rejects_invalid_context_type(
    validator,
    invalid_context,
):
    answer = GeneratedAnswer(
        answer="Some generated answer.",
        citation_ids=["chunk_001"],
    )

    with pytest.raises(
        TypeError,
        match="context must be a RAGContext instance.",
    ):
        validator.validate(answer, invalid_context)
