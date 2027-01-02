import pytest

from backend.app.evaluation.answer_metrics import evaluate_answer


def test_answer_metrics_detects_expected_facts():
    result = evaluate_answer(
        answer="The minimum eligibility requirement is 70%.",
        predicted_citation_ids=["chunk-1"],
        expected_facts=["70%"],
        expected_citation_ids=["chunk-1"],
    )

    assert result.fact_coverage == 1.0
    assert result.matched_facts == ["70%"]
    assert result.missing_facts == []


def test_answer_metrics_detects_missing_facts():
    result = evaluate_answer(
        answer="The internship is located in Hyderabad.",
        predicted_citation_ids=["chunk-1"],
        expected_facts=["Hyderabad", "8k to 15k per month"],
        expected_citation_ids=["chunk-1"],
    )

    assert result.fact_coverage == 0.5
    assert result.matched_facts == ["Hyderabad"]
    assert result.missing_facts == ["8k to 15k per month"]


def test_answer_metrics_normalizes_case_and_whitespace():
    result = evaluate_answer(
        answer="The internship is in   HYDERABAD.",
        predicted_citation_ids=[],
        expected_facts=["Hyderabad"],
        expected_citation_ids=[],
    )

    assert result.fact_coverage == 1.0


def test_citation_metrics_perfect_match():
    result = evaluate_answer(
        answer="Eligibility is 70%.",
        predicted_citation_ids=["a", "b"],
        expected_facts=["70%"],
        expected_citation_ids=["a", "b"],
    )

    assert result.citation_precision == 1.0
    assert result.citation_recall == 1.0
    assert result.citation_f1 == 1.0


def test_citation_metrics_penalize_extra_citations():
    result = evaluate_answer(
        answer="Eligibility is 70%.",
        predicted_citation_ids=["a", "b"],
        expected_facts=["70%"],
        expected_citation_ids=["a"],
    )

    assert result.citation_precision == 0.5
    assert result.citation_recall == 1.0
    assert result.citation_f1 == pytest.approx(2 / 3)


def test_citation_metrics_detect_missing_citations():
    result = evaluate_answer(
        answer="Eligibility is 70%.",
        predicted_citation_ids=[],
        expected_facts=["70%"],
        expected_citation_ids=["a"],
    )

    assert result.citation_precision == 0.0
    assert result.citation_recall == 0.0
    assert result.citation_f1 == 0.0


def test_citation_metrics_are_not_calculated_without_gold_citations():
    result = evaluate_answer(
        answer="A general response.",
        predicted_citation_ids=[],
        expected_facts=[],
        expected_citation_ids=[],
    )

    assert result.fact_coverage is None
    assert result.citation_precision is None
    assert result.citation_recall is None
    assert result.citation_f1 is None


def test_answer_metrics_reject_duplicate_citations():
    with pytest.raises(ValueError, match="unique"):
        evaluate_answer(
            answer="Eligibility is 70%.",
            predicted_citation_ids=["a", "a"],
            expected_facts=["70%"],
            expected_citation_ids=["a"],
        )
