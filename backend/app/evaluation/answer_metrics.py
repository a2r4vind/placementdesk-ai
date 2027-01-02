import re

from backend.app.evaluation.schemas import AnswerQualityMetrics


def normalize_text(value: str) -> str:
    """Normalize whitespace and casing for deterministic phrase matching."""

    return re.sub(r"\s+", " ", value.casefold()).strip()


def evaluate_answer(
    answer: str,
    predicted_citation_ids: list[str],
    expected_facts: list[str],
    expected_citation_ids: list[str],
) -> AnswerQualityMetrics:
    """Measure expected-fact coverage and citation overlap."""

    if not isinstance(answer, str):
        raise TypeError("answer must be a string.")

    if not isinstance(predicted_citation_ids, list):
        raise TypeError("predicted_citation_ids must be a list.")

    if not isinstance(expected_facts, list):
        raise TypeError("expected_facts must be a list.")

    if not isinstance(expected_citation_ids, list):
        raise TypeError("expected_citation_ids must be a list.")

    if len(predicted_citation_ids) != len(set(predicted_citation_ids)):
        raise ValueError("Predicted citation IDs must be unique.")

    if len(expected_citation_ids) != len(set(expected_citation_ids)):
        raise ValueError("Expected citation IDs must be unique.")

    normalized_answer = normalize_text(answer)

    matched_facts = [
        fact
        for fact in expected_facts
        if normalize_text(fact) in normalized_answer
    ]

    missing_facts = [
        fact
        for fact in expected_facts
        if fact not in matched_facts
    ]

    fact_coverage = (
        len(matched_facts) / len(expected_facts)
        if expected_facts
        else None
    )

    citation_precision = None
    citation_recall = None
    citation_f1 = None

    if expected_citation_ids:
        predicted = set(predicted_citation_ids)
        expected = set(expected_citation_ids)

        true_positives = len(predicted & expected)

        citation_precision = (
            true_positives / len(predicted)
            if predicted
            else 0.0
        )

        citation_recall = true_positives / len(expected)

        denominator = citation_precision + citation_recall

        citation_f1 = (
            2 * citation_precision * citation_recall / denominator
            if denominator
            else 0.0
        )

    return AnswerQualityMetrics(
        matched_facts=matched_facts,
        missing_facts=missing_facts,
        fact_coverage=fact_coverage,
        citation_precision=citation_precision,
        citation_recall=citation_recall,
        citation_f1=citation_f1,
    )
