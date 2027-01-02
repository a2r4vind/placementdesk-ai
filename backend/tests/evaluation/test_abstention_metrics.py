import pytest

from backend.app.evaluation.abstention_metrics import (
    evaluate_abstention,
)
from backend.app.evaluation.schemas import EvaluationCaseResult


def make_result(case_id, abstained):
    return EvaluationCaseResult(
        case_id=case_id,
        retrieved_chunk_ids=[],
        abstained=abstained,
        retrieval_latency_ms=1.0,
    )


def test_abstention_metrics_perfect_classification():
    results = [
        make_result("Q1", False),
        make_result("Q2", True),
    ]

    labels = {
        "Q1": True,
        "Q2": False,
    }

    metrics = evaluate_abstention(results, labels)

    assert metrics.true_abstentions == 1
    assert metrics.correct_answers == 1
    assert metrics.false_abstentions == 0
    assert metrics.unsupported_answers == 0

    assert metrics.accuracy == 1.0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0


def test_abstention_metrics_detects_false_abstentions():
    results = [
        make_result("Q1", True),
    ]

    metrics = evaluate_abstention(
        results,
        {"Q1": True},
    )

    assert metrics.false_abstentions == 1
    assert metrics.false_abstention_rate == 1.0


def test_abstention_metrics_detects_unsupported_answers():
    results = [
        make_result("Q1", False),
    ]

    metrics = evaluate_abstention(
        results,
        {"Q1": False},
    )

    assert metrics.unsupported_answers == 1
    assert metrics.false_answer_rate == 1.0
    assert metrics.recall == 0.0


def test_abstention_metrics_ignores_unexecuted_cases():
    results = [
        make_result("Q1", None),
        make_result("Q2", True),
    ]

    metrics = evaluate_abstention(
        results,
        {
            "Q1": True,
            "Q2": False,
        },
    )

    assert metrics.evaluated_count == 1
    assert metrics.true_abstentions == 1


def test_abstention_metrics_rejects_missing_label():
    with pytest.raises(ValueError, match="Missing answerability"):
        evaluate_abstention(
            [make_result("Q1", True)],
            {},
        )


def test_abstention_metrics_empty_results():
    metrics = evaluate_abstention([], {})

    assert metrics.evaluated_count == 0
    assert metrics.accuracy == 0.0
    assert metrics.f1 == 0.0
