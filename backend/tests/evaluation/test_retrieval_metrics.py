import pytest

from backend.app.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    evaluate_retrieval,
    evaluate_similarity_thresholds,
)


def test_retrieval_metrics_perfect_result():
    result = evaluate_retrieval(
        retrieved_chunk_ids=["a", "b", "c"],
        relevant_chunk_ids=["a", "b"],
        k=3,
    )

    assert result.precision_at_k == pytest.approx(2 / 3)
    assert result.recall_at_k == 1.0
    assert result.reciprocal_rank == 1.0


def test_retrieval_metrics_calculates_first_relevant_rank():
    result = evaluate_retrieval(
        retrieved_chunk_ids=["x", "a", "b"],
        relevant_chunk_ids=["a", "b"],
        k=3,
    )

    assert result.precision_at_k == pytest.approx(2 / 3)
    assert result.recall_at_k == 1.0
    assert result.reciprocal_rank == pytest.approx(0.5)


def test_retrieval_metrics_returns_zero_for_no_hits():
    result = evaluate_retrieval(
        retrieved_chunk_ids=["x", "y"],
        relevant_chunk_ids=["a"],
        k=3,
    )

    assert result.precision_at_k == 0.0
    assert result.recall_at_k == 0.0
    assert result.reciprocal_rank == 0.0


def test_precision_denominator_remains_k_when_fewer_results_returned():
    result = evaluate_retrieval(
        retrieved_chunk_ids=["a"],
        relevant_chunk_ids=["a"],
        k=5,
    )

    assert result.precision_at_k == pytest.approx(0.2)
    assert result.recall_at_k == 1.0


def test_retrieval_metrics_reject_empty_relevance():
    with pytest.raises(ValueError, match="at least one relevant"):
        evaluate_retrieval(
            retrieved_chunk_ids=["a"],
            relevant_chunk_ids=[],
            k=3,
        )


def test_retrieval_metrics_reject_duplicate_ids():
    with pytest.raises(ValueError, match="unique"):
        evaluate_retrieval(
            retrieved_chunk_ids=["a", "a"],
            relevant_chunk_ids=["a"],
            k=3,
        )


def test_retrieval_metrics_reject_invalid_k():
    with pytest.raises(ValueError):
        evaluate_retrieval(
            retrieved_chunk_ids=["a"],
            relevant_chunk_ids=["a"],
            k=0,
        )


def test_aggregate_retrieval_metrics():
    first = evaluate_retrieval(["a"], ["a"], 1)
    second = evaluate_retrieval(["x"], ["a"], 1)

    result = aggregate_retrieval_metrics([first, second])

    assert result["query_count"] == 2
    assert result["precision_at_k"] == pytest.approx(0.5)
    assert result["recall_at_k"] == pytest.approx(0.5)
    assert result["mrr"] == pytest.approx(0.5)


def test_aggregate_empty_metrics():
    result = aggregate_retrieval_metrics([])

    assert result["query_count"] == 0
    assert result["precision_at_k"] is None


def test_similarity_threshold_analysis():
    observations = [
        (
            [
                ("a", 0.90),
                ("b", 0.65),
                ("c", 0.35),
            ],
            ["a", "b"],
        )
    ]

    result = evaluate_similarity_thresholds(
        observations=observations,
        thresholds=[0.5, 0.8],
        k=3,
    )

    assert result["0.5"]["recall_at_k"] == 1.0
    assert result["0.8"]["recall_at_k"] == 0.5
