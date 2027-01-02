import json

import pytest

from backend.app.evaluation.reporting import (
    build_report,
    write_report,
)
from backend.app.evaluation.schemas import (
    EvaluationCase,
    EvaluationCaseResult,
    EvaluationDataset,
    EvaluationRun,
    RetrievalMetricResult,
)


@pytest.fixture
def dataset():
    return EvaluationDataset(
        dataset_name="test_dataset",
        dataset_version="1.0",
        cases=[
            EvaluationCase(
                id="Q1",
                query="What is the eligibility?",
                answerable=True,
                relevant_chunk_ids=["chunk-1"],
                expected_answer="70%",
                expected_facts=["70%"],
                expected_citation_ids=["chunk-1"],
            ),
            EvaluationCase(
                id="Q2",
                query="What are the interview rounds?",
                answerable=False,
            ),
        ],
    )


@pytest.fixture
def run():
    return EvaluationRun(
        dataset_name="test_dataset",
        dataset_version="1.0",
        top_k=3,
        results=[
            EvaluationCaseResult(
                case_id="Q1",
                retrieved_chunk_ids=["chunk-1"],
                retrieval_metrics=RetrievalMetricResult(
                    precision_at_k=1 / 3,
                    recall_at_k=1.0,
                    reciprocal_rank=1.0,
                    relevant_retrieved=1,
                    relevant_total=1,
                    retrieved_count=1,
                    k=3,
                ),
                retrieval_latency_ms=10.0,
                retrieval_scores=[0.95],
            ),
            EvaluationCaseResult(
                case_id="Q2",
                retrieved_chunk_ids=[],
                retrieval_latency_ms=20.0,
            ),
        ],
    )


def test_build_report(dataset, run):
    report = build_report(dataset, run)

    assert report.total_cases == 2
    assert report.answerable_cases == 1
    assert report.unanswerable_cases == 1

    assert report.retrieval["query_count"] == 1
    assert report.retrieval["precision_at_k"] == pytest.approx(
        1 / 3
    )

    assert report.latency["retrieval"]["count"] == 2
    assert report.latency["retrieval"]["mean_ms"] == 15.0

    assert report.estimated_cost_usd is None


def test_report_calculates_cost_when_pricing_is_supplied(
    dataset,
):
    run = EvaluationRun(
        dataset_name="test_dataset",
        dataset_version="1.0",
        top_k=3,
        results=[
            EvaluationCaseResult(
                case_id="Q1",
                retrieval_latency_ms=5.0,
                generation_latency_ms=100.0,
                input_tokens=1000,
                output_tokens=500,
            )
        ],
    )

    report = build_report(
        dataset,
        run,
        input_price_per_million_tokens=1.0,
        output_price_per_million_tokens=2.0,
    )

    assert report.estimated_cost_usd == pytest.approx(0.002)


def test_report_does_not_estimate_cost_with_missing_usage(
    dataset,
):
    run = EvaluationRun(
        dataset_name="test_dataset",
        dataset_version="1.0",
        top_k=3,
        results=[
            EvaluationCaseResult(
                case_id="Q1",
                retrieval_latency_ms=5.0,
                generation_latency_ms=100.0,
                input_tokens=1000,
                output_tokens=None,
            )
        ],
    )

    report = build_report(
        dataset,
        run,
        input_price_per_million_tokens=1.0,
        output_price_per_million_tokens=2.0,
    )

    assert report.estimated_cost_usd is None
    assert report.token_usage["missing_usage_count"] == 1


def test_report_requires_both_prices(dataset, run):
    with pytest.raises(ValueError, match="Both input and output"):
        build_report(
            dataset,
            run,
            input_price_per_million_tokens=1.0,
        )


def test_write_report_creates_json_file(dataset, run, tmp_path):
    report = build_report(dataset, run)

    output = tmp_path / "reports" / "report.json"

    returned_path = write_report(report, output)

    assert returned_path == output
    assert output.exists()

    data = json.loads(
        output.read_text(encoding="utf-8")
    )

    assert data["dataset_name"] == "test_dataset"
    assert data["total_cases"] == 2
