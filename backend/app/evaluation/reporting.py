import json
from pathlib import Path

from backend.app.evaluation.abstention_metrics import evaluate_abstention
from backend.app.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    evaluate_similarity_thresholds,
)
from backend.app.evaluation.schemas import (
    EvaluationDataset,
    EvaluationReport,
    EvaluationRun,
)


def _percentile(values: list[float], percentile: float) -> float | None:
    """Calculate a linearly interpolated percentile."""

    if not values:
        return None

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * percentile / 100.0

    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)

    fraction = position - lower

    return (
        ordered[lower]
        + fraction * (ordered[upper] - ordered[lower])
    )


def _latency_summary(values: list[float]) -> dict:
    if not values:
        return {
            "count": 0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "max_ms": None,
        }

    return {
        "count": len(values),
        "mean_ms": sum(values) / len(values),
        "p50_ms": _percentile(values, 50),
        "p95_ms": _percentile(values, 95),
        "max_ms": max(values),
    }


def build_report(
    dataset: EvaluationDataset,
    run: EvaluationRun,
    *,
    input_price_per_million_tokens: float | None = None,
    output_price_per_million_tokens: float | None = None,
    similarity_thresholds: list[float] | None = None,
) -> EvaluationReport:
    """Aggregate an evaluation run into a report."""

    if not isinstance(dataset, EvaluationDataset):
        raise TypeError("dataset must be an EvaluationDataset.")

    if not isinstance(run, EvaluationRun):
        raise TypeError("run must be an EvaluationRun.")

    if (
        (input_price_per_million_tokens is None)
        != (output_price_per_million_tokens is None)
    ):
        raise ValueError(
            "Both input and output token prices must be provided together."
        )

    prices = [
        input_price_per_million_tokens,
        output_price_per_million_tokens,
    ]

    if any(
        price is not None
        and (
            not isinstance(price, (int, float))
            or isinstance(price, bool)
            or price < 0
        )
        for price in prices
    ):
        raise ValueError("Token prices must be non-negative numbers.")

    retrieval_metrics = [
        result.retrieval_metrics
        for result in run.results
        if result.retrieval_metrics is not None
    ]

    retrieval_summary = aggregate_retrieval_metrics(
        retrieval_metrics
    )

    threshold_observations = [
        (
            list(zip(
                result.retrieved_chunk_ids,
                result.retrieval_scores,
                strict=True,
            )),
            next(
                case.relevant_chunk_ids
                for case in dataset.cases
                if case.id == result.case_id
            ),
        )
        for result in run.results
        if result.retrieval_metrics is not None
    ]

    threshold_analysis = evaluate_similarity_thresholds(
        observations=threshold_observations,
        thresholds=(
            similarity_thresholds
            if similarity_thresholds is not None
            else [0.3, 0.4, 0.5, 0.6, 0.7]
        ),
        k=run.top_k,
    )

    answer_metrics = [
        result.answer_metrics
        for result in run.results
        if result.answer_metrics is not None
    ]

    answer_summary = None

    if answer_metrics:
        fact_scores = [
            item.fact_coverage
            for item in answer_metrics
            if item.fact_coverage is not None
        ]

        citation_precision = [
            item.citation_precision
            for item in answer_metrics
            if item.citation_precision is not None
        ]

        citation_recall = [
            item.citation_recall
            for item in answer_metrics
            if item.citation_recall is not None
        ]

        citation_f1 = [
            item.citation_f1
            for item in answer_metrics
            if item.citation_f1 is not None
        ]

        def mean_or_none(values):
            return (
                sum(values) / len(values)
                if values
                else None
            )

        answer_summary = {
            "evaluated_answer_count": len(answer_metrics),
            "mean_fact_coverage": mean_or_none(fact_scores),
            "mean_citation_precision": mean_or_none(
                citation_precision
            ),
            "mean_citation_recall": mean_or_none(
                citation_recall
            ),
            "mean_citation_f1": mean_or_none(citation_f1),
        }

    answerability = {
        case.id: case.answerable
        for case in dataset.cases
    }

    abstention_summary = None

    if any(result.abstained is not None for result in run.results):
        abstention_summary = evaluate_abstention(
            results=run.results,
            answerability=answerability,
        ).model_dump()

    retrieval_latencies = [
        result.retrieval_latency_ms
        for result in run.results
    ]

    generation_latencies = [
        result.generation_latency_ms
        for result in run.results
        if result.generation_latency_ms is not None
    ]

    generated_responses = [
        result
        for result in run.results
        if (
            result.generation_latency_ms is not None
        )
    ]

    known_input_tokens = [
        result.input_tokens
        for result in generated_responses
        if result.input_tokens is not None
    ]

    known_output_tokens = [
        result.output_tokens
        for result in generated_responses
        if result.output_tokens is not None
    ]

    missing_usage_count = sum(
        result.input_tokens is None
        or result.output_tokens is None
        for result in generated_responses
    )

    token_usage = {
        "generated_response_count": len(generated_responses),
        "input_tokens": (
            sum(known_input_tokens)
            if known_input_tokens
            else None
        ),
        "output_tokens": (
            sum(known_output_tokens)
            if known_output_tokens
            else None
        ),
        "missing_usage_count": missing_usage_count,
    }

    estimated_cost = None

    # Cost is estimated only if explicit prices are provided and
    # every generated response has complete token usage.
    if (
        input_price_per_million_tokens is not None
        and generated_responses
        and missing_usage_count == 0
    ):
        estimated_cost = (
            sum(known_input_tokens)
            * input_price_per_million_tokens
            / 1_000_000
            +
            sum(known_output_tokens)
            * output_price_per_million_tokens
            / 1_000_000
        )

    return EvaluationReport(
        dataset_name=dataset.dataset_name,
        dataset_version=dataset.dataset_version,
        evaluated_at=run.evaluated_at,
        top_k=run.top_k,
        total_cases=len(dataset.cases),
        answerable_cases=sum(
            case.answerable for case in dataset.cases
        ),
        unanswerable_cases=sum(
            not case.answerable for case in dataset.cases
        ),
        retrieval=retrieval_summary,
        answer_quality=answer_summary,
        abstention=abstention_summary,
        latency={
            "retrieval": _latency_summary(retrieval_latencies),
            "generation": _latency_summary(generation_latencies),
        },
        token_usage=token_usage,
        estimated_cost_usd=estimated_cost,
        similarity_threshold_analysis=threshold_analysis,
    )


def write_report(
    report: EvaluationReport,
    output_path: str | Path,
) -> Path:
    """Write an evaluation report as formatted JSON."""

    if not isinstance(report, EvaluationReport):
        raise TypeError("report must be an EvaluationReport.")

    if not isinstance(output_path, (str, Path)):
        raise TypeError("output_path must be a string or Path.")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                report.model_dump(mode="json"),
                file,
                indent=2,
                ensure_ascii=False,
            )

        temporary_path.replace(path)

    finally:
        if temporary_path.exists():
            temporary_path.unlink()

    return path
