from backend.app.evaluation.schemas import RetrievalMetricResult


def evaluate_retrieval(
    retrieved_chunk_ids: list[str],
    relevant_chunk_ids: list[str],
    k: int,
) -> RetrievalMetricResult:
    """Calculate Precision@K, Recall@K, and reciprocal rank."""

    if not isinstance(retrieved_chunk_ids, list):
        raise TypeError("retrieved_chunk_ids must be a list.")

    if not isinstance(relevant_chunk_ids, list):
        raise TypeError("relevant_chunk_ids must be a list.")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    if len(retrieved_chunk_ids) != len(set(retrieved_chunk_ids)):
        raise ValueError("Retrieved chunk IDs must be unique.")

    if len(relevant_chunk_ids) != len(set(relevant_chunk_ids)):
        raise ValueError("Relevant chunk IDs must be unique.")

    if not relevant_chunk_ids:
        raise ValueError(
            "Retrieval metrics require at least one relevant chunk."
        )

    retrieved = retrieved_chunk_ids[:k]
    relevant = set(relevant_chunk_ids)

    hits = [
        chunk_id for chunk_id in retrieved
        if chunk_id in relevant
    ]

    precision = len(hits) / k
    recall = len(hits) / len(relevant)

    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            reciprocal_rank = 1.0 / rank
            break

    return RetrievalMetricResult(
        precision_at_k=precision,
        recall_at_k=recall,
        reciprocal_rank=reciprocal_rank,
        relevant_retrieved=len(hits),
        relevant_total=len(relevant),
        retrieved_count=len(retrieved),
        k=k,
    )


def aggregate_retrieval_metrics(
    metrics: list[RetrievalMetricResult],
) -> dict:
    """Calculate macro-averaged retrieval metrics."""

    if not metrics:
        return {
            "query_count": 0,
            "precision_at_k": None,
            "recall_at_k": None,
            "mrr": None,
        }

    return {
        "query_count": len(metrics),
        "precision_at_k": sum(
            item.precision_at_k for item in metrics
        ) / len(metrics),
        "recall_at_k": sum(
            item.recall_at_k for item in metrics
        ) / len(metrics),
        "mrr": sum(
            item.reciprocal_rank for item in metrics
        ) / len(metrics),
    }


def evaluate_similarity_thresholds(
    observations: list[
        tuple[list[tuple[str, float]], list[str]]
    ],
    thresholds: list[float],
    k: int,
) -> dict:
    """Evaluate offline score thresholds without changing retrieval."""

    if not isinstance(observations, list):
        raise TypeError("observations must be a list.")

    if not isinstance(thresholds, list) or not thresholds:
        raise ValueError("thresholds must be a non-empty list.")

    if len(thresholds) != len(set(thresholds)):
        raise ValueError("Thresholds must be unique.")

    for threshold in thresholds:
        if (
            not isinstance(threshold, (int, float))
            or isinstance(threshold, bool)
            or not -1.0 <= threshold <= 1.0
        ):
            raise ValueError(
                "Similarity thresholds must be between -1 and 1."
            )

    results = {}

    for threshold in thresholds:
        query_metrics = []

        for scored_chunks, relevant_ids in observations:
            filtered_ids = [
                chunk_id
                for chunk_id, score in scored_chunks
                if score >= threshold
            ]

            query_metrics.append(
                evaluate_retrieval(
                    retrieved_chunk_ids=filtered_ids,
                    relevant_chunk_ids=relevant_ids,
                    k=k,
                )
            )

        results[str(threshold)] = aggregate_retrieval_metrics(
            query_metrics
        )

    return results
