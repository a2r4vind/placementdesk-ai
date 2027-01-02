from backend.app.evaluation.schemas import (
    AbstentionMetrics,
    EvaluationCaseResult,
)


def evaluate_abstention(
    results: list[EvaluationCaseResult],
    answerability: dict[str, bool],
) -> AbstentionMetrics:
    """Evaluate abstention behavior against annotated answerability."""

    if not isinstance(results, list):
        raise TypeError("results must be a list.")

    if not isinstance(answerability, dict):
        raise TypeError("answerability must be a dictionary.")

    true_abstentions = 0
    correct_answers = 0
    false_abstentions = 0
    unsupported_answers = 0

    answerable_count = 0
    unanswerable_count = 0

    for result in results:
        if result.case_id not in answerability:
            raise ValueError(
                f"Missing answerability label for {result.case_id}."
            )

        if result.abstained is None:
            continue

        is_answerable = answerability[result.case_id]

        if is_answerable:
            answerable_count += 1

            if result.abstained:
                false_abstentions += 1
            else:
                correct_answers += 1

        else:
            unanswerable_count += 1

            if result.abstained:
                true_abstentions += 1
            else:
                unsupported_answers += 1

    evaluated_count = (
        true_abstentions
        + correct_answers
        + false_abstentions
        + unsupported_answers
    )

    accuracy = (
        (true_abstentions + correct_answers) / evaluated_count
        if evaluated_count
        else 0.0
    )

    precision = (
        true_abstentions
        / (true_abstentions + false_abstentions)
        if true_abstentions + false_abstentions
        else 0.0
    )

    recall = (
        true_abstentions
        / (true_abstentions + unsupported_answers)
        if true_abstentions + unsupported_answers
        else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    false_abstention_rate = (
        false_abstentions / answerable_count
        if answerable_count
        else 0.0
    )

    false_answer_rate = (
        unsupported_answers / unanswerable_count
        if unanswerable_count
        else 0.0
    )

    return AbstentionMetrics(
        true_abstentions=true_abstentions,
        correct_answers=correct_answers,
        false_abstentions=false_abstentions,
        unsupported_answers=unsupported_answers,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        false_abstention_rate=false_abstention_rate,
        false_answer_rate=false_answer_rate,
        evaluated_count=evaluated_count,
    )
