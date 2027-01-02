from datetime import datetime, timezone

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from backend.app.rag.schemas import RAGResponse


class EvaluationCase(BaseModel):
    """One manually annotated evaluation question."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)

    answerable: bool

    relevant_chunk_ids: list[str] = Field(default_factory=list)

    expected_answer: str | None = None
    expected_facts: list[str] = Field(default_factory=list)

    expected_citation_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_case(self):
        if not self.query.strip():
            raise ValueError("Evaluation query cannot be blank.")

        if len(self.relevant_chunk_ids) != len(
            set(self.relevant_chunk_ids)
        ):
            raise ValueError("Relevant chunk IDs must be unique.")

        if len(self.expected_citation_ids) != len(
            set(self.expected_citation_ids)
        ):
            raise ValueError("Expected citation IDs must be unique.")

        if self.answerable:
            if not self.relevant_chunk_ids:
                raise ValueError(
                    "Answerable cases require relevant chunk IDs."
                )

            if not self.expected_answer or not self.expected_answer.strip():
                raise ValueError(
                    "Answerable cases require an expected answer."
                )

        else:
            if self.relevant_chunk_ids:
                raise ValueError(
                    "Unanswerable cases cannot have relevant chunk IDs."
                )

            if self.expected_citation_ids:
                raise ValueError(
                    "Unanswerable cases cannot have expected citations."
                )

        return self


class EvaluationDataset(BaseModel):
    """Versioned evaluation dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)

    cases: list[EvaluationCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_case_ids(self):
        case_ids = [case.id for case in self.cases]

        if len(case_ids) != len(set(case_ids)):
            raise ValueError("Evaluation case IDs must be unique.")

        return self


class RetrievalMetricResult(BaseModel):
    """Retrieval metrics for one evaluation query."""

    precision_at_k: float = Field(ge=0.0, le=1.0)
    recall_at_k: float = Field(ge=0.0, le=1.0)
    reciprocal_rank: float = Field(ge=0.0, le=1.0)

    relevant_retrieved: int = Field(ge=0)
    relevant_total: int = Field(ge=0)
    retrieved_count: int = Field(ge=0)

    k: int = Field(gt=0)


class AnswerQualityMetrics(BaseModel):
    """Deterministic answer and citation quality measurements."""

    matched_facts: list[str]
    missing_facts: list[str]

    fact_coverage: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    citation_precision: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    citation_recall: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    citation_f1: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )


class AbstentionMetrics(BaseModel):
    """Confusion-matrix metrics using abstention as the positive class."""

    true_abstentions: int = Field(ge=0)
    correct_answers: int = Field(ge=0)

    false_abstentions: int = Field(ge=0)
    unsupported_answers: int = Field(ge=0)

    accuracy: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1: float = Field(ge=0.0, le=1.0)

    false_abstention_rate: float = Field(ge=0.0, le=1.0)
    false_answer_rate: float = Field(ge=0.0, le=1.0)

    evaluated_count: int = Field(ge=0)


class EvaluationCaseResult(BaseModel):
    """Measured outcome for one evaluation case."""

    case_id: str

    retrieved_chunk_ids: list[str] = Field(default_factory=list)

    retrieval_metrics: RetrievalMetricResult | None = None
    answer_metrics: AnswerQualityMetrics | None = None

    abstained: bool | None = None

    retrieval_latency_ms: float = Field(ge=0.0)
    generation_latency_ms: float | None = Field(
        default=None,
        ge=0.0,
    )

    retrieval_scores: list[float] = Field(default_factory=list)

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)

    response: RAGResponse | None = None


class EvaluationRun(BaseModel):
    """Results of one evaluation execution."""

    dataset_name: str
    dataset_version: str

    top_k: int = Field(gt=0)

    evaluated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    results: list[EvaluationCaseResult]


class EvaluationReport(BaseModel):
    """Serializable aggregate evaluation report."""

    dataset_name: str
    dataset_version: str

    evaluated_at: datetime
    top_k: int

    total_cases: int
    answerable_cases: int
    unanswerable_cases: int

    retrieval: dict
    answer_quality: dict | None
    abstention: dict | None
    latency: dict

    similarity_threshold_analysis: dict

    token_usage: dict
    estimated_cost_usd: float | None = None