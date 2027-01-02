import argparse
import asyncio
from pathlib import Path

from backend.app.embeddings.model import EmbeddingModel
from backend.app.evaluation.dataset import load_dataset
from backend.app.evaluation.evaluator import EvaluationRunner
from backend.app.evaluation.reporting import (
    build_report,
    write_report,
)
from backend.app.llm.config import LLMSettings
from backend.app.llm.factory import create_llm_client
from backend.app.rag.citation_validator import CitationValidator
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.pipeline import RAGPipeline
from backend.app.rag.prompt_builder import PromptBuilder
from backend.app.retrieval.retriever import RetrievalPipeline


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_DATASET = (
    PROJECT_ROOT / "data" / "evaluation" / "haystek_evaluation.json"
)

DEFAULT_RETRIEVAL_REPORT = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "reports"
    / "haystek_retrieval_report.json"
)

DEFAULT_LLM_REPORT = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "reports"
    / "haystek_llm_report.json"
)

DEFAULT_INDEX = (
    PROJECT_ROOT / "data" / "processed" / "vector_index"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate PlacementDesk AI retrieval and RAG quality."
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--index",
        type=Path,
        default=DEFAULT_INDEX,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Output JSON report path. If omitted, a separate default "
            "path is selected for retrieval-only and LLM evaluation."
        ),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Run full RAG evaluation using the configured LLM.",
    )

    parser.add_argument(
        "--input-price-per-million-tokens",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--output-price-per-million-tokens",
        type=float,
        default=None,
    )

    return parser.parse_args()


def resolve_output_path(args) -> Path:
    """Resolve an explicit or mode-specific report output path."""

    if args.output is not None:
        return args.output

    if args.with_llm:
        return DEFAULT_LLM_REPORT

    return DEFAULT_RETRIEVAL_REPORT


async def run_evaluation(args):
    dataset = load_dataset(args.dataset)

    embedding_model = EmbeddingModel()

    retriever = RetrievalPipeline.load(
        embedding_model=embedding_model,
        storage_dir=args.index,
    )

    rag_pipeline = None
    llm_client = None

    try:
        if args.with_llm:
            settings = LLMSettings()
            llm_client = create_llm_client(settings)

            rag_pipeline = RAGPipeline(
                retriever=retriever,
                llm_client=llm_client,
                context_builder=ContextBuilder(),
                prompt_builder=PromptBuilder(),
                citation_validator=CitationValidator(),
            )

        runner = EvaluationRunner(
            retriever=retriever,
            rag_pipeline=rag_pipeline,
        )

        run = await runner.evaluate(
            dataset=dataset,
            top_k=args.top_k,
        )

        report = build_report(
            dataset=dataset,
            run=run,
            input_price_per_million_tokens=(
                args.input_price_per_million_tokens
            ),
            output_price_per_million_tokens=(
                args.output_price_per_million_tokens
            ),
        )

        output_path = write_report(
            report=report,
            output_path=resolve_output_path(args),
        )

        print("\n========== EVALUATION SUMMARY ==========")
        print(f"Dataset: {report.dataset_name}")
        print(f"Version: {report.dataset_version}")
        print(f"Total cases: {report.total_cases}")
        print(f"Top K: {report.top_k}")

        print("\nRetrieval:")
        print(report.retrieval)

        if report.abstention is not None:
            print("\nAbstention:")
            print(report.abstention)

        print("\nLatency:")
        print(report.latency)

        print("\nToken usage:")
        print(report.token_usage)

        print(f"\nEstimated cost: {report.estimated_cost_usd}")
        print(f"\nReport saved to: {output_path}")

    finally:
        if llm_client is not None:
            await llm_client.close()


def main():
    args = parse_args()

    if args.top_k <= 0:
        raise SystemExit("--top-k must be positive.")

    asyncio.run(run_evaluation(args))


if __name__ == "__main__":
    main()
