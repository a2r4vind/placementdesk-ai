from fastapi import Request

from backend.app.rag.pipeline import RAGPipeline


def get_rag_pipeline(request: Request) -> RAGPipeline:
    """Retrieve the initialized RAG pipeline from application state."""

    rag_pipeline = getattr(
        request.app.state,
        "rag_pipeline",
        None,
    )

    if rag_pipeline is None:
        raise RuntimeError(
            "RAG pipeline has not been initialized."
        )

    return rag_pipeline
