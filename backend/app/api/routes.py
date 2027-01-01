from fastapi import APIRouter, Depends

from backend.app.api.dependencies import get_rag_pipeline
from backend.app.api.schemas import QueryRequest
from backend.app.rag.pipeline import RAGPipeline
from backend.app.rag.schemas import RAGResponse


router = APIRouter(
    prefix="/api/v1",
    tags=["RAG"],
)


@router.post(
    "/query",
    response_model=RAGResponse,
    summary="Ask a placement-related question",
    description=(
        "Retrieves relevant placement documents and generates "
        "an evidence-grounded answer with citations."
    ),
)
async def query_documents(
    request: QueryRequest,
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> RAGResponse:
    """Execute the RAG pipeline for a user query."""

    return await rag_pipeline.run(
        query=request.query,
        top_k=request.top_k,
    )
