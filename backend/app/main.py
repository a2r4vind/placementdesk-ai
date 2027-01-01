import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.app.api.routes import router as api_router
from backend.app.embeddings.model import EmbeddingModel
from backend.app.llm.config import LLMSettings
from backend.app.llm.exceptions import (
    LLMAuthenticationError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
)
from backend.app.llm.factory import create_llm_client
from backend.app.rag.citation_validator import CitationValidator
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.exceptions import RAGResponseError
from backend.app.rag.pipeline import RAGPipeline
from backend.app.rag.prompt_builder import PromptBuilder
from backend.app.retrieval.retriever import RetrievalPipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_VECTOR_INDEX_DIR = (
    PROJECT_ROOT / "data" / "processed" / "vector_index"
)

VECTOR_INDEX_DIR = Path(
    os.getenv(
        "PLACEMENTDESK_VECTOR_INDEX_DIR",
        str(DEFAULT_VECTOR_INDEX_DIR),
    )
).expanduser()

if not VECTOR_INDEX_DIR.is_absolute():
    VECTOR_INDEX_DIR = PROJECT_ROOT / VECTOR_INDEX_DIR

VECTOR_INDEX_DIR = VECTOR_INDEX_DIR.resolve()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize application dependencies during startup
    and release external resources during shutdown.
    """

    settings = LLMSettings()
    llm_client = create_llm_client(settings)

    try:
        embedding_model = EmbeddingModel()

        retriever = RetrievalPipeline.load(
            embedding_model=embedding_model,
            storage_dir=VECTOR_INDEX_DIR,
        )

        rag_pipeline = RAGPipeline(
            retriever=retriever,
            llm_client=llm_client,
            context_builder=ContextBuilder(),
            prompt_builder=PromptBuilder(),
            citation_validator=CitationValidator(),
        )

        app.state.llm_client = llm_client
        app.state.embedding_model = embedding_model
        app.state.retriever = retriever
        app.state.rag_pipeline = rag_pipeline

        yield

    finally:
        await llm_client.close()


app = FastAPI(
    title="PlacementDesk AI",
    description=(
        "An evidence-grounded AI assistant "
        "for placement-related information."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


app.include_router(api_router)


@app.get("/")
def root():
    return {
        "project": "PlacementDesk AI",
        "status": "running",
        "version": "0.1.0",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "The application is running smoothly.",
    }


@app.exception_handler(RAGResponseError)
async def rag_response_error_handler(
    request: Request,
    exc: RAGResponseError,
):
    """Handle malformed structured responses from the RAG pipeline."""

    return JSONResponse(
        status_code=502,
        content={
            "error": "rag_response_error",
            "message": (
                "The answer provider returned an invalid "
                "structured response."
            ),
        },
    )


@app.exception_handler(LLMProviderError)
async def llm_provider_error_handler(
    request: Request,
    exc: LLMProviderError,
):
    """Map provider failures to appropriate HTTP responses."""

    if isinstance(exc, LLMRateLimitError):
        status_code = 503
        error_code = "llm_rate_limit"

    elif isinstance(exc, LLMTimeoutError):
        status_code = 504
        error_code = "llm_timeout"

    elif isinstance(
        exc,
        (LLMAuthenticationError, LLMResponseError),
    ):
        status_code = 502
        error_code = "llm_provider_error"

    else:
        status_code = 502
        error_code = "llm_provider_error"

    return JSONResponse(
        status_code=status_code,
        content={
            "error": error_code,
            "message": (
                "The language model service could not "
                "complete the request."
            ),
        },
    )
