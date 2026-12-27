from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.llm.config import LLMSettings
from backend.app.llm.factory import create_llm_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage the LLM client's application lifecycle.
    """

    settings = LLMSettings()
    llm_client = create_llm_client(settings)

    app.state.llm_client = llm_client

    try:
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
        "message": "The application is running smoothly."
    }