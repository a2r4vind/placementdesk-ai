
# PlacementDesk AI

**An evidence-grounded AI assistant for placement information, built with Retrieval-Augmented Generation (RAG) and production-oriented engineering practices.**

PlacementDesk AI aims to make placement information easier to discover, understand, and use. The project explores how document intelligence, semantic retrieval, and evidence-grounded AI can help students navigate job opportunities and support college placement teams.

> Currently under active development. The implemented engineering scope covers document ingestion, semantic retrieval, the RAG workflow, and FastAPI integration. The complete two-sided placement intelligence platform is the longer-term product vision.

---

## Table of Contents

- [The Problem](#the-problem)
- [Project Vision](#project-vision)
- [Current Implementation](#current-implementation)
- [System Architecture](#system-architecture)
- [RAG Workflow](#rag-workflow)
- [Technology Stack](#technology-stack)
- [Getting Started](#getting-started)
- [API Documentation](#api-documentation)
- [Testing](#testing)
- [Engineering Milestones](#engineering-milestones)
- [Current Limitations](#current-limitations)
- [Roadmap](#roadmap)

---

## The Problem

During my final year of college, company job descriptions were frequently shared as PDF documents in our college placement WhatsApp group.

For every opportunity, students had to manually inspect the documents to identify:

- Job roles and responsibilities.
- Eligibility criteria.
- Required technical and non-technical skills.
- Salary information, when available.
- Application deadlines.

Finding relevant opportunities across multiple documents was time-consuming, particularly alongside academics, examinations, and extracurricular activities.

I realized that this was not just an individual inconvenience. It was a recurring information-discovery problem that students across colleges could experience.

**PlacementDesk AI started with a simple question:**

*What if placement information could be centralized, searchable, and accessible through an intelligent assistant?*

---

## Project Vision

PlacementDesk AI is envisioned as a two-sided placement intelligence platform.

### 1. Student Experience

The intended student-facing experience includes:

- Resume and profile management.
- Exploring company job descriptions.
- Discovering relevant job opportunities.
- Understanding job responsibilities and eligibility requirements.
- Comparing candidate skills against job requirements.
- Accessing salary and deadline information when available in source documents.
- Asking natural-language questions about placement documents.

Example:

> Based on my resume, which job opportunities are most relevant to my profile?

### 2. College Placement Team Experience

The intended placement-team experience includes:

- Centralized company job description management.
- Structured recruitment and eligibility information.
- Easier access to placement-related information.
- Student application statistics by company and role.
- Placement trends and reporting.

Example:

> How many students applied for a particular company's job role?

**These are product goals, not claims that the complete dashboards or workflows have already been implemented.**

---

## Current Implementation

The project is being developed incrementally, with an emphasis on engineering fundamentals, modular architecture, validation, and reliability.

### Implemented capabilities

| Component | Current implementation |
|---|---|
| Document ingestion | Document extraction and processing pipeline |
| Text processing | Cleaning, chunking, and metadata handling |
| Embeddings | Sentence Transformers |
| Embedding model | `all-MiniLM-L6-v2` |
| Vector representation | 384-dimensional normalized embeddings |
| Retrieval | Local semantic vector retrieval |
| RAG context | Context construction from retrieved evidence |
| Prompt engineering | Structured RAG prompt construction |
| LLM integration | Asynchronous Groq client |
| Answer validation | Structured response and citation ID validation |
| API | FastAPI query endpoint |
| Testing | Unit, integration, and API-level automated tests |

### Important implementation detail

The citation validator currently checks whether citation IDs in an answer correspond to retrieved context entries.

It does **not** independently establish that every cited passage semantically entails the associated claim. This distinction is important when evaluating evidence-grounded generation.

---

## System Architecture

The current implementation follows a modular architecture that separates document processing, retrieval, RAG orchestration, LLM integration, and API responsibilities.

```mermaid
flowchart TD
    A["Placement Documents"] --> B["Document Ingestion"]
    B --> C["Text Processing and Chunking"]
    C --> D["Embedding Generation"]
    D --> E["Local Vector Index"]

    F["User Query"] --> G["FastAPI Query Endpoint"]
    G --> H["RAG Pipeline"]
    H --> I["Semantic Retrieval"]
    E --> I

    I --> J["Context Builder"]
    J --> K["Prompt Builder"]
    K --> L["Groq LLM"]
    L --> M["Structured Answer"]
    M --> N["Citation ID Validation"]
    N --> O["API Response"]
```

### Query lifecycle

1. The API receives a natural-language query.
2. The retrieval component searches the local vector index.
3. Relevant document chunks are retrieved.
4. The context builder prepares evidence for the language model.
5. The prompt builder constructs the LLM request.
6. The Groq-powered LLM generates a structured response.
7. Citation IDs are validated against the retrieved context.
8. The API returns the RAG response.

The application initializes its LLM client, embedding model, retriever, and RAG pipeline through the FastAPI application lifespan.

---

## RAG Workflow

The RAG implementation is organized into distinct responsibilities.

### Document processing

Documents are processed into smaller chunks suitable for semantic retrieval. The ingestion pipeline extracts text and retains relevant document metadata.

### Embedding generation

The project uses:

`sentence-transformers/all-MiniLM-L6-v2`

Each text chunk is represented by a normalized 384-dimensional embedding.

### Semantic retrieval

The query is embedded and compared with the locally persisted vector representations to retrieve relevant document chunks.

### Context construction

Retrieved evidence is assembled into a structured context for answer generation.

### Prompt construction

The prompt builder separates system instructions from user input and retrieved evidence. Retrieved document content is treated as untrusted evidence rather than instructions.

### Answer generation and validation

The Groq LLM generates a structured response. Citation IDs are checked against the available retrieval context before the response is returned.

---

## Technology Stack

| Category | Technology |
|---|---|
| Language | Python 3.13 |
| API framework | FastAPI |
| Data validation | Pydantic |
| Configuration | Pydantic Settings |
| LLM provider | Groq |
| Current LLM | `openai/gpt-oss-20b` |
| Embedding framework | Sentence Transformers |
| Embedding model | `all-MiniLM-L6-v2` |
| Numerical processing | NumPy |
| PDF processing | pypdf |
| ASGI server | Uvicorn |
| Testing | pytest |
| Version control | Git and GitHub |

---

## Getting Started

### Prerequisites

- Python 3.13 or compatible Python 3.x environment.
- Git.
- A Groq API key.
- A compatible locally persisted vector index for meaningful retrieval.

### 1. Clone the repository

```bash
git clone https://github.com/a2r4vind/placementdesk-ai.git

cd placementdesk-ai
```

### 2. Create a virtual environment

Linux / Ubuntu / WSL:

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the repository root:

```bash
touch .env
```

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

The application uses the Groq provider and the configured model `openai/gpt-oss-20b`.

**Security:** Never commit your `.env` file or expose API keys in source code, screenshots, logs, or public documentation.

### 5. Configure the vector index

The application uses a locally persisted vector index.

Default index directory:

```text
data/processed/vector_index/
```

To use a different location, configure:

```env
PLACEMENTDESK_VECTOR_INDEX_DIR=/path/to/your/vector_index
```

A compatible index must be available for document-based retrieval. The repository's local document and vector-index artifacts may need to be generated separately; do not assume that a fresh clone already contains them.

### 6. Start the API server

From the repository root:

```bash
uvicorn backend.app.main:app --reload
```

The development server will be available at:

```text
http://127.0.0.1:8000
```

### 7. Explore the API

FastAPI interactive documentation:

```text
http://127.0.0.1:8000/docs
```

Alternative OpenAPI documentation:

```text
http://127.0.0.1:8000/redoc
```

---

## API Documentation

The current API exposes the following endpoints.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Root endpoint |
| GET | `/health` | Health check |
| POST | `/api/v1/query` | Submit a question to the RAG pipeline |

### Query endpoint

**Endpoint:**

```http
POST /api/v1/query
```

**Request body:**

```json
{
  "query": "What are the eligibility requirements mentioned in the job description?",
  "top_k": 3
}
```

Parameters:

| Parameter | Description | Validation |
|---|---|---|
| `query` | Natural-language question | Must not be empty or whitespace |
| `top_k` | Number of retrieval results | Integer between 1 and 20 |

### Example using cURL

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the eligibility requirements mentioned in the job description?",
    "top_k": 3
  }'
```

The endpoint returns a structured RAG response.

For the exact response schema, field definitions, and interactive request testing, use the application's `/docs` endpoint.

### Validation and error handling

| HTTP status | Meaning |
|---|---|
| 200 | Request processed successfully |
| 422 | Request validation failed |
| 502 | RAG pipeline or upstream processing error |

The API rejects invalid query inputs and out-of-range `top_k` values through request validation.

---

## Testing

Automated tests are an important part of the development process.

At the completion of Milestone M4 (RAG Workflow and API Integration), the project had:

**329 automated tests passed.**

The test suite covers components including:

- RAG schemas and validation.
- Context construction.
- Prompt construction.
- Citation ID validation.
- API request validation.
- API integration.
- Application initialization and lifecycle behavior.

Run the test suite from the repository root:

```bash
python -m pytest -q
```

For verbose output:

```bash
python -m pytest -v
```

The reported 329-test result is the verified milestone result at M4 completion, not a claim about every future revision of the project.

---

## Engineering Milestones

The project is organized into incremental engineering milestones.

| Milestone | Description | Status |
|---|---|---|
| M1 | Project foundation | Completed |
| M2 | Document ingestion and processing | Completed |
| M3 | Embeddings and semantic retrieval | Completed |
| M4 | RAG workflow and FastAPI integration | Completed |
| M5 | RAG evaluation and quality measurement | In progress |

### Engineering priorities

The development process emphasizes:

- Modular and maintainable architecture.
- Explicit data validation.
- Evidence-grounded answer generation.
- Controlled handling of untrusted document content.
- Automated testing.
- Clear separation of implemented features and future goals.

---

## Current Limitations

PlacementDesk AI is an actively evolving engineering project. The following limitations are important to understand:

- The complete student and placement-team platform is not yet implemented.
- Resume-to-job matching and personalized recommendations remain part of the product vision.
- Placement analytics and student application tracking are not yet implemented as complete workflows.
- The current query API depends on a locally available vector index.
- The current citation validator checks citation ID membership, not semantic entailment.
- RAG evaluation and systematic quality measurement are under development.
- Production deployment, real-user validation, and operational monitoring remain future engineering priorities.

These limitations are being addressed incrementally through the project roadmap.

---

## Roadmap

The broader engineering roadmap includes:

- RAG evaluation datasets and quality metrics.
- Retrieval and answer-quality measurement.
- Improved grounding and citation verification.
- Reliability and guardrail improvements.
- Latency, cost, and observability instrumentation.
- Containerization and deployment.
- Real-world validation with representative placement documents.
- Expansion toward the complete student and placement-team experience.

---

## Project Status

**Actively under development.**

PlacementDesk AI is being built as a practical Applied AI engineering project, with a focus on moving beyond a basic LLM demonstration toward a modular, testable, evidence-grounded application.

The goal is not simply to generate answers, but to build a system that can retrieve relevant information, ground its responses in source documents, validate its outputs, and evolve toward real-world usefulness.

---

## Connect

**Developer:** Arvind Kumar Verma

- Portfolio: [Arvind Kumar Verma](https://arvindkumarverma.vercel.app/)
- GitHub: [a2r4vind](https://github.com/a2r4vind)
- LinkedIn: [Arvind Kumar Verma](https://www.linkedin.com/in/arvind-kumar-verma-4b43b9355/)

---

*Building incrementally with curiosity, engineering discipline, and a focus on solving a real-world problem.*
