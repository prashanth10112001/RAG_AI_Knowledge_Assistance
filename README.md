
# AI Knowledge Assistant — RAG

A document-grounded AI knowledge assistant built using
Retrieval-Augmented Generation (RAG), Google Gemini,
PostgreSQL, pgvector and a modular Python backend.

The project enables users to ingest documents, retrieve relevant
evidence and generate grounded answers with traceable citations.
It also implements refusal mechanisms for questions that cannot
be answered from the available document context.

## Project Status

Currently completed through Phase 3:

- Phase 1 — Core RAG implementation
- Phase 2 — Evaluation and retrieval optimization
- Phase 3 — PostgreSQL integration and backend restructuring

Upcoming:

- Phase 4 — Backend engineering and FastAPI
- Phase 5 — Frontend development
- Phase 6 — Production readiness

The current application is accessible through a command-line
interface. HTTP APIs, authentication, workspace isolation,
asynchronous ingestion and the web frontend are not yet
implemented.

## Implemented Features

### Document Ingestion

- PDF text extraction with original page-number preservation.
- Recursive text chunking with configurable overlap.
- Batched document embedding generation.
- SHA-256 document deduplication.
- Transactional PostgreSQL ingestion.
- Persistent document and chunk metadata.
- Embedding validation before database insertion.

### Retrieval

- Semantic vector similarity search using pgvector.
- PostgreSQL full-text keyword search.
- Strict keyword search with relaxed OR fallback.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Adaptive query rewriting.
- Similarity-based retrieval guardrail.
- Optional document-level filtering.
- Reuse of existing vector retrieval candidates.

### Answer Generation

- Document-grounded Gemini generation.
- Numbered inline citations.
- Citation normalization and validation.
- Source filename, page and chunk metadata.
- Refusal when supporting evidence is insufficient.
- Separation of operational failures from knowledge refusals.

### Backend Engineering

- Modular monolith architecture.
- Centralized Pydantic settings.
- SQLAlchemy ORM and connection pooling.
- Repository and service layers.
- Shared Gemini client lifecycle.
- Retry handling for provider rate limits and server errors.
- Alembic database migrations.
- Docker-based PostgreSQL development environment.
- Explicit historical implementation isolation.

### Evaluation

- Baseline and optimized RAG experiments.
- Retrieval Hit@K and Mean Reciprocal Rank.
- Answer correctness and refusal evaluation.
- Assistant-assisted manual faithfulness review.
- Citation reference integrity verification.
- Latency and provider-operation measurements.
- HNSW retrieval benchmarks.
- Component, parity and integration verification.

## Technology Stack

| Component | Technology |
| --- | --- |
| Language | Python |
| Embeddings | Google Gemini |
| Answer generation | Google Gemini |
| PDF parsing | PyMuPDF |
| Text splitting | LangChain Text Splitters |
| Database | PostgreSQL 17 |
| Vector search | pgvector |
| Vector index | HNSW |
| Keyword search | PostgreSQL Full-Text Search |
| Keyword index | GIN |
| Rank fusion | Reciprocal Rank Fusion |
| Database driver | Psycopg 3 |
| ORM | SQLAlchemy 2 |
| Migrations | Alembic |
| Configuration | Pydantic Settings |
| Local infrastructure | Docker Compose |
| Application interface | Python argparse CLI |

## Architecture

The application follows a modular monolith architecture.

```mermaid
flowchart TD
    CLI[Modular CLI]

    CLI --> IS[IngestionService]
    CLI --> RAG[RAGService]
    CLI --> DR[DocumentRepository]

    IS --> DP[DocumentParser]
    IS --> CS[ChunkingService]
    IS --> ES[EmbeddingService]
    IS --> DR
    IS --> CR[ChunkRepository]

    RAG --> RS[RetrievalService]
    RAG --> GS[GenerationService]
    RAG --> CIT[CitationService]

    RS --> ES
    RS --> QR[QueryRewritingService]
    RS --> RR[RetrievalRepository]
    RS --> RF[RankFusionService]

    ES --> GEM[GeminiClient]
    QR --> GEM
    GS --> GEM

    DR --> DB[SQLAlchemy]
    CR --> DB
    RR --> DB

    DB --> PG[(PostgreSQL + pgvector)]
    GEM --> API[Gemini API]
```

### Document Ingestion Pipeline

```mermaid
flowchart LR
    A[PDF] --> B[File Hash]
    B --> C{Already Exists?}
    C -->|Yes| D[Return Existing Document]
    C -->|No| E[Extract Text]
    E --> F[Chunk Text]
    F --> G[Generate Embeddings]
    G --> H[Validate Embeddings]
    H --> I[Transactional Database Insert]
```

### Question Answering Pipeline

```mermaid
flowchart TD
    A[User Question] --> B[Query Embedding]
    B --> C[Vector Retrieval]
    C --> D{Adaptive Rewrite Needed?}

    D -->|Yes| E[Rewrite and Re-evaluate]
    D -->|No| F[Selected Search Query]
    E --> F

    F --> G{Similarity Guardrail}
    G -->|Insufficient| H[Refusal]
    G -->|Passed| I[Hybrid Retrieval]

    I --> J[RRF Top-K Context]
    J --> K[Grounded Generation]
    K --> L[Citation Validation]

    L -->|Valid Answer| M[Answer and Sources]
    L -->|Unsupported| H
```

## Repository Structure

```text
.
├── .env.example
├── .gitignore
├── docker-compose.yml
├── README.md
├── backend/
│   ├── .env.example
│   ├── requirements.txt
│   ├── alembic.ini
│   ├── alembic/
│   ├── app/
│   │   ├── cli.py
│   │   ├── core/
│   │   ├── db/
│   │   ├── integrations/
│   │   ├── models/
│   │   ├── repositories/
│   │   └── services/
│   ├── data/
│   │   └── sample.pdf
│   └── legacy/
└── eval/
    ├── dataset.json
    ├── dataset_v2.json
    ├── evaluate_modular_rag.py
    ├── review_modular_results.py
    ├── test_legacy_independence.py
    ├── results/
    └── ...
```

### Layer Responsibilities

| Layer | Responsibility |
| --- | --- |
| CLI | Argument handling and output presentation |
| Core | Application configuration and constants |
| Services | Application business logic |
| Repositories | Database access and retrieval queries |
| Integrations | External AI provider communication |
| Models | ORM entity definitions |
| DB | Database engine and session lifecycle |
| Alembic | Schema version management |
| Legacy | Historical reference implementation |
| Eval | Experiments, tests and evaluation reports |

The current application and migration code must not depend
on the legacy package. Historical parity and evaluation
scripts may import it explicitly.

## Local Development Setup

### Prerequisites

- Python 3.14
- Docker and Docker Compose
- A valid Google Gemini API key
- Git

Development and verification have been performed using
Python 3.14.10 on Windows with a UCRT64 terminal.

Other operating systems and Python versions have not yet
been comprehensively verified.

### 1. Create environment files

From the repository root:

```bash
cp .env.example .env
cp backend/.env.example backend/.env
```

Configure the root `.env` with a PostgreSQL development
password.

Configure `backend/.env` with your Gemini API key and any
required application configuration overrides.

Never commit actual environment files or credentials.

### 2. Start PostgreSQL

From the repository root:

```bash
docker compose up -d
docker compose ps
```

The local database uses:

- Database: rag_db
- User: rag_user
- Host: 127.0.0.1
- Port: 5432

The PostgreSQL password comes from the root environment file.

The database volume persists across normal container restarts.

### 3. Create the Python environment

```bash
cd backend
python -m venv venv
```

Activate the environment on Windows using Git Bash or UCRT64:

```bash
source venv/Scripts/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The requirements manifest pins direct dependencies to the
versions used during development. It is not yet a complete
transitive dependency lockfile.

### 4. Initialize the database schema

From the backend directory:

```bash
alembic upgrade head
alembic current
alembic check
```

Alembic is the primary schema-management mechanism.

The SQL file in the legacy package is retained only for
historical reference.

### 5. Ingest the sample document

```bash
python -m app.cli ingest data/sample.pdf
```

The first ingestion requires Gemini document embedding requests.

Repeated ingestion of the same file returns the existing
document using SHA-256 deduplication.

### 6. List stored documents

```bash
python -m app.cli documents
```

Copy the document UUID returned by the command.

### 7. Ask a question

Replace YOUR_DOCUMENT_UUID with the actual document UUID.

```bash
python -m app.cli ask \
  "How many layers are in the Transformer encoder?" \
  --document-id YOUR_DOCUMENT_UUID \
  --document-hint "Transformer neural network architecture"
```

The application displays the generated answer, supporting
sources and measured query latency.

### 8. Start an interactive session

```bash
python -m app.cli chat \
  --document-id YOUR_DOCUMENT_UUID \
  --document-hint "Transformer neural network architecture"
```

Type `exit` or `quit` to close the session.

Questions are processed independently. Conversation memory
has not yet been implemented.

### CLI Help

```bash
python -m app.cli --help
python -m app.cli ask --help
python -m app.cli chat --help
```

## Optimized RAG Configuration

| Parameter | Value |
| --- | --- |
| Embedding model | gemini-embedding-001 |
| Embedding dimensions | 768 |
| Generation model | gemini-3.5-flash-lite |
| Generation temperature | 0.2 |
| Chunk size | 500 |
| Chunk overlap | 100 |
| Retrieval mode | Hybrid |
| Top-K | 5 |
| Candidate-K | 10 |
| RRF constant | 60 |
| Similarity threshold | 0.65 |
| Query rewriting threshold | 0.67 |
| HNSW ef_search | 40 |

These settings were selected through experiments on the
existing development document and evaluation dataset.

They are not assumed to be universally optimal for all
document collections.

## Evaluation Results

The current development evaluation uses the paper
"Attention Is All You Need" and an 18-question dataset
containing 13 answerable and 5 unanswerable questions.

### Final Modular RAG Evaluation

| Metric | Result |
| --- | --- |
| Overall correctness | 17/18 (94.44%) |
| Answerable correctness | 12/13 (92.31%) |
| Correct refusal rate | 5/5 (100%) |
| False refusal rate | 1/13 (7.69%) |
| Answer-level faithfulness | 12/12 (100%) |
| Citation reference integrity | 12/12 (100%) |
| Page-level retrieval Hit@5 | 13/13 (100%) |
| Mean Reciprocal Rank | 0.7462 |
| Average latency | 1921.21 ms |
| Median latency | 1268.99 ms |
| Maximum latency | 12418.56 ms |

Correctness and faithfulness were assessed through
assistant-assisted manual review of the generated answers
and cited evidence.

### PostgreSQL Baseline Comparison

| Metric | Original | Modular |
| --- | --- | --- |
| Overall correctness | 94.44% | 94.44% |
| Answerable correctness | 92.31% | 92.31% |
| Correct refusal rate | 100% | 100% |
| Answer-level faithfulness | 100% | 100% |
| Average latency | 1678.14 ms | 1921.21 ms |
| Median latency | 1469.59 ms | 1268.99 ms |

Functional regression testing preserved the measured
answer quality of the original PostgreSQL implementation.

The modular evaluation encountered an HTTP 429 provider
rate-limit error that recovered after a reported
10.14-second retry delay.

Actual measured latency includes this delay.

Although median latency improved in this run, the observed
average latency target was not met.

### Connection Pooling

A local benchmark using 20 iterations measured:

- Raw Psycopg connection and query overhead: 42.3086 ms.
- SQLAlchemy pooled connection and query overhead: 5.3830 ms.
- Observed speedup: approximately 7.86x.

These measurements represent connection and simple query
overhead, not end-to-end RAG performance.

### Evaluation Artifacts

- [Original database evaluation](eval/results/final_database.json)
- [Final modular evaluation](eval/results/final_modular.json)
- [HNSW benchmark](eval/results/hnsw_benchmark.json)
- [Evaluation dataset](eval/dataset_v2.json)

## Verification

Run the following commands from the backend directory
with the virtual environment activated.

### Component and Architecture Checks

```bash
python ../eval/test_document_parser.py
python ../eval/test_chunking_service.py
python ../eval/test_document_repository.py
python ../eval/test_chunk_repository.py
python ../eval/test_citation_service.py
python ../eval/test_rank_fusion_service.py
python ../eval/test_rag_service.py
python ../eval/test_legacy_independence.py
```

These checks require the configured local development
environment but do not intentionally make live Gemini requests.

Some database integration tests create temporary records
and clean them up or roll back their transactions.

### Live RAG Integration

```bash
python ../eval/test_modular_rag_integration.py
```

This test makes real Gemini requests and expects the original
development sample document to be present.

### Full Evaluation

```bash
python ../eval/evaluate_modular_rag.py
```

This command makes real Gemini requests and overwrites
`eval/results/final_modular.json`.

Preserve the existing reviewed report before running it.

Newly generated answers require a new correctness and
faithfulness review. The existing review script contains
labels for the original evaluated run only.

## Known Limitations

- Currently supports PDF ingestion only.
- Single-user development environment.
- Document filtering is not authenticated authorization.
- No HTTP API or web frontend yet.
- No conversation history or contextual follow-up memory.
- No asynchronous ingestion or answer streaming.
- Small single-document development evaluation dataset.
- No independent held-out evaluation completed yet.
- Page-level retrieval metrics may overestimate the
  retrieval of answer-bearing evidence.
- One paraphrased encoder question remains a false refusal
  because the final context lacks the exact answer.
- Valid citation references do not guarantee semantic
  support for every individual claim.
- Some generated answers contain redundant citations.
- Provider rate limits can increase request latency.
- Prompt-injection smoke tests are not comprehensive.
- Fresh-environment and cross-platform installation testing
  remain pending.
- Large-scale and concurrent workload validation remain pending.

## Next Development Phase

Phase 4 will introduce the HTTP backend using FastAPI and
extend the existing services with application-level features,
including authentication, workspace isolation, asynchronous
document processing, caching and observability.

The existing RAG logic will remain separated from the
HTTP presentation layer.
