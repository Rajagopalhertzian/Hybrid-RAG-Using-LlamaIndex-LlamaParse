# RAG Document Q&A Platform (LlamaIndex + LlamaParse + Qdrant + Groq)

A production-grade **Retrieval-Augmented Generation (RAG)** platform for multi-tenant enterprise document Q&A (e.g., an internal **Policy Bot**). Built with **LlamaCloud Parse v2** for PDF/document parsing, **LlamaIndex** for chunking & orchestration, **HuggingFace `sentence-transformers`** for local zero-cost embeddings & cross-encoder reranking, **Qdrant** for multi-tenant vector storage, **BM25 + RRF** for hybrid search, **Groq (`openai/gpt-oss-120b`)** for low-latency grounded inference, and a **React + TypeScript + Nginx** web UI.

---

## Key Capabilities

- **Multi-Format Ingestion:** Async parsing via LlamaParse (PDFs, complex tables/layouts), `python-docx` (DOCX), and UTF-8 readers (Markdown/TXT) with `tenacity` exponential-backoff retries.
- **Contextual Chunking:** Sentence-aware splitting (`SentenceSplitter`) with prepended `[Document | Section | Page]` headers to preserve context across chunk boundaries.
- **Hybrid Search + Reranking:** Combines Qdrant dense semantic search + `BM25Okapi` keyword search merged via **Reciprocal Rank Fusion (RRF)**, followed by Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`).
- **Grounded Generation & Citations:** Deterministic Groq LLM prompting enforcing strict context adherence and `[Source: file, Page N]` citations, plus SSE token streaming.
- **Multi-Tenancy & Lifecycle:** JWT-authenticated tenant isolation (`documents_<tenant_id>` Qdrant collections), document listing, replacement (`PUT`), and vector-level deletion (`DELETE`).
- **Security & Guardrails:** Prompt-injection detection, file type/size validation, PII redaction (`SSN`, `credit_card`, `email`, `phone`), hallucination risk scoring, and sliding-window rate limiting.
- **Caching & Observability:** Redis response/embedding caching with automatic in-memory fallback, Prometheus `/metrics`, OpenTelemetry tracing, and structured JSON/console logging with `X-Request-ID`.
- **Deployment Ready:** Dockerfiles, Docker Compose (`api` + `ui` + `qdrant` + `redis`), Kubernetes manifests (Ingress, TLS, HPA), and GitHub Actions CI/CD.

---

## Project Structure

```text
rag-doc-qa/
├── frontend/               # React + TypeScript + Vite SPA + Nginx reverse-proxy config
├── src/
│   ├── core/               # Config, LlamaCloud v2 parser, chunker, HF embedder, Qdrant store,
│   │                       # hybrid retriever (vector+BM25+RRF), cross-encoder reranker, query engine
│   ├── api/                # FastAPI app, middleware, dependencies, /auth, /upload, /documents, /query, /health
│   ├── workers/            # Async background ingestion worker + JSON task status store
│   ├── security/           # JWT auth, bcrypt hashing, prompt injection & PII guardrails
│   ├── cache/              # Redis + in-memory fallback cache with per-tenant invalidation
│   └── observability/      # Prometheus metrics, OpenTelemetry tracing, structured logging
├── tests/
│   ├── unit/               # Parser, chunker, BM25/RRF, guardrails, cache, auth unit tests
│   ├── integration/        # FastAPI TestClient end-to-end & tenant isolation tests
│   └── evaluation/         # Recall@K, MRR, and Answer Token F1 evaluation harness
├── data/sample_docs/       # Sample company travel policy & handbook for immediate testing
├── infra/
│   ├── docker/             # Dockerfile.api, Dockerfile.ui, docker-compose.yml
│   ├── k8s/                # Namespace, ConfigMap, Secret, Deployments, Services, Ingress, HPA
│   └── ci/                 # GitHub Actions (lint -> test -> build -> deploy)
├── docs/                   # Architecture deep-dive, interview talking points, production runbook
└── scripts/setup.py        # One-command local environment & Qdrant bootstrap
```

---

## Quick Start (Local)

### 1. Configure Environment
```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY, LLAMA_CLOUD_API_KEY, and JWT_SECRET_KEY
```

### 2. Full Stack via Docker Compose (Recommended)
```bash
docker compose -f infra/docker/docker-compose.yml up --build -d
```
- **React Chat UI:** http://localhost:8501
- **FastAPI Swagger Docs:** http://localhost:8000/docs
- **Qdrant Dashboard:** http://localhost:6333/dashboard

### 3. Or Run Locally (API + Vite Dev UI)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/Mac: source .venv/bin/activate
pip install -e ".[dev]"

# Terminal 1 — FastAPI backend (http://localhost:8000/docs)
uvicorn src.api.main:app --reload --port 8000

# Terminal 2 — React dev server (http://localhost:5173)
cd frontend && npm install && npm run dev
```

### 4. Run Tests & Evaluation
```bash
pytest -v
python -m tests.evaluation.eval_rag
```

---

## Documentation
- [Architecture Deep Dive](docs/architecture.md)
- [Interview Guide & Talking Points](docs/interview_guide.md)
- [Production Operations Runbook](docs/runbook.md)
