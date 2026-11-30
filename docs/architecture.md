# System Architecture

## End-to-End Pipeline

```mermaid
flowchart LR
    U[User / Streamlit UI] -->|JWT + Query / File| API[FastAPI Gateway]
    API -->|Auth & Guardrails| SEC[InputSanitizer / JWT]
    API -->|Upload 202| W[Async Ingestion Worker]
    W -->|PDF| LP[LlamaParse API]
    W -->|DOCX/MD/TXT| FP[Local Parsers]
    LP & FP --> CH[SemanticChunker + Contextual Headers]
    CH --> EMB[HuggingFace all-MiniLM-L6-v2]
    EMB --> QD[(Qdrant Tenant Collection)]

    API -->|Query| CACHE{Redis / Memory Cache}
    CACHE -->|Hit| U
    CACHE -->|Miss| RET[HybridRetriever: Qdrant + BM25 + RRF]
    RET --> RR[Cross-Encoder Reranker]
    RR --> GROQ[Groq Llama3-70B]
    GROQ --> OUT[OutputGuardrail: PII + Grounding Check]
    OUT --> CACHE
    OUT --> U
```

## Five-Stage RAG Architecture

1. **Ingestion (`src/core/parser.py`, `src/workers/tasks.py`)**
   - Files uploaded via `POST /api/v1/upload` are validated (extension, MIME type, 50 MB limit) and queued asynchronously (`202 Accepted` + `job_id`).
   - PDFs are parsed into structured Markdown per page by **LlamaParse** with exponential backoff retries (`tenacity`).
2. **Chunking & Contextual Enrichment (`src/core/chunker.py`)**
   - Documents are split using LlamaIndex's `SentenceSplitter` (`CHUNK_SIZE=512`, `CHUNK_OVERLAP=50`).
   - Contextual headers (`[Document: name | Page: N]`) are prepended to every chunk so embeddings retain document-level identity.
3. **Embedding & Multi-Tenant Storage (`src/core/embedder.py`, `src/core/vector_store.py`)**
   - Embeddings are generated locally via `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, cosine similarity).
   - Each tenant maps to an isolated Qdrant collection (`documents_<tenant_id>`), preventing cross-tenant retrieval leakage.
4. **Two-Stage Hybrid Retrieval & Reranking (`src/core/retriever.py`, `src/core/reranker.py`)**
   - Stage 1 retrieves `SIMILARITY_TOP_K` candidates from both dense vector search (Qdrant) and sparse keyword search (`BM25Okapi`) and merges them via **Reciprocal Rank Fusion (RRF)**:
     $$\text{score}(d) = \sum_{i} \frac{w_i}{k + \text{rank}_i(d)}, \quad k = 60$$
   - Stage 2 scores query–passage pairs jointly using `cross-encoder/ms-marco-MiniLM-L-6-v2` and selects the top `RERANK_TOP_N` passages.
5. **Grounded Generation (`src/core/query_engine.py`)**
   - Reranked passages, optional conversation history, and a strict grounding system prompt are sent to **Groq (`llama3-70b-8192`)** with standard JSON or SSE streaming output.
   - `OutputGuardrail` redacts PII patterns and computes a heuristic grounding score before caching and returning to the user.
