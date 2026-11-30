# Interview Preparation & Talking Points

Use this guide to walk interviewers through design decisions, trade-offs, and production readiness of the **RAG Document Q&A Platform**.

---

## 1. 60-Second Elevator Pitch
> "I built a multi-tenant enterprise RAG Document Q&A platform using **LlamaParse**, **LlamaIndex**, **Qdrant**, and **Groq**. Documents are parsed asynchronously into clean Markdown, chunked with contextual headers, and indexed into tenant-isolated Qdrant collections using local HuggingFace embeddings. At query time, we run two-stage hybrid retrieval—combining dense vector search and BM25 via Reciprocal Rank Fusion, followed by cross-encoder reranking—and generate cited answers with Groq's Llama 3 70B. Around the core pipeline, I implemented JWT tenant auth, prompt-injection and PII guardrails, Redis caching with in-memory fallback, Prometheus/OpenTelemetry observability, and Kubernetes deployment manifests."

---

## 2. Key Technical Decisions & Why

| Decision | Choice Made | Trade-off / Alternative | How to Explain in Interview |
| :--- | :--- | :--- | :--- |
| **Document Parser** | **LlamaParse** (PDF) + `python-docx` / UTF-8 | `PyPDF2` / `pdfplumber` | Standard PDF extractors scramble multi-column layouts and tables. LlamaParse converts complex tables into Markdown, dramatically improving retrieval quality. |
| **Chunking** | `SentenceSplitter` + **Contextual Headers** | Fixed-token slicing | Prepending `[Document \| Page]` prevents orphaned chunks (e.g., a bullet list whose heading was on the previous chunk) from losing semantic meaning. |
| **Embeddings** | Local `all-MiniLM-L6-v2` (384-d) | OpenAI `text-embedding-3-small` | Zero API cost, no data leaves the VPC during embedding, and 384-d vectors keep Qdrant memory footprint small (~4x smaller than 1536-d). Easily swappable via `EmbeddingService`. |
| **Retrieval** | **Hybrid (Vector + BM25 + RRF) + Cross-Encoder** | Vector-only top-k | Dense vectors miss exact acronyms, SKUs, or policy codes (e.g. `FY2026-TRV`); BM25 catches exact lexical matches. RRF fuses rankings without needing score normalization. A cross-encoder then re-scores the top candidates jointly for high precision. |
| **LLM Inference** | **Groq (`llama3-70b-8192`)** | OpenAI GPT-4o / local vLLM | Groq's LPU architecture gives sub-second time-to-first-token, making interactive chat and SSE streaming feel instant while staying OpenAI-SDK compatible via `llama-index-llms-groq`. |
| **Multi-Tenancy** | Separate Qdrant collection per tenant + JWT check | Single collection + payload filter | Collection-per-tenant guarantees hard isolation (`documents_<tenant_id>`) and allows instant per-tenant deletion or backup, verified against the user's JWT claims. |
| **Caching** | Redis + In-Memory TTL fallback | No cache | Caches frequent stateless answers per tenant (`rag:resp:<tenant>:<sha256>`), saving LLM latency and tokens, and automatically invalidates on document upload/update/delete. |

---

## 3. Common Interview Follow-up Questions

### Q: How do you prevent hallucinations?
1. **Strict system prompt** instructing the LLM to answer *only* from retrieved excerpts and say *"I don't have enough information"* if absent.
2. **Mandatory citations** (`[Source: filename, Page N]`) returned alongside raw source text in the API response so users can verify.
3. **Post-generation heuristic check** (`OutputGuardrail.check_hallucination_risk`) comparing response token overlap against retrieved passages.
4. **Offline evaluation harness** (`tests/evaluation/eval_rag.py`) tracking **Recall@K**, **MRR**, and **Answer F1**.

### Q: What happens when a policy PDF is updated?
- `PUT /api/v1/documents/{doc_id}` deletes all existing vector points matching `doc_id` in Qdrant (`Filter(must=[FieldCondition(key="doc_id", ...)])`), removes the stale registry record, re-ingests the new version, and calls `cache.invalidate_tenant_cache(tenant_id)` so stale answers are never served.

### Q: How would you scale this to 10M+ chunks and 1,000 concurrent users?
- Move the asyncio background worker in `src/workers/tasks.py` to **Celery / RabbitMQ / SQS** workers scaling independently on CPU/GPU nodes.
- Replace JSON-backed `DocumentRegistry` and `UserManager` with **PostgreSQL**.
- Enable **Qdrant distributed mode** (sharding + replication) and move `BM25` to **Elasticsearch / Qdrant sparse vectors** instead of in-memory `BM25Okapi`.
- Use Redis-backed `slowapi` rate limiting across FastAPI replicas behind the Kubernetes HPA (`infra/k8s/deployment.yaml`).
