# Production Operations Runbook

## 1. Health & Readiness Checks
- **Liveness:** `GET /health` → returns `{"status": "healthy"}`.
- **Readiness:** `GET /health/ready` → verifies Qdrant connectivity, Redis/in-memory cache status, and query engine initialization.
- **Metrics:** `GET /metrics` → Prometheus exposition format (`rag_http_requests_total`, `rag_llm_call_duration_seconds`, `rag_retrieval_duration_seconds`, `rag_cache_hits_total`, `rag_active_ingestion_jobs`).

## 2. Common Operational Procedures

### Re-running a Failed Ingestion Job
1. Inspect job status via `GET /api/v1/upload/status/{job_id}` (or check `data/tasks.json`).
2. Verify `LLAMA_CLOUD_API_KEY` quota/connectivity if parsing PDFs.
3. Re-submit the file via `POST /api/v1/upload` or `PUT /api/v1/documents/{doc_id}` (idempotent replacement).

### Purging Vectors for a Document or Tenant
- **Single document:** `DELETE /api/v1/documents/{doc_id}` (deletes Qdrant points by `doc_id` payload filter, removes registry entry, and invalidates tenant cache).
- **Entire tenant:** Drop the Qdrant collection `documents_<tenant_id>` via Qdrant API (`DELETE /collections/documents_<tenant_id>`).

### Rotating Secrets (`GROQ_API_KEY`, `LLAMA_CLOUD_API_KEY`, `JWT_SECRET_KEY`)
1. Update the Kubernetes Secret `rag-secrets` (`infra/k8s/deployment.yaml`) or `.env` file.
2. Trigger a rolling restart so zero downtime occurs:
   ```bash
   kubectl rollout restart deployment/rag-api -n rag-doc-qa
   kubectl rollout status deployment/rag-api -n rag-doc-qa
   ```
3. Note: rotating `JWT_SECRET_KEY` invalidates active user tokens; users will need to re-authenticate at `POST /api/v1/auth/token`.

### Rollback Procedure
```bash
kubectl rollout undo deployment/rag-api -n rag-doc-qa
```
