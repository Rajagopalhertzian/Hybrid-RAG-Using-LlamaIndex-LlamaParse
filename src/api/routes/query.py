"""Conversational RAG query endpoints (standard JSON and SSE streaming)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.api.dependencies import (
    User,
    get_cache_manager,
    get_current_user,
    get_input_sanitizer,
    get_output_guardrail,
    get_query_engine,
    verify_tenant_access,
)
from src.cache.cache_manager import CacheManager
from src.core.query_engine import RAGQueryEngine
from src.observability.logging_config import get_logger
from src.observability.metrics import LLM_CALL_COUNT, LLM_CALL_LATENCY, TOKEN_USAGE
from src.observability.tracing import trace_query
from src.security.guardrails import InputSanitizer, OutputGuardrail

logger = get_logger(__name__)

router = APIRouter(prefix="/query", tags=["Query"])


class ChatTurn(BaseModel):
    """Single conversation turn in chat history."""

    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=4000)


class QueryRequest(BaseModel):
    """Question-answering request payload."""

    query: str = Field(..., min_length=1, max_length=1000)
    tenant_id: str | None = None
    chat_history: list[ChatTurn] | None = None
    use_cache: bool = True


class SourceItem(BaseModel):
    """Source citation formatted for API consumers and UI rendering."""

    filename: str
    source: str
    page: int | None = None
    score: float = 0.0
    text: str


class QueryResponse(BaseModel):
    """Full RAG answer payload with citations and performance metadata."""

    answer: str
    sources: list[SourceItem] = []
    latency_ms: float = 0.0
    tokens_used: int = 0
    cached: bool = False
    hallucination_risk: float = 0.0


@router.post("", response_model=QueryResponse)
@trace_query
async def query_documents(
    req: QueryRequest,
    current_user: User = Depends(get_current_user),
    engine: RAGQueryEngine = Depends(get_query_engine),
    cache: CacheManager = Depends(get_cache_manager),
    sanitizer: InputSanitizer = Depends(get_input_sanitizer),
    guardrail: OutputGuardrail = Depends(get_output_guardrail),
) -> QueryResponse:
    """Answer a user question grounded in the tenant's indexed documents."""
    effective_tenant = verify_tenant_access(current_user, req.tenant_id)
    cleaned_query = sanitizer.sanitize_query(req.query)

    if not cleaned_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query must not be empty.",
        )

    if sanitizer.detect_prompt_injection(cleaned_query):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query rejected by security policy (potential prompt injection).",
        )

    # Check cache only for stateless (no chat_history) queries
    if req.use_cache and not req.chat_history:
        cached = cache.get_cached_response(cleaned_query, effective_tenant)
        if cached is not None:
            return QueryResponse(**cached, cached=True)

    history_dicts = [t.model_dump() for t in req.chat_history] if req.chat_history else None

    llm_start = time.perf_counter()
    result = await asyncio.to_thread(
        engine.query,
        question=cleaned_query,
        tenant_id=effective_tenant,
        chat_history=history_dicts,
    )
    llm_duration = time.perf_counter() - llm_start

    model_name = engine.settings.GROQ_MODEL
    LLM_CALL_COUNT.labels(model=model_name).inc()
    LLM_CALL_LATENCY.labels(model=model_name).observe(llm_duration)
    if result.tokens_used:
        TOKEN_USAGE.labels(model=model_name, token_type="total").inc(result.tokens_used)

    filtered_answer = guardrail.filter_response(result.answer)
    source_texts = [s.text for s in result.sources]
    hallucination_risk = guardrail.check_hallucination_risk(filtered_answer, source_texts)

    sources = [
        SourceItem(
            filename=s.source,
            source=s.source,
            page=s.page,
            score=round(s.score, 4),
            text=s.text,
        )
        for s in result.sources
    ]

    payload = {
        "answer": filtered_answer,
        "sources": [s.model_dump() for s in sources],
        "latency_ms": round(result.latency_ms, 2),
        "tokens_used": result.tokens_used,
        "hallucination_risk": hallucination_risk,
    }

    if req.use_cache and not req.chat_history:
        cache.cache_response(cleaned_query, effective_tenant, payload)

    logger.info(
        "Answered query for tenant=%s (latency=%.1fms, sources=%d, risk=%.2f)",
        effective_tenant,
        result.latency_ms,
        len(sources),
        hallucination_risk,
    )
    return QueryResponse(**payload, cached=False)


@router.post("/stream")
async def stream_query_documents(
    req: QueryRequest,
    current_user: User = Depends(get_current_user),
    engine: RAGQueryEngine = Depends(get_query_engine),
    sanitizer: InputSanitizer = Depends(get_input_sanitizer),
    guardrail: OutputGuardrail = Depends(get_output_guardrail),
) -> StreamingResponse:
    """Stream RAG answer tokens via Server-Sent Events (SSE)."""
    effective_tenant = verify_tenant_access(current_user, req.tenant_id)
    cleaned_query = sanitizer.sanitize_query(req.query)

    if not cleaned_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query must not be empty.",
        )

    if sanitizer.detect_prompt_injection(cleaned_query):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query rejected by security policy (potential prompt injection).",
        )

    history_dicts = [t.model_dump() for t in req.chat_history] if req.chat_history else None

    async def _event_generator() -> AsyncGenerator[str, None]:
        req_start = time.perf_counter()
        loop = asyncio.get_running_loop()
        retrieved = await loop.run_in_executor(
            None,
            lambda: engine.retriever.retrieve(
                query=cleaned_query,
                top_k=engine.settings.SIMILARITY_TOP_K,
                tenant_id=effective_tenant,
            ),
        )
        reranked = await loop.run_in_executor(
            None,
            lambda: engine.reranker.rerank(
                query=cleaned_query,
                nodes=retrieved,
                top_n=engine.settings.RERANK_TOP_N,
            ),
        )
        sources = [
            SourceItem(
                filename=s.source,
                source=s.source,
                page=s.page,
                score=round(s.score, 4),
                text=s.text,
            ).model_dump()
            for s in engine._extract_sources(reranked)
        ]

        messages = engine._build_messages(cleaned_query, reranked, history_dicts)
        model_name = engine.settings.GROQ_MODEL
        LLM_CALL_COUNT.labels(model=model_name).inc()
        llm_start = time.perf_counter()
        full_tokens: list[str] = []

        try:
            response = await engine.llm.astream_chat(messages)
            async for chunk in response:
                delta = chunk.delta
                if delta:
                    safe_delta = guardrail.filter_response(delta)
                    full_tokens.append(safe_delta)
                    yield f"data: {json.dumps({'type': 'token', 'content': safe_delta})}\n\n"
        except Exception as exc:
            logger.error("Streaming query error: %s", exc, exc_info=True)
            err_msg = "Error generating answer."
            full_tokens.append(err_msg)
            yield f"data: {json.dumps({'type': 'token', 'content': err_msg})}\n\n"

        LLM_CALL_LATENCY.labels(model=model_name).observe(time.perf_counter() - llm_start)
        full_answer = "".join(full_tokens)
        hallucination_risk = guardrail.check_hallucination_risk(
            full_answer, [s["text"] for s in sources]
        )
        latency_ms = round((time.perf_counter() - req_start) * 1000, 2)

        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"
        yield (
            f"data: {json.dumps({'type': 'done', 'latency_ms': latency_ms, 'hallucination_risk': hallucination_risk})}\n\n"
        )

    return StreamingResponse(_event_generator(), media_type="text/event-stream")
