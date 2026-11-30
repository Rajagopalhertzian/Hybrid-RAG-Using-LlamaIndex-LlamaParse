"""Prometheus metrics for the RAG Document QA platform.

Exposes counters, histograms, and gauges covering the full request lifecycle:
API requests, LLM calls, retrieval, ingestion, cache, and vector store.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import wraps
from typing import Any, TypeVar

from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response as StarletteResponse

from src.observability.logging_config import get_logger

logger = get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

# ---------------------------------------------------------------------------
# Global Prometheus registry
# ---------------------------------------------------------------------------
REGISTRY = CollectorRegistry(auto_describe=True)

# ---------------------------------------------------------------------------
# Request metrics
# ---------------------------------------------------------------------------
REQUEST_COUNT = Counter(
    "rag_http_requests_total",
    "Total HTTP requests by endpoint and status.",
    labelnames=["method", "endpoint", "status"],
    registry=REGISTRY,
)

REQUEST_LATENCY = Histogram(
    "rag_http_request_duration_seconds",
    "HTTP request latency in seconds.",
    labelnames=["method", "endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    registry=REGISTRY,
)

# ---------------------------------------------------------------------------
# LLM metrics
# ---------------------------------------------------------------------------
LLM_CALL_COUNT = Counter(
    "rag_llm_calls_total",
    "Total LLM inference calls.",
    labelnames=["model"],
    registry=REGISTRY,
)

LLM_CALL_LATENCY = Histogram(
    "rag_llm_call_duration_seconds",
    "LLM inference latency in seconds.",
    labelnames=["model"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
    registry=REGISTRY,
)

TOKEN_USAGE = Counter(
    "rag_llm_token_usage_total",
    "Token usage by type (prompt / completion).",
    labelnames=["model", "token_type"],
    registry=REGISTRY,
)

# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------
RETRIEVAL_LATENCY = Histogram(
    "rag_retrieval_duration_seconds",
    "Vector retrieval latency in seconds.",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
    registry=REGISTRY,
)

# ---------------------------------------------------------------------------
# Ingestion metrics
# ---------------------------------------------------------------------------
ACTIVE_INGESTION_JOBS = Gauge(
    "rag_active_ingestion_jobs",
    "Number of currently active ingestion jobs.",
    registry=REGISTRY,
)

# ---------------------------------------------------------------------------
# Vector store metrics
# ---------------------------------------------------------------------------
VECTOR_STORE_SIZE = Gauge(
    "rag_vector_store_size",
    "Total number of vectors in the store.",
    labelnames=["tenant_id"],
    registry=REGISTRY,
)

# ---------------------------------------------------------------------------
# Cache metrics
# ---------------------------------------------------------------------------
CACHE_HIT = Counter(
    "rag_cache_hits_total",
    "Cache hit count.",
    labelnames=["cache_type"],
    registry=REGISTRY,
)

CACHE_MISS = Counter(
    "rag_cache_misses_total",
    "Cache miss count.",
    labelnames=["cache_type"],
    registry=REGISTRY,
)

# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------


class PrometheusMiddleware(BaseHTTPMiddleware):
    """Record request count and latency for every HTTP request."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:  # type: ignore[override]
        method = request.method
        # Normalise path to avoid high-cardinality labels
        path = request.url.path
        start = time.perf_counter()
        response: Response | None = None
        try:
            response = await call_next(request)
            return response
        finally:
            duration = time.perf_counter() - start
            status = str(response.status_code) if response else "500"
            REQUEST_COUNT.labels(method=method, endpoint=path, status=status).inc()
            REQUEST_LATENCY.labels(method=method, endpoint=path).observe(duration)


# ---------------------------------------------------------------------------
# Public setup
# ---------------------------------------------------------------------------


def setup_metrics(app: FastAPI) -> None:
    """Attach Prometheus middleware and ``/metrics`` endpoint to the FastAPI app."""

    app.add_middleware(PrometheusMiddleware)

    @app.get("/metrics", include_in_schema=False)
    async def _metrics_endpoint() -> StarletteResponse:
        """Expose Prometheus metrics."""
        body = generate_latest(REGISTRY)
        return StarletteResponse(content=body, media_type=CONTENT_TYPE_LATEST)

    logger.info("Prometheus metrics middleware and /metrics endpoint registered")


# ---------------------------------------------------------------------------
# Helper decorators for manual instrumentation
# ---------------------------------------------------------------------------


def track_llm_call(model: str = "default") -> Callable[[F], F]:
    """Decorator that records LLM call count and latency."""

    def decorator(func: F) -> F:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            LLM_CALL_COUNT.labels(model=model).inc()
            start = time.perf_counter()
            try:
                return await func(*args, **kwargs)
            finally:
                LLM_CALL_LATENCY.labels(model=model).observe(time.perf_counter() - start)

        return wrapper  # type: ignore[return-value]

    return decorator  # type: ignore[return-value]


def track_retrieval(func: F) -> F:
    """Decorator that records vector retrieval latency."""

    @wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return await func(*args, **kwargs)
        finally:
            RETRIEVAL_LATENCY.observe(time.perf_counter() - start)

    return wrapper  # type: ignore[return-value]
