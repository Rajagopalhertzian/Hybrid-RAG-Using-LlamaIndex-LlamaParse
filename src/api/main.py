"""FastAPI application entrypoint for the RAG Document Q&A Platform."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.dependencies import get_cache_manager, get_query_engine
from src.api.middleware import (
    ContentSecurityMiddleware,
    LoggingMiddleware,
    RateLimitMiddleware,
    RequestIDMiddleware,
)
from src.api.routes import auth, documents, health, query, upload
from src.core.config import get_settings
from src.observability.logging_config import get_logger, setup_logging
from src.observability.metrics import setup_metrics
from src.observability.tracing import setup_tracing

settings = get_settings()
setup_logging(log_level=settings.LOG_LEVEL, json_output=False)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialise core services on startup and clean up on shutdown."""
    logger.info("Starting RAG Document Q&A API (model=%s)", settings.GROQ_MODEL)
    setup_tracing("rag-doc-qa")
    get_cache_manager()
    get_query_engine()
    yield
    logger.info("Shutting down RAG Document Q&A API")


app = FastAPI(
    title="RAG Document Q&A API",
    version="0.1.0",
    description=(
        "Production-grade Retrieval-Augmented Generation API powered by "
        "LlamaParse, LlamaIndex, Qdrant, and Groq."
    ),
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Middleware (outermost added last)
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(ContentSecurityMiddleware)
app.add_middleware(RateLimitMiddleware, max_requests=120, window_seconds=60)
app.add_middleware(LoggingMiddleware)
app.add_middleware(RequestIDMiddleware)

setup_metrics(app)

# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Ensure consistent JSON error format for HTTP exceptions."""
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler so internal errors never leak stack traces."""
    logger.error("Unhandled exception on %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(health.router)

API_V1_PREFIX = "/api/v1"
app.include_router(auth.router, prefix=API_V1_PREFIX)
app.include_router(query.router, prefix=API_V1_PREFIX)
app.include_router(upload.router, prefix=API_V1_PREFIX)
app.include_router(documents.router, prefix=API_V1_PREFIX)
