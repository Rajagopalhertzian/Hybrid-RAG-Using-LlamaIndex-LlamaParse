"""Health and readiness probe endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, status
from fastapi.responses import JSONResponse
from qdrant_client import QdrantClient

from src.api.dependencies import get_cache_manager, get_query_engine
from src.core.config import get_settings

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check() -> dict[str, str]:
    """Basic liveness probe."""
    return {"status": "healthy", "service": "rag-doc-qa"}


@router.get("/health/ready")
async def readiness_check() -> JSONResponse:
    """Deep readiness probe checking Qdrant, Redis/cache, and LLM engine."""
    settings = get_settings()
    components: dict[str, Any] = {}
    all_ready = True

    # 1. Qdrant check
    try:
        if settings.QDRANT_PATH:
            from src.core.vector_store import VectorStoreManager

            client = VectorStoreManager.get_shared_client(settings.QDRANT_PATH)
            client.get_collections()
            components["qdrant"] = {"status": "up", "mode": "local", "path": settings.QDRANT_PATH}
        else:
            client = QdrantClient(
                host=settings.QDRANT_HOST,
                port=settings.QDRANT_PORT,
                timeout=2.0,
            )
            client.get_collections()
            components["qdrant"] = {"status": "up", "host": settings.QDRANT_HOST}
    except Exception as exc:
        all_ready = False
        components["qdrant"] = {"status": "down", "error": str(exc)}

    # 2. Cache check (Redis optional with in-memory fallback)
    try:
        cache = get_cache_manager()
        components["cache"] = {
            "status": "up",
            "backend": "redis" if cache.is_redis else "in-memory-fallback",
        }
    except Exception as exc:
        components["cache"] = {"status": "degraded", "error": str(exc)}

    # 3. Query engine / config check
    try:
        engine = get_query_engine()
        components["query_engine"] = {
            "status": "up",
            "model": engine.settings.GROQ_MODEL,
        }
    except Exception as exc:
        all_ready = False
        components["query_engine"] = {"status": "down", "error": str(exc)}

    code = status.HTTP_200_OK if all_ready else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(
        status_code=code,
        content={
            "status": "ready" if all_ready else "degraded",
            "components": components,
        },
    )
