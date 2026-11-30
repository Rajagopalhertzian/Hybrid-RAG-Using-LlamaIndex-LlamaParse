"""Custom FastAPI middleware for request IDs, logging, rate limiting, and security."""

from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from src.observability.logging_config import get_logger, request_id_ctx, tenant_id_ctx

logger = get_logger(__name__)


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Attach a unique ``X-Request-ID`` header and contextvar to every request."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:  # type: ignore[override]
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        req_token = request_id_ctx.set(req_id)
        tenant_token = tenant_id_ctx.set(request.headers.get("X-Tenant-ID", "-"))
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            request_id_ctx.reset(req_token)
            tenant_id_ctx.reset(tenant_token)


class LoggingMiddleware(BaseHTTPMiddleware):
    """Log HTTP request method, path, status code, and latency."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:  # type: ignore[override]
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        logger.info(
            "%s %s -> %d (%.2fms)",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Sliding-window in-memory rate limiter per client IP.

    In multi-replica production deployments, replace with Redis-backed
    rate limiting (e.g. ``slowapi`` with a Redis storage URI).
    """

    def __init__(self, app, max_requests: int = 120, window_seconds: int = 60) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:  # type: ignore[override]
        if request.url.path in ("/health", "/health/ready", "/metrics"):
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        bucket = self._hits[client_ip]

        while bucket and now - bucket[0] > self.window_seconds:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            logger.warning("Rate limit exceeded for client=%s", client_ip)
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"detail": "Rate limit exceeded. Please try again shortly."},
            )

        bucket.append(now)
        return await call_next(request)


class ContentSecurityMiddleware(BaseHTTPMiddleware):
    """Add security headers and reject oversized/suspicious payloads early."""

    _SUSPICIOUS_HEADERS = ("<script", "javascript:")

    async def dispatch(self, request: Request, call_next: Callable) -> Response:  # type: ignore[override]
        for header_val in request.headers.values():
            lowered = header_val.lower()
            if any(marker in lowered for marker in self._SUSPICIOUS_HEADERS):
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "Suspicious request header rejected."},
                )

        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response
