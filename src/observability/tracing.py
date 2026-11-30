"""OpenTelemetry tracing setup for the RAG Document QA platform.

Provides tracer initialisation, span-creating decorators for query / retrieval /
LLM operations, and optional export to OTLP or console.
"""

from __future__ import annotations

import functools
import os
import time
from collections.abc import Callable
from typing import Any, TypeVar

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.trace import StatusCode

from src.observability.logging_config import get_logger

logger = get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

_tracer: trace.Tracer | None = None


def setup_tracing(
    service_name: str = "rag-doc-qa",
    *,
    otlp_endpoint: str | None = None,
) -> trace.Tracer:
    """Initialise OpenTelemetry tracing.

    Parameters
    ----------
    service_name:
        Logical name that appears in traces.
    otlp_endpoint:
        When provided, spans are exported via OTLP/gRPC to this endpoint.
        Falls back to ``OTEL_EXPORTER_OTLP_ENDPOINT`` env-var, then to a
        console exporter for local development.

    Returns
    -------
    trace.Tracer
        A configured OTel tracer ready for use.
    """
    global _tracer

    resource = Resource.create(
        {
            "service.name": service_name,
            "service.version": os.getenv("APP_VERSION", "0.1.0"),
            "deployment.environment": os.getenv("ENVIRONMENT", "development"),
        }
    )

    provider = TracerProvider(resource=resource)

    endpoint = otlp_endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )

            otlp_exporter = OTLPSpanExporter(endpoint=endpoint, insecure=True)
            provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
            logger.info(
                "OTLP span exporter configured", extra={"extra_data": {"endpoint": endpoint}}
            )
        except ImportError:
            logger.warning(
                "opentelemetry-exporter-otlp-proto-grpc not installed; "
                "falling back to console exporter"
            )
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    else:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        logger.info("Console span exporter configured (no OTLP endpoint set)")

    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer(service_name)

    logger.info(
        "OpenTelemetry tracing initialised", extra={"extra_data": {"service": service_name}}
    )
    return _tracer


def get_tracer() -> trace.Tracer:
    """Return the application tracer, initialising with defaults if needed."""
    global _tracer
    if _tracer is None:
        _tracer = setup_tracing()
    return _tracer


# ---------------------------------------------------------------------------
# Span-creating decorators
# ---------------------------------------------------------------------------


def trace_query(func: F) -> F:
    """Decorator: wraps an async function in a ``rag.query`` span."""

    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        tracer = get_tracer()
        with tracer.start_as_current_span("rag.query") as span:
            # Capture query text from the first positional or keyword arg
            query_text = kwargs.get("query") or (args[0] if args else None)
            if isinstance(query_text, str):
                span.set_attribute("rag.query.text", query_text[:200])
                span.set_attribute("rag.query.length", len(query_text))

            start = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
                span.set_status(StatusCode.OK)
                duration_ms = (time.perf_counter() - start) * 1000
                span.set_attribute("rag.query.duration_ms", round(duration_ms, 2))
                return result
            except Exception as exc:
                span.set_status(StatusCode.ERROR, str(exc))
                span.record_exception(exc)
                raise

    return wrapper  # type: ignore[return-value]


def trace_retrieval(func: F) -> F:
    """Decorator: wraps an async function in a ``rag.retrieval`` span."""

    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        tracer = get_tracer()
        with tracer.start_as_current_span("rag.retrieval") as span:
            start = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
                span.set_status(StatusCode.OK)
                duration_ms = (time.perf_counter() - start) * 1000
                span.set_attribute("rag.retrieval.duration_ms", round(duration_ms, 2))
                # Try to record number of results
                if isinstance(result, (list, tuple)):
                    span.set_attribute("rag.retrieval.num_results", len(result))
                return result
            except Exception as exc:
                span.set_status(StatusCode.ERROR, str(exc))
                span.record_exception(exc)
                raise

    return wrapper  # type: ignore[return-value]


def trace_llm_call(func: F) -> F:
    """Decorator: wraps an async function in a ``rag.llm_call`` span."""

    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        tracer = get_tracer()
        with tracer.start_as_current_span("rag.llm_call") as span:
            model = kwargs.get("model") or kwargs.get("model_name") or "unknown"
            span.set_attribute("rag.llm.model", str(model))

            start = time.perf_counter()
            try:
                result = await func(*args, **kwargs)
                span.set_status(StatusCode.OK)
                duration_ms = (time.perf_counter() - start) * 1000
                span.set_attribute("rag.llm.duration_ms", round(duration_ms, 2))
                return result
            except Exception as exc:
                span.set_status(StatusCode.ERROR, str(exc))
                span.record_exception(exc)
                raise

    return wrapper  # type: ignore[return-value]
