"""Background task workers for document ingestion.

Uses asyncio with a simple file-backed task-status store so the system
works out-of-the-box without Celery or Redis.  Swap in a Celery task
by decorating ``process_ingestion`` with ``@celery_app.task`` when ready.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import traceback
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from src.observability.logging_config import get_logger
from src.observability.metrics import ACTIVE_INGESTION_JOBS

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TASK_STORE_PATH = Path(os.getenv("TASK_STORE_PATH", "data/tasks.json"))


class TaskStatus(str, Enum):
    """Lifecycle states for an ingestion task."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Task status persistence (JSON file)
# ---------------------------------------------------------------------------


class _TaskStore:
    """Thread/async-safe JSON file-backed task status store."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or TASK_STORE_PATH
        self._lock = threading.Lock()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._path.write_text("{}", encoding="utf-8")

    def _load(self) -> dict[str, Any]:
        try:
            raw = self._path.read_text(encoding="utf-8")
            return json.loads(raw) if raw.strip() else {}
        except (json.JSONDecodeError, FileNotFoundError):
            return {}

    def _save(self, data: dict[str, Any]) -> None:
        tmp_path = self._path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        tmp_path.replace(self._path)

    def set_status(
        self,
        job_id: str,
        status: TaskStatus,
        *,
        detail: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            store = self._load()
            entry = store.get(job_id, {})
            entry["status"] = status.value
            entry["updated_at"] = datetime.now(tz=timezone.utc).isoformat()
            if detail:
                entry["detail"] = detail
            if metadata:
                entry["metadata"] = metadata
            store[job_id] = entry
            self._save(store)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._load().get(job_id)


_store = _TaskStore()

# ---------------------------------------------------------------------------
# Public API – create / query task status
# ---------------------------------------------------------------------------


def create_task(
    file_path: str,
    tenant_id: str,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Register a new ingestion task and return its ``job_id``.

    The task is marked as *pending* and must be executed via
    :func:`run_ingestion_task` (or submitted to Celery).
    """
    job_id = uuid.uuid4().hex
    _store.set_status(
        job_id,
        TaskStatus.PENDING,
        metadata={
            "file_path": file_path,
            "tenant_id": tenant_id,
            "created_at": datetime.now(tz=timezone.utc).isoformat(),
            **(metadata or {}),
        },
    )
    logger.info("Task created: job_id=%s, file=%s, tenant=%s", job_id, file_path, tenant_id)
    return job_id


def get_task_status(job_id: str) -> dict[str, Any] | None:
    """Return the current status dict for a task, or ``None`` if unknown."""
    return _store.get(job_id)


# ---------------------------------------------------------------------------
# IngestionTask class
# ---------------------------------------------------------------------------


class IngestionTask:
    """Encapsulates the full ingestion pipeline for a single document.

    Steps
    -----
    1. Read and parse the document (PDF / DOCX / TXT / MD).
    2. Split into chunks.
    3. Generate embeddings for each chunk.
    4. Upsert vectors into the vector store.
    5. Update task status.
    """

    def __init__(
        self,
        file_path: str,
        tenant_id: str,
        metadata: dict[str, Any],
        job_id: str,
    ) -> None:
        self.file_path = file_path
        self.tenant_id = tenant_id
        self.metadata = metadata
        self.job_id = job_id

    async def run(self) -> dict[str, Any]:
        """Execute the full RAG ingestion pipeline and return a summary dict."""
        from src.cache.cache_manager import CacheManager
        from src.core.ingestion import IngestionPipeline

        logger.info("[%s] Starting ingestion for %s", self.job_id, self.file_path)
        _store.set_status(
            self.job_id, TaskStatus.PROCESSING, detail="Parsing, chunking, and indexing document"
        )
        ACTIVE_INGESTION_JOBS.inc()

        try:
            pipeline = IngestionPipeline()
            result = await pipeline.ingest_file(
                file_path=self.file_path,
                tenant_id=self.tenant_id,
                metadata=self.metadata,
            )

            if result.status != "success":
                raise RuntimeError(result.error or "Ingestion pipeline failed")

            # Invalidate cached responses for this tenant after new document indexing
            CacheManager().invalidate_tenant_cache(self.tenant_id)

            summary = {
                "job_id": self.job_id,
                "doc_id": result.doc_id,
                "tenant_id": self.tenant_id,
                "file_path": self.file_path,
                "num_chunks": result.chunk_count,
                "duration_ms": round(result.duration_ms, 2),
            }

            _store.set_status(
                self.job_id,
                TaskStatus.COMPLETED,
                detail="Ingestion completed successfully",
                metadata=summary,
            )
            logger.info("[%s] Ingestion completed: %s", self.job_id, summary)
            return summary

        except Exception as exc:
            tb = traceback.format_exc()
            _store.set_status(
                self.job_id,
                TaskStatus.FAILED,
                detail=f"Error: {exc}",
                metadata={"tenant_id": self.tenant_id, "traceback": tb},
            )
            logger.error("[%s] Ingestion failed: %s", self.job_id, exc, exc_info=True)
            raise
        finally:
            ACTIVE_INGESTION_JOBS.dec()


# ---------------------------------------------------------------------------
# Convenience runner
# ---------------------------------------------------------------------------


async def process_ingestion(
    file_path: str,
    tenant_id: str,
    metadata: dict[str, Any],
    job_id: str,
) -> dict[str, Any]:
    """Entry point: run the full ingestion pipeline for one document.

    Can be called directly with ``asyncio.create_task`` or wrapped in a
    Celery task for distributed execution.
    """
    task = IngestionTask(file_path, tenant_id, metadata, job_id)
    return await task.run()


_BACKGROUND_TASKS: set[asyncio.Task[Any]] = set()


def run_ingestion_task(
    file_path: str,
    tenant_id: str,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Create a task, schedule it on the running event loop, and return the job_id.

    If no event loop is running (e.g. from a sync context), a new loop is
    created for the task.
    """
    job_id = create_task(file_path, tenant_id, metadata)

    try:
        loop = asyncio.get_running_loop()
        task = loop.create_task(process_ingestion(file_path, tenant_id, metadata or {}, job_id))
        _BACKGROUND_TASKS.add(task)
        task.add_done_callback(_BACKGROUND_TASKS.discard)
    except RuntimeError:
        # No running loop - run synchronously (CLI / testing)
        asyncio.run(process_ingestion(file_path, tenant_id, metadata or {}, job_id))

    return job_id
