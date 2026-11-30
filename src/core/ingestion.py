"""Ingestion pipeline orchestrator for the RAG Document Q&A Platform.

Coordinates document parsing, chunking, embedding, vector storage,
and a lightweight document registry (JSON-backed).
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core.chunker import SemanticChunker
from src.core.config import get_settings
from src.core.embedder import EmbeddingService
from src.core.parser import DocumentParser
from src.core.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Data classes
# ------------------------------------------------------------------


@dataclass
class IngestionResult:
    """Result summary of a single document ingestion."""

    doc_id: str
    chunk_count: int
    status: str  # "success" | "failed"
    duration_ms: float
    error: str | None = None


@dataclass
class DocumentRecord:
    """Metadata record for a tracked document."""

    doc_id: str
    file_name: str
    file_path: str
    tenant_id: str
    chunk_count: int
    ingested_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------
# Document registry (JSON file-backed)
# ------------------------------------------------------------------

_DEFAULT_REGISTRY_PATH = Path("data/document_registry.json")


class DocumentRegistry:
    """Simple JSON-backed registry that tracks ingested documents.

    Thread-safety note: for production use, replace with SQLite or a
    proper database.  This implementation is sufficient for single-process
    deployments.
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _DEFAULT_REGISTRY_PATH
        self._lock = threading.Lock()
        self._ensure_file()

    def _ensure_file(self) -> None:
        """Create the registry file and parent dirs if they don't exist."""
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if not self.path.exists():
                self.path.write_text("[]", encoding="utf-8")

    def _load(self) -> list[dict[str, Any]]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def _save(self, records: list[dict[str, Any]]) -> None:
        tmp_path = self.path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps(records, indent=2, default=str),
            encoding="utf-8",
        )
        tmp_path.replace(self.path)

    def add(self, record: DocumentRecord) -> None:
        """Add a document record to the registry."""
        with self._lock:
            records = self._load()
            records.append(asdict(record))
            self._save(records)
        logger.debug("Registry: added doc_id=%s", record.doc_id)

    def remove(self, doc_id: str) -> bool:
        """Remove a document record by ID. Returns True if found."""
        with self._lock:
            records = self._load()
            filtered = [r for r in records if r.get("doc_id") != doc_id]
            if len(filtered) == len(records):
                return False
            self._save(filtered)
        logger.debug("Registry: removed doc_id=%s", doc_id)
        return True

    def get(self, doc_id: str) -> DocumentRecord | None:
        """Look up a single document record."""
        with self._lock:
            records = self._load()
        for r in records:
            if r.get("doc_id") == doc_id:
                return DocumentRecord(**r)
        return None

    def list_all(self, tenant_id: str | None = None) -> list[DocumentRecord]:
        """List all records, optionally filtered by tenant."""
        with self._lock:
            records = self._load()
        if tenant_id:
            records = [r for r in records if r.get("tenant_id") == tenant_id]
        return [DocumentRecord(**r) for r in records]


# ------------------------------------------------------------------
# Ingestion pipeline
# ------------------------------------------------------------------


class IngestionPipeline:
    """Orchestrates the full document ingestion workflow.

    Workflow:
        1. Parse the raw file (PDF / TXT / MD / DOCX).
        2. Chunk into retrieval-ready text nodes.
        3. Add contextual headers.
        4. Embed and store in the Qdrant vector database.
        5. Record the document in the JSON registry.
    """

    def __init__(self, registry_path: Path | None = None) -> None:
        self.settings = get_settings()
        self.parser = DocumentParser()
        self.chunker = SemanticChunker()
        self.embedding_service = EmbeddingService()
        self.registry = DocumentRegistry(path=registry_path)

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------

    async def ingest_file(
        self,
        file_path: str,
        tenant_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """Ingest a single file through the full pipeline.

        Args:
            file_path: Path to the document to ingest.
            tenant_id: Tenant identifier for multi-tenant isolation.
            metadata: Optional extra metadata to attach.

        Returns:
            An :class:`IngestionResult` summarising the operation.
        """
        doc_id = str(uuid.uuid4())
        start = time.perf_counter()
        file_name = Path(file_path).name

        logger.info(
            "Ingestion started — doc_id=%s, file=%s, tenant=%s",
            doc_id,
            file_name,
            tenant_id,
        )

        try:
            # 1. Parse
            enriched_meta: dict[str, Any] = {"doc_id": doc_id}
            if metadata:
                enriched_meta.update(metadata)

            documents = await self.parser.parse_file(
                file_path=file_path,
                metadata=enriched_meta,
            )

            # 2 & 3. Chunk + contextual headers + 4. Embed & store in Qdrant
            # Run CPU/network-heavy sync work in a worker thread so the event loop stays responsive.
            def _chunk_and_index() -> int:
                nodes = self.chunker.chunk_documents(documents)
                nodes = self.chunker.add_contextual_headers(nodes)
                for node in nodes:
                    node.metadata["doc_id"] = doc_id
                    node.metadata["tenant_id"] = tenant_id

                vs_manager = VectorStoreManager(tenant_id=tenant_id)
                vs_manager.initialize()
                embed_model = self.embedding_service.get_embedding_model()
                vs_manager.add_documents(nodes, embed_model)
                return len(nodes)

            chunk_count = await asyncio.to_thread(_chunk_and_index)

            # 5. Registry
            record = DocumentRecord(
                doc_id=doc_id,
                file_name=file_name,
                file_path=str(Path(file_path).resolve()),
                tenant_id=tenant_id,
                chunk_count=chunk_count,
                ingested_at=datetime.now(timezone.utc).isoformat(),
                metadata=enriched_meta,
            )
            self.registry.add(record)

            duration_ms = (time.perf_counter() - start) * 1000
            logger.info(
                "Ingestion complete — doc_id=%s, chunks=%d, %.1fms",
                doc_id,
                chunk_count,
                duration_ms,
            )

            return IngestionResult(
                doc_id=doc_id,
                chunk_count=chunk_count,
                status="success",
                duration_ms=duration_ms,
            )

        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000
            logger.error(
                "Ingestion failed — doc_id=%s, error=%s",
                doc_id,
                exc,
                exc_info=True,
            )
            return IngestionResult(
                doc_id=doc_id,
                chunk_count=0,
                status="failed",
                duration_ms=duration_ms,
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_document(self, doc_id: str, tenant_id: str) -> bool:
        """Remove a document from the vector store and registry.

        Args:
            doc_id: Document identifier.
            tenant_id: Tenant scope.

        Returns:
            ``True`` if the document was found and deleted.
        """
        logger.info(
            "Deleting document — doc_id=%s, tenant=%s",
            doc_id,
            tenant_id,
        )

        vs_manager = VectorStoreManager(tenant_id=tenant_id)
        vs_manager.delete_document(doc_id)
        removed = self.registry.remove(doc_id)

        if removed:
            logger.info("Document deleted — doc_id=%s", doc_id)
        else:
            logger.warning("Document not found in registry — doc_id=%s", doc_id)
        return removed

    # ------------------------------------------------------------------
    # Update (delete + re-ingest)
    # ------------------------------------------------------------------

    async def update_document(
        self,
        file_path: str,
        doc_id: str,
        tenant_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> IngestionResult:
        """Update a document by deleting the old version and re-ingesting.

        Args:
            file_path: Path to the new version of the document.
            doc_id: Existing document identifier to replace.
            tenant_id: Tenant scope.
            metadata: Optional extra metadata.

        Returns:
            An :class:`IngestionResult` for the new ingestion.
        """
        logger.info(
            "Updating document — doc_id=%s, file=%s",
            doc_id,
            file_path,
        )

        # Delete the old version (best-effort)
        self.delete_document(doc_id, tenant_id)

        # Re-ingest
        return await self.ingest_file(
            file_path=file_path,
            tenant_id=tenant_id,
            metadata=metadata,
        )
