"""Qdrant vector-store manager for LlamaIndex integration.

Handles collection lifecycle, index creation, document CRUD, and
multi-tenant isolation via collection naming conventions.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, ClassVar

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.http.models import Distance, VectorParams

from src.core.config import get_settings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages Qdrant collections and LlamaIndex vector-store indexes.

    When ``settings.QDRANT_PATH`` is configured (embedded local mode),
    a single process-wide :class:`QdrantClient` per storage path is shared
    across all managers to avoid file-lock conflicts.
    """

    _local_clients: ClassVar[dict[str, QdrantClient]] = {}
    _local_lock: ClassVar[threading.Lock] = threading.Lock()

    @classmethod
    def get_shared_client(cls, path: str) -> QdrantClient:
        """Return a process-wide cached embedded QdrantClient for *path*."""
        resolved = str(Path(path).resolve())
        with cls._local_lock:
            if resolved not in cls._local_clients:
                Path(resolved).mkdir(parents=True, exist_ok=True)
                cls._local_clients[resolved] = QdrantClient(path=resolved)
            return cls._local_clients[resolved]

    def __init__(self, tenant_id: str | None = None) -> None:
        self.settings = get_settings()
        self.tenant_id = tenant_id
        self.collection_name: str = self.settings.get_qdrant_collection_name(tenant_id)

        if self.settings.QDRANT_PATH:
            self.client = self.get_shared_client(self.settings.QDRANT_PATH)
            logger.info(
                "VectorStoreManager initialised for collection '%s' (local path=%s)",
                self.collection_name,
                self.settings.QDRANT_PATH,
            )
        else:
            self.client = QdrantClient(
                host=self.settings.QDRANT_HOST,
                port=self.settings.QDRANT_PORT,
            )
            logger.info(
                "VectorStoreManager initialised for collection '%s' (host=%s, port=%d)",
                self.collection_name,
                self.settings.QDRANT_HOST,
                self.settings.QDRANT_PORT,
            )

    # ------------------------------------------------------------------
    # Collection lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Create the Qdrant collection if it does not already exist."""
        try:
            self.client.get_collection(self.collection_name)
            logger.info(
                "Collection '%s' already exists — skipping creation",
                self.collection_name,
            )
        except (UnexpectedResponse, ValueError, Exception):
            logger.info(
                "Creating Qdrant collection '%s' (dim=%d, distance=Cosine)",
                self.collection_name,
                self.settings.EMBEDDING_DIMENSION,
            )
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.settings.EMBEDDING_DIMENSION,
                    distance=Distance.COSINE,
                ),
            )
            logger.info("Collection '%s' created", self.collection_name)

    def collection_exists(self) -> bool:
        """Return ``True`` if the collection exists in Qdrant."""
        try:
            self.client.get_collection(self.collection_name)
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Vector store / index
    # ------------------------------------------------------------------

    def get_vector_store(self) -> QdrantVectorStore:
        """Return a :class:`QdrantVectorStore` bound to the current collection."""
        return QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
        )

    def get_index(
        self,
        embed_model: HuggingFaceEmbedding,
    ) -> VectorStoreIndex:
        """Return a :class:`VectorStoreIndex` backed by the Qdrant collection."""
        vector_store = self.get_vector_store()
        return VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=embed_model,
        )

    # ------------------------------------------------------------------
    # Document CRUD
    # ------------------------------------------------------------------

    def add_documents(
        self,
        nodes: list[TextNode],
        embed_model: HuggingFaceEmbedding,
    ) -> None:
        """Add (or upsert) text nodes into the vector store."""
        if not nodes:
            logger.warning("add_documents called with an empty node list")
            return

        self.initialize()
        index = self.get_index(embed_model)
        index.insert_nodes(nodes)

        logger.info(
            "Inserted %d nodes into collection '%s'",
            len(nodes),
            self.collection_name,
        )

    def delete_document(self, doc_id: str) -> None:
        """Remove all nodes associated with a given document ID."""
        if not self.collection_exists():
            logger.debug(
                "Collection '%s' does not exist — skipping delete for doc_id=%s",
                self.collection_name,
                doc_id,
            )
            return

        from qdrant_client.http.models import (
            FieldCondition,
            Filter,
            MatchValue,
        )

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="doc_id",
                        match=MatchValue(value=doc_id),
                    )
                ]
            ),
        )
        logger.info(
            "Deleted nodes for doc_id='%s' from collection '%s'",
            doc_id,
            self.collection_name,
        )

    def scroll_nodes(self, limit: int = 1000) -> list[TextNode]:
        """Load stored text nodes from Qdrant for BM25 index hydration."""
        if not self.collection_exists():
            return []

        import json

        nodes: list[TextNode] = []
        offset = None
        while len(nodes) < limit:
            points, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=min(256, limit - len(nodes)),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            if not points:
                break
            for pt in points:
                payload = pt.payload or {}
                node_content = payload.get("_node_content")
                text = ""
                metadata = {k: v for k, v in payload.items() if not k.startswith("_")}
                if isinstance(node_content, str):
                    try:
                        parsed = json.loads(node_content)
                        text = parsed.get("text", "")
                        metadata = parsed.get("metadata", metadata)
                    except json.JSONDecodeError:
                        text = payload.get("text", "")
                else:
                    text = payload.get("text", "")

                if text:
                    nodes.append(
                        TextNode(
                            id_=str(pt.id),
                            text=text,
                            metadata=metadata,
                        )
                    )
            if offset is None:
                break
        return nodes

    # ------------------------------------------------------------------
    # Collection info
    # ------------------------------------------------------------------

    def get_collection_info(self) -> dict[str, Any]:
        """Return statistics about the current Qdrant collection."""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "collection_name": self.collection_name,
                "points_count": info.points_count,
                "vectors_count": getattr(info, "vectors_count", info.points_count),
                "status": str(info.status),
                "tenant_id": self.tenant_id,
            }
        except Exception as exc:
            logger.error(
                "Failed to get collection info for '%s': %s",
                self.collection_name,
                exc,
            )
            return {
                "collection_name": self.collection_name,
                "error": str(exc),
            }
