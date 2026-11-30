"""Embedding service module using HuggingFace sentence-transformers.

Provides a singleton :class:`EmbeddingService` that lazily loads the
configured model and exposes batch / single-query embedding methods.
"""

from __future__ import annotations

import logging
import threading

from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from src.core.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Thread-safe singleton embedding service.

    Uses ``HuggingFaceEmbedding`` from *llama-index-embeddings-huggingface*
    under the hood.  The model is loaded lazily on first use and then reused
    for the lifetime of the process.

    Usage::

        svc = EmbeddingService()
        vector = svc.embed_query("What is RAG?")
        vectors = svc.embed_texts(["hello", "world"])
    """

    _instance: EmbeddingService | None = None
    _lock: threading.Lock = threading.Lock()

    # Singleton --------------------------------------------------------

    def __new__(cls) -> EmbeddingService:
        if cls._instance is None:
            with cls._lock:
                # Double-checked locking
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._model: HuggingFaceEmbedding | None = None  # type: ignore[attr-defined]
                    cls._instance = instance
        return cls._instance

    # Model loading ----------------------------------------------------

    def _ensure_model(self) -> HuggingFaceEmbedding:
        """Load the embedding model if not already loaded."""
        if self._model is None:
            settings = get_settings()
            logger.info(
                "Loading embedding model: %s",
                settings.EMBEDDING_MODEL,
            )
            self._model = HuggingFaceEmbedding(
                model_name=settings.EMBEDDING_MODEL,
            )
            logger.info("Embedding model loaded successfully")
        return self._model

    # Public API -------------------------------------------------------

    def get_embedding_model(self) -> HuggingFaceEmbedding:
        """Return the configured :class:`HuggingFaceEmbedding` instance.

        Returns:
            The loaded HuggingFace embedding model.
        """
        return self._ensure_model()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of text strings.

        Args:
            texts: Strings to embed.

        Returns:
            List of embedding vectors (one per input text).
        """
        if not texts:
            return []
        model = self._ensure_model()
        logger.debug("Embedding %d texts", len(texts))
        embeddings: list[list[float]] = []
        for text in texts:
            embeddings.append(model.get_text_embedding(text))
        return embeddings

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string.

        Args:
            query: The query text.

        Returns:
            Embedding vector for the query.
        """
        model = self._ensure_model()
        logger.debug("Embedding query: %.80s…", query)
        return model.get_query_embedding(query)
