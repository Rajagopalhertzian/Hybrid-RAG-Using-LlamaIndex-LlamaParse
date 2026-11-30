"""Semantic chunking module for splitting documents into retrieval-ready nodes.

Uses LlamaIndex's :class:`SentenceSplitter` with configurable chunk size and
overlap, and optionally prepends contextual headers for improved retrieval.
"""

from __future__ import annotations

import logging
import statistics

from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document, TextNode

from src.core.config import get_settings

logger = logging.getLogger(__name__)


class SemanticChunker:
    """Splits LlamaIndex Documents into TextNodes with contextual headers.

    Attributes:
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between consecutive chunks.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        settings = get_settings()
        self.chunk_size: int = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap: int = chunk_overlap or settings.CHUNK_OVERLAP

        self._splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        logger.info(
            "SemanticChunker initialised (chunk_size=%d, overlap=%d)",
            self.chunk_size,
            self.chunk_overlap,
        )

    # ------------------------------------------------------------------
    # Core chunking
    # ------------------------------------------------------------------

    def chunk_documents(self, documents: list[Document]) -> list[TextNode]:
        """Split a list of Documents into TextNodes.

        Each node inherits the metadata of its source document and receives
        additional ``chunk_index`` metadata.

        Args:
            documents: Parsed :class:`Document` objects.

        Returns:
            Flat list of :class:`TextNode` chunks.
        """
        if not documents:
            logger.warning("chunk_documents called with empty document list")
            return []

        nodes: list[TextNode] = []
        for doc in documents:
            doc_nodes = self._splitter.get_nodes_from_documents([doc])
            for idx, node in enumerate(doc_nodes):
                node.metadata["chunk_index"] = idx
                nodes.append(node)  # type: ignore[arg-type]

        self._log_chunk_statistics(nodes)
        return nodes

    # ------------------------------------------------------------------
    # Contextual headers
    # ------------------------------------------------------------------

    @staticmethod
    def add_contextual_headers(nodes: list[TextNode]) -> list[TextNode]:
        """Prepend document title / section headers to each chunk.

        This improves retrieval quality by giving the embedding model
        document-level context even for small chunks.

        The header is built from the node's ``source`` and optional
        ``section`` / ``page_number`` metadata fields.

        Args:
            nodes: Chunked :class:`TextNode` list (modified in-place and returned).

        Returns:
            The same list with updated ``text`` fields.
        """
        for node in nodes:
            header_parts: list[str] = []

            source = node.metadata.get("source")
            if source:
                header_parts.append(f"Document: {source}")

            section = node.metadata.get("section")
            if section:
                header_parts.append(f"Section: {section}")

            page = node.metadata.get("page_number")
            if page is not None:
                header_parts.append(f"Page: {page}")

            if header_parts:
                header = " | ".join(header_parts)
                node.text = f"[{header}]\n\n{node.text}"

        logger.debug(
            "Added contextual headers to %d nodes",
            len(nodes),
        )
        return nodes

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    @staticmethod
    def _log_chunk_statistics(nodes: list[TextNode]) -> None:
        """Log descriptive statistics about the generated chunks."""
        if not nodes:
            return

        sizes = [len(n.text) for n in nodes]
        avg_size = statistics.mean(sizes)
        min_size = min(sizes)
        max_size = max(sizes)
        median_size = statistics.median(sizes)

        logger.info(
            "Chunking stats — count=%d, avg_chars=%.1f, "
            "median_chars=%.1f, min_chars=%d, max_chars=%d",
            len(nodes),
            avg_size,
            median_size,
            min_size,
            max_size,
        )
