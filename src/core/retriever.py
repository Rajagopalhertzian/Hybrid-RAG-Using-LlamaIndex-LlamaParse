"""Hybrid retrieval module combining vector search and BM25 keyword search.

Results from both retrievers are merged via Reciprocal Rank Fusion (RRF)
to provide robust, high-recall retrieval.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from llama_index.core.schema import NodeWithScore, TextNode
from rank_bm25 import BM25Okapi

from src.core.config import get_settings
from src.core.embedder import EmbeddingService
from src.core.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Combines vector-based semantic search with BM25 keyword search.

    Both result sets are fused using Reciprocal Rank Fusion (RRF).

    Args:
        vector_weight: Weight applied to vector-search RRF scores (0–1).
        keyword_weight: Weight applied to BM25 RRF scores (0–1).
    """

    def __init__(
        self,
        vector_weight: float = 0.6,
        keyword_weight: float = 0.4,
    ) -> None:
        self.settings = get_settings()
        self.embedding_service = EmbeddingService()
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight

        # BM25 corpus — populated via `build_bm25_index` or hydrated per tenant from Qdrant
        self._bm25: BM25Okapi | None = None
        self._bm25_nodes: list[TextNode] = []
        self._tenant_bm25: dict[str, tuple[int, BM25Okapi, list[TextNode]]] = {}

    # ------------------------------------------------------------------
    # BM25 index management
    # ------------------------------------------------------------------

    def build_bm25_index(self, nodes: list[TextNode]) -> None:
        """Build (or rebuild) the BM25 index from a set of text nodes.

        Args:
            nodes: Corpus nodes to index for keyword search.
        """
        if not nodes:
            logger.warning("build_bm25_index called with empty node list")
            return

        self._bm25_nodes = list(nodes)
        tokenized_corpus = [n.text.lower().split() for n in nodes]
        self._bm25 = BM25Okapi(tokenized_corpus)
        logger.info("BM25 index built with %d documents", len(nodes))

    def _ensure_tenant_bm25(self, tenant_id: str | None) -> None:
        """Hydrate per-tenant BM25 index from Qdrant when collection size changes."""
        tenant_key = tenant_id or "__default__"
        try:
            vs_manager = VectorStoreManager(tenant_id=tenant_id)
            if not vs_manager.collection_exists():
                return
            info = vs_manager.get_collection_info()
            point_count = int(info.get("points_count") or 0)
            if point_count == 0:
                self._tenant_bm25.pop(tenant_key, None)
                return

            cached = self._tenant_bm25.get(tenant_key)
            if cached is not None and cached[0] == point_count:
                self._bm25 = cached[1]
                self._bm25_nodes = cached[2]
                return

            nodes = vs_manager.scroll_nodes(limit=2000)
            if nodes:
                tokenized = [n.text.lower().split() for n in nodes]
                bm25 = BM25Okapi(tokenized)
                self._tenant_bm25[tenant_key] = (point_count, bm25, nodes)
                self._bm25 = bm25
                self._bm25_nodes = nodes
                logger.info(
                    "Hydrated BM25 index for tenant='%s' (%d chunks)",
                    tenant_key,
                    len(nodes),
                )
        except Exception as exc:
            logger.debug("Skipping Qdrant BM25 hydration: %s", exc)

    # ------------------------------------------------------------------
    # Retrieval entry-point
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        tenant_id: str | None = None,
    ) -> list[NodeWithScore]:
        """Run hybrid retrieval and return fused results.

        Steps:
            1. Vector retrieval via Qdrant.
            2. BM25 keyword retrieval (hydrated per tenant when available).
            3. Reciprocal Rank Fusion to merge both ranked lists.

        Args:
            query: User query string.
            top_k: Number of final results to return (defaults to
                ``SIMILARITY_TOP_K`` from settings).
            tenant_id: Tenant scope for vector search.

        Returns:
            Merged and re-scored :class:`NodeWithScore` list.
        """
        top_k = top_k or self.settings.SIMILARITY_TOP_K

        vector_results = self._vector_retrieve(query, top_k, tenant_id)
        self._ensure_tenant_bm25(tenant_id)
        if self._bm25 is None and vector_results:
            self.build_bm25_index([n.node for n in vector_results if isinstance(n.node, TextNode)])
        bm25_results = self._bm25_retrieve(query, top_k)

        fused = self._reciprocal_rank_fusion(
            [
                (vector_results, self.vector_weight),
                (bm25_results, self.keyword_weight),
            ],
            k=60,
        )

        final = sorted(fused, key=lambda n: n.score or 0.0, reverse=True)[:top_k]
        logger.info(
            "Hybrid retrieval returned %d results for query: %.80s…",
            len(final),
            query,
        )
        return final

    # ------------------------------------------------------------------
    # Vector search
    # ------------------------------------------------------------------

    def _vector_retrieve(
        self,
        query: str,
        top_k: int,
        tenant_id: str | None = None,
    ) -> list[NodeWithScore]:
        """Pure vector (semantic) search via Qdrant.

        Args:
            query: Query text.
            top_k: Number of results.
            tenant_id: Optional tenant scope.

        Returns:
            Ranked list of :class:`NodeWithScore`.
        """
        try:
            vs_manager = VectorStoreManager(tenant_id=tenant_id)
            if not vs_manager.collection_exists():
                logger.debug(
                    "Collection '%s' does not exist yet — returning empty results",
                    vs_manager.collection_name,
                )
                return []
            embed_model = self.embedding_service.get_embedding_model()
            index = vs_manager.get_index(embed_model)
            retriever = index.as_retriever(similarity_top_k=top_k)
            results = retriever.retrieve(query)
            logger.debug("Vector retrieval returned %d results", len(results))
            return results
        except Exception as exc:
            logger.error("Vector retrieval failed: %s", exc, exc_info=True)
            return []

    # ------------------------------------------------------------------
    # BM25 keyword search
    # ------------------------------------------------------------------

    def _bm25_retrieve(
        self,
        query: str,
        top_k: int,
    ) -> list[NodeWithScore]:
        """Keyword search using the in-memory BM25 index.

        Args:
            query: Query text.
            top_k: Number of results.

        Returns:
            Ranked list of :class:`NodeWithScore`.
        """
        if self._bm25 is None or not self._bm25_nodes:
            logger.debug("BM25 index not available — skipping keyword search")
            return []

        tokenized_query = query.lower().split()
        scores = self._bm25.get_scores(tokenized_query)

        # BM25Okapi IDF collapses to <= 0 when the corpus has <= 2 documents;
        # fall back to normalised term-overlap scoring for tiny corpora.
        if len(self._bm25_nodes) <= 3 and all(s <= 0 for s in scores):
            query_terms = set(tokenized_query)
            scores = [
                sum(1.0 for term in query_terms if term in node.text.lower().split())
                / max(len(query_terms), 1)
                for node in self._bm25_nodes
            ]

        scored_nodes: list[NodeWithScore] = []
        for idx, score in enumerate(scores):
            if score > 0:
                scored_nodes.append(
                    NodeWithScore(
                        node=self._bm25_nodes[idx],
                        score=float(score),
                    )
                )

        scored_nodes.sort(key=lambda n: n.score or 0.0, reverse=True)
        logger.debug("BM25 retrieval returned %d results", len(scored_nodes))
        return scored_nodes[:top_k]

    # ------------------------------------------------------------------
    # Reciprocal Rank Fusion
    # ------------------------------------------------------------------

    @staticmethod
    def _reciprocal_rank_fusion(
        ranked_lists: Sequence[tuple[list[NodeWithScore], float]],
        k: int = 60,
    ) -> list[NodeWithScore]:
        """Merge multiple ranked lists using Reciprocal Rank Fusion.

        RRF score for a document *d*::

            score(d) = Σ weight_i / (k + rank_i(d))

        Args:
            ranked_lists: Sequence of ``(results, weight)`` tuples.
            k: RRF constant (default 60).

        Returns:
            Merged :class:`NodeWithScore` list with updated scores.
        """
        node_scores: dict[str, float] = {}
        node_map: dict[str, NodeWithScore] = {}

        for results, weight in ranked_lists:
            for rank, node_with_score in enumerate(results, start=1):
                node_id = node_with_score.node.node_id
                rrf_score = weight / (k + rank)
                node_scores[node_id] = node_scores.get(node_id, 0.0) + rrf_score
                # Keep the first occurrence (preserves highest-quality copy)
                if node_id not in node_map:
                    node_map[node_id] = node_with_score

        # Apply fused scores
        fused: list[NodeWithScore] = []
        for node_id, score in node_scores.items():
            nws = node_map[node_id]
            fused.append(NodeWithScore(node=nws.node, score=score))

        return fused
